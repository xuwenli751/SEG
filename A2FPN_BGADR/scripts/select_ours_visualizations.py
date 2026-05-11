import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset


SEG_ROOT = Path("/root/autodl-tmp/SEG")
BASELINE_SCRIPTS = SEG_ROOT / "A2FPN_Potsdam_Baseline" / "scripts"
if str(BASELINE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BASELINE_SCRIPTS))

from common import choose_device, load_checkpoint  # noqa: E402


CLASS_NAMES = ("ImSurf", "Clutter", "Car", "Tree", "LowVeg", "Building")
PALETTE = np.array(
    [
        (255, 255, 255),  # ImSurf
        (255, 0, 0),      # Building
        (255, 255, 0),    # LowVeg
        (0, 255, 0),      # Tree
        (0, 255, 255),    # Car
        (0, 0, 255),      # Clutter
    ],
    dtype=np.uint8,
)
IGNORE_COLOR = np.array((0, 0, 0), dtype=np.uint8)


def parse_args():
    parser = argparse.ArgumentParser(description="Select and redraw top Ours-vs-Baseline qualitative samples.")
    parser.add_argument(
        "--baseline-config-json",
        type=Path,
        default=SEG_ROOT / "A2FPN_BGADR" / "runs" / "WarmStartOnly" / "checkpoints" / "train_config.json",
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=Path,
        default=SEG_ROOT / "A2FPN_BGADR" / "runs" / "WarmStartOnly" / "checkpoints" / "last.ckpt",
    )
    parser.add_argument(
        "--ours-config-json",
        type=Path,
        default=SEG_ROOT / "A2FPN_BGADR" / "runs" / "NoBuildNoEdge_Full30" / "checkpoints" / "train_config.json",
    )
    parser.add_argument(
        "--ours-checkpoint",
        type=Path,
        default=SEG_ROOT / "A2FPN_BGADR" / "runs" / "NoBuildNoEdge_Full30" / "checkpoints" / "best_buildmix.ckpt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SEG_ROOT / "A2FPN_BGADR" / "figures" / "paper_visuals_ours",
    )
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-tta", action="store_true")
    return parser.parse_args()


def load_json_config(path):
    with Path(path).open("r", encoding="utf-8") as file:
        payload = json.load(file)
    for key, value in list(payload.items()):
        if key.endswith("_dir") or key.endswith("_root") or key.endswith("checkpoint") or key.endswith("source"):
            if isinstance(value, str):
                payload[key] = Path(value)
    return SimpleNamespace(**payload)


def dynamic_import_class(module_path, class_name):
    module_path = Path(module_path).resolve()
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def build_model(config, checkpoint_path, device):
    model_cls = dynamic_import_class(config.model_source, getattr(config, "model_class_name", "A2FPN"))
    model_kwargs = getattr(config, "model_kwargs", {})
    model = model_cls(band=config.band, class_num=config.num_classes, **model_kwargs)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


class TestPatchDataset(Dataset):
    def __init__(self, image_dir, mask_dir, mean, std):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        image_ids = {path.stem for path in self.image_dir.glob("*")}
        mask_ids = {path.stem for path in self.mask_dir.glob("*")}
        self.sample_ids = sorted(image_ids & mask_ids)
        if not self.sample_ids:
            raise FileNotFoundError(f"No paired test samples in {self.image_dir} and {self.mask_dir}")

    def __len__(self):
        return len(self.sample_ids)

    def _locate(self, directory, stem):
        for path in directory.glob(f"{stem}.*"):
            return path
        raise FileNotFoundError(f"Missing file for {stem} in {directory}")

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        image_path = self._locate(self.image_dir, sample_id)
        mask_path = self._locate(self.mask_dir, sample_id)
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        image_np = np.array(image, dtype=np.uint8)
        norm = image_np.astype(np.float32) / 255.0
        norm = (norm - self.mean) / self.std
        return {
            "id": sample_id,
            "image": torch.from_numpy(np.ascontiguousarray(norm)).permute(2, 0, 1).float(),
            "mask": torch.from_numpy(np.ascontiguousarray(np.array(mask, dtype=np.uint8))).long(),
            "rgb": torch.from_numpy(np.ascontiguousarray(image_np)),
        }


def normalize_logits_output(output):
    if isinstance(output, dict):
        return output.get("logits", output.get("seg_logits"))
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def apply_tta(model, images, transforms):
    logits_sum = normalize_logits_output(model(images))
    count = 1
    if "hflip" in transforms:
        logits_sum += torch.flip(normalize_logits_output(model(torch.flip(images, dims=[3]))), dims=[3])
        count += 1
    if "vflip" in transforms:
        logits_sum += torch.flip(normalize_logits_output(model(torch.flip(images, dims=[2]))), dims=[2])
        count += 1
    if "rot90" in transforms:
        for turns in (1, 2, 3):
            rotated = torch.rot90(images, k=turns, dims=[2, 3])
            logits_sum += torch.rot90(normalize_logits_output(model(rotated)), k=-turns, dims=[2, 3])
            count += 1
    return logits_sum / count


def predict(model, images, use_tta, transforms):
    with torch.no_grad():
        logits = apply_tta(model, images, transforms) if use_tta else normalize_logits_output(model(images))
    return logits.argmax(dim=1).detach().cpu().numpy().astype(np.uint8)


def sample_iou(pred, target, num_classes=6, ignore_index=255):
    valid = target != ignore_index
    ious = []
    for cls in range(num_classes):
        pred_cls = (pred == cls) & valid
        target_cls = (target == cls) & valid
        union = pred_cls | target_cls
        if union.any():
            intersection = pred_cls & target_cls
            ious.append(float(intersection.sum() / union.sum()))
    return float(np.mean(ious)) if ious else 0.0


def colorize(mask):
    mask = np.asarray(mask, dtype=np.uint8)
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = mask < len(PALETTE)
    out[valid] = PALETTE[mask[valid]]
    out[~valid] = IGNORE_COLOR
    return out


def get_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_centered_text(draw, box, text, font, fill=(20, 20, 20)):
    left, top, right, bottom = box
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    draw.text((left + (right - left - width) / 2, top + (bottom - top - height) / 2), text, font=font, fill=fill)


def make_legend(width, font):
    height = 64
    legend = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(legend)
    x = 18
    y = 18
    swatch = 20
    gap = 16
    for name, color in zip(CLASS_NAMES, PALETTE):
        draw.rectangle((x, y, x + swatch, y + swatch), fill=tuple(int(v) for v in color), outline=(50, 50, 50))
        draw.text((x + swatch + 6, y - 1), name, font=font, fill=(20, 20, 20))
        text_width = draw.textbbox((0, 0), name, font=font)[2]
        x += swatch + 6 + text_width + gap
    return legend


def make_panel(sample, output_path):
    title_font = get_font(30)
    small_font = get_font(18)
    metric_font = get_font(24)
    tile = 512
    header = 58
    margin = 16
    gutter = 10
    columns = [
        ("Image", sample["rgb"]),
        ("Ground Truth", colorize(sample["mask"])),
        ("Baseline", colorize(sample["baseline_pred"])),
        ("Ours", colorize(sample["ours_pred"])),
    ]
    width = margin * 2 + tile * len(columns) + gutter * (len(columns) - 1)
    legend = make_legend(width, small_font)
    metric_h = 42
    height = margin + header + tile + metric_h + legend.height + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, array) in enumerate(columns):
        x = margin + index * (tile + gutter)
        draw_centered_text(draw, (x, margin, x + tile, margin + header), title, title_font)
        image = Image.fromarray(array.astype(np.uint8)).resize((tile, tile), resample=Image.NEAREST if title != "Image" else Image.BICUBIC)
        canvas.paste(image, (x, margin + header))
    metric_text = (
        f"{sample['id']}    "
        f"Baseline mIoU={sample['baseline_miou']:.4f}    "
        f"Ours mIoU={sample['ours_miou']:.4f}    "
        f"Delta={sample['delta_miou']:+.4f}"
    )
    draw_centered_text(draw, (margin, margin + header + tile, width - margin, margin + header + tile + metric_h), metric_text, metric_font)
    canvas.paste(legend, (0, margin + header + tile + metric_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def make_contact_sheet(samples, output_path):
    thumb_w, thumb_h = 360, 360
    header = 36
    row_gap = 12
    margin = 14
    title_font = get_font(22)
    small_font = get_font(17)
    metric_font = get_font(18)
    columns = ("Image", "Ground Truth", "Baseline", "Ours")
    width = margin * 2 + len(columns) * thumb_w
    legend = make_legend(width, small_font)
    row_h = header + thumb_h + 32
    height = margin + header + len(samples) * row_h + (len(samples) - 1) * row_gap + legend.height + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(columns):
        draw_centered_text(draw, (margin + col * thumb_w, margin, margin + (col + 1) * thumb_w, margin + header), title, title_font)
    y = margin + header
    for sample in samples:
        arrays = [sample["rgb"], colorize(sample["mask"]), colorize(sample["baseline_pred"]), colorize(sample["ours_pred"])]
        for col, array in enumerate(arrays):
            resample = Image.BICUBIC if col == 0 else Image.NEAREST
            thumb = Image.fromarray(array.astype(np.uint8)).resize((thumb_w, thumb_h), resample=resample)
            canvas.paste(thumb, (margin + col * thumb_w, y))
        text = f"{sample['id']}  Delta={sample['delta_miou']:+.4f}  Base={sample['baseline_miou']:.4f}  Ours={sample['ours_miou']:.4f}"
        draw.text((margin, y + thumb_h + 6), text, font=metric_font, fill=(20, 20, 20))
        y += row_h + row_gap
    canvas.paste(legend, (0, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def write_scores(path, samples):
    fields = ["rank", "id", "baseline_miou", "ours_miou", "delta_miou"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rank, sample in enumerate(samples, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "id": sample["id"],
                    "baseline_miou": f"{sample['baseline_miou']:.6f}",
                    "ours_miou": f"{sample['ours_miou']:.6f}",
                    "delta_miou": f"{sample['delta_miou']:.6f}",
                }
            )


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    baseline_config = load_json_config(args.baseline_config_json)
    ours_config = load_json_config(args.ours_config_json)
    dataset = TestPatchDataset(
        image_dir=ours_config.test_image_dir,
        mask_dir=ours_config.test_mask_dir,
        mean=ours_config.normalize_mean,
        std=ours_config.normalize_std,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    baseline = build_model(baseline_config, args.baseline_checkpoint, device)
    ours = build_model(ours_config, args.ours_checkpoint, device)
    use_tta = not args.no_tta
    transforms = tuple(getattr(ours_config, "tta_transforms", ("hflip", "vflip", "rot90")))
    samples = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        baseline_preds = predict(baseline, images, use_tta, transforms)
        ours_preds = predict(ours, images, use_tta, transforms)
        masks = batch["mask"].numpy().astype(np.uint8)
        rgbs = batch["rgb"].numpy().astype(np.uint8)
        for idx, sample_id in enumerate(batch["id"]):
            baseline_miou = sample_iou(baseline_preds[idx], masks[idx], num_classes=ours_config.num_classes, ignore_index=ours_config.ignore_index)
            ours_miou = sample_iou(ours_preds[idx], masks[idx], num_classes=ours_config.num_classes, ignore_index=ours_config.ignore_index)
            samples.append(
                {
                    "id": sample_id,
                    "rgb": rgbs[idx],
                    "mask": masks[idx],
                    "baseline_pred": baseline_preds[idx],
                    "ours_pred": ours_preds[idx],
                    "baseline_miou": baseline_miou,
                    "ours_miou": ours_miou,
                    "delta_miou": ours_miou - baseline_miou,
                }
            )
    samples.sort(key=lambda item: item["delta_miou"], reverse=True)
    selected = samples[: args.top_k]
    write_scores(args.output_dir / "top8_ours_vs_baseline_scores.csv", selected)
    for rank, sample in enumerate(selected, start=1):
        make_panel(sample, args.output_dir / f"rank{rank:02d}_{sample['id']}_ours_vs_baseline.png")
    make_contact_sheet(selected, args.output_dir / "top8_ours_vs_baseline_contact_sheet.png")
    metadata = {
        "baseline_label": "Baseline",
        "baseline_checkpoint": str(args.baseline_checkpoint),
        "ours_label": "Ours",
        "ours_checkpoint": str(args.ours_checkpoint),
        "selection_metric": "per-sample mIoU6 delta, Ours - Baseline",
        "use_tta": use_tta,
        "palette": {name: PALETTE[index].tolist() for index, name in enumerate(CLASS_NAMES)},
    }
    with (args.output_dir / "visualization_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"Saved {len(selected)} panels and contact sheet to {args.output_dir}")


if __name__ == "__main__":
    main()
