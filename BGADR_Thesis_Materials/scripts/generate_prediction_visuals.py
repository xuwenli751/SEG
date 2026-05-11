from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


ROOT = Path("/root/autodl-tmp/SEG")
OUT = ROOT / "BGADR_Thesis_Materials"
VIS = OUT / "visualizations"
BASELINE_SCRIPTS = ROOT / "A2FPN_Potsdam_Baseline/scripts"
if str(BASELINE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BASELINE_SCRIPTS))

from common import build_model, load_checkpoint, load_config  # noqa: E402
from prepare_dataset import COLOR_TO_LABEL  # noqa: E402


IGNORE_INDEX = 255
OFFICIAL_COLOR_TO_NAME = {
    (255, 255, 255): "ImSurf",
    (0, 0, 255): "Building",
    (0, 255, 255): "LowVeg",
    (0, 255, 0): "Tree",
    (255, 255, 0): "Car",
    (255, 0, 0): "Clutter",
}
DISPLAY_CLASS_NAMES = ("ImSurf", "Clutter", "Car", "Tree", "LowVeg", "Building")
IGNORE_NAME = "Ignore"
IGNORE_COLOR = (0, 0, 0)
BUILDING_LABEL_ID = COLOR_TO_LABEL[(0, 0, 255)]
CLUTTER_LABEL_ID = COLOR_TO_LABEL[(255, 0, 0)]


def build_palette() -> np.ndarray:
    label_to_color = {label: color for color, label in COLOR_TO_LABEL.items()}
    colors = [label_to_color[index] for index in range(len(OFFICIAL_COLOR_TO_NAME))]
    colors.append(IGNORE_COLOR)
    return np.array(colors, dtype=np.uint8)


LABEL_NAMES_BY_ID = DISPLAY_CLASS_NAMES
LABEL_COLORS_BY_ID = {
    label: color for color, label in COLOR_TO_LABEL.items()
}
DISPLAY_CLASS_COLORS = {
    name: LABEL_COLORS_BY_ID[index]
    for index, name in enumerate(DISPLAY_CLASS_NAMES)
}
PALETTE = build_palette()


MODELS = [
    {
        "name": "Baseline",
        "config": ROOT / "A2FPN_Potsdam_R34/configs/potsdam_a2fpn_r34_rgb_1024_overlap768.py",
        "checkpoint": ROOT
        / "A2FPN_Potsdam_R34/continuations/from_best_e075_lr3em05_plus30/checkpoints/resume_from_best_lr_drop.ckpt",
    },
    {
        "name": "Ours",
        "config": ROOT / "A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_nobuild_noedge_full30_1024_overlap768.py",
        "checkpoint": ROOT / "A2FPN_BGADR/runs/NoBuildNoEdge_Full30/checkpoints/best_buildmix.ckpt",
    },
]


def colorize(mask: np.ndarray) -> np.ndarray:
    safe = mask.copy()
    ignore = safe == IGNORE_INDEX
    safe[ignore] = len(LABEL_NAMES_BY_ID)
    safe = np.clip(safe, 0, len(LABEL_NAMES_BY_ID))
    return PALETTE[safe]


def add_class_legend(fig, include_ignore: bool = False, y: float = 0.03) -> None:
    names = list(DISPLAY_CLASS_NAMES)
    colors = [np.array(DISPLAY_CLASS_COLORS[name], dtype=np.uint8) for name in names]
    if include_ignore:
        names.append(IGNORE_NAME)
        colors.append(PALETTE[len(LABEL_NAMES_BY_ID)])

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color / 255.0, edgecolor="black", linewidth=0.6)
        for color in colors
    ]
    fig.legend(
        handles,
        names,
        loc="lower center",
        ncol=len(names),
        bbox_to_anchor=(0.5, y),
        frameon=False,
        fontsize=9,
        handlelength=1.2,
        handletextpad=0.35,
        columnspacing=0.9,
    )


def normalize_image(image: Image.Image, mean, std) -> torch.Tensor:
    arr = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    arr = (arr - np.array(mean, dtype=np.float32).reshape(1, 1, 3)) / np.array(std, dtype=np.float32).reshape(1, 1, 3)
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).float()


def load_model(config_path: Path, checkpoint_path: Path, device: torch.device):
    config = load_config(config_path)
    model = build_model(config)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device)
    model.eval()
    return config, model


def choose_samples(config, count: int = 6) -> list[tuple[str, Path, Path]]:
    image_dir = Path(config.test_image_dir)
    mask_dir = Path(config.test_mask_dir)
    candidates = []
    for image_path in sorted(image_dir.glob("*")):
        mask_path = next(iter(mask_dir.glob(f"{image_path.stem}.*")), None)
        if mask_path is None:
            continue
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
        valid = mask != IGNORE_INDEX
        if valid.sum() == 0:
            continue
        building_ratio = float((mask == BUILDING_LABEL_ID).sum() / valid.sum())
        clutter_ratio = float((mask == CLUTTER_LABEL_ID).sum() / valid.sum())
        candidates.append((building_ratio, clutter_ratio, image_path.stem, image_path, mask_path))

    # Prefer samples with a visible but not overwhelming amount of Building.
    filtered = [item for item in candidates if 0.04 <= item[0] <= 0.35]
    if len(filtered) < count:
        filtered = candidates
    filtered = sorted(filtered, key=lambda item: (abs(item[0] - 0.16), -item[1]))
    return [(stem, image_path, mask_path) for _, _, stem, image_path, mask_path in filtered[:count]]


def _model_logits(model, image_tensor: torch.Tensor) -> torch.Tensor:
    output = model(image_tensor)
    if isinstance(output, dict):
        return output.get("logits", output.get("seg_logits"))
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def predict(model, image_tensor: torch.Tensor, device: torch.device, use_tta: bool = True) -> np.ndarray:
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        logits = _model_logits(model, image_tensor)
        if use_tta:
            logits = logits + torch.flip(_model_logits(model, torch.flip(image_tensor, dims=[3])), dims=[3])
            logits = logits + torch.flip(_model_logits(model, torch.flip(image_tensor, dims=[2])), dims=[2])
            for turns in (1, 2, 3):
                rotated = torch.rot90(image_tensor, k=turns, dims=[2, 3])
                logits = logits + torch.rot90(_model_logits(model, rotated), k=-turns, dims=[2, 3])
            logits = logits / 6.0
        pred = logits.argmax(dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)
    return pred


def save_panel(sample_id, image, mask, predictions, out_path: Path) -> None:
    titles = ["RGB", "GT"] + [name for name, _ in predictions]
    images = [np.array(image.convert("RGB")), colorize(mask)] + [colorize(pred) for _, pred in predictions]
    fig, axes = plt.subplots(1, len(images), figsize=(4.2 * len(images), 4.4), dpi=150)
    for ax, title, arr in zip(axes, titles, images):
        ax.imshow(arr)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(sample_id, fontsize=12, fontweight="bold")
    add_class_legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_palette_legend(out_path: Path) -> None:
    names = list(DISPLAY_CLASS_NAMES)
    colors = [np.array(DISPLAY_CLASS_COLORS[name], dtype=np.uint8) for name in DISPLAY_CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(7, 1.2), dpi=150)
    ax.axis("off")
    for i, (name, color) in enumerate(zip(names, colors)):
        ax.add_patch(plt.Rectangle((i, 0), 0.8, 0.45, color=color / 255.0, ec="black"))
        ax.text(i + 0.4, -0.15, name, ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.1, len(names))
    ax.set_ylim(-0.45, 0.65)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def clear_old_visualizations() -> None:
    for path in VIS.glob("*_comparison.png"):
        path.unlink()


def main() -> None:
    VIS.mkdir(parents=True, exist_ok=True)
    clear_old_visualizations()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = []
    for spec in MODELS:
        config, model = load_model(spec["config"], spec["checkpoint"], device)
        loaded.append((spec["name"], config, model))

    base_config = loaded[0][1]
    samples = choose_samples(base_config, count=6)
    manifest_rows = []
    for sample_id, image_path, mask_path in samples:
        image = Image.open(image_path).convert("RGB")
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
        predictions = []
        for name, config, model in loaded:
            image_tensor = normalize_image(image, config.normalize_mean, config.normalize_std)
            predictions.append((name, predict(model, image_tensor, device)))
        out_path = VIS / f"{sample_id}_comparison.png"
        save_panel(sample_id, image, mask, predictions, out_path)
        valid = mask != IGNORE_INDEX
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "building_ratio": f"{float((mask == BUILDING_LABEL_ID).sum() / max(valid.sum(), 1)):.6f}",
                "output": str(out_path),
            }
        )

    save_palette_legend(VIS / "class_palette_legend.png")
    with (VIS / "visualization_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "image_path", "mask_path", "building_ratio", "output"])
        writer.writeheader()
        writer.writerows(manifest_rows)


if __name__ == "__main__":
    main()
