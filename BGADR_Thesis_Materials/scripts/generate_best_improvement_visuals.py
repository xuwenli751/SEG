from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from generate_prediction_visuals import (
    BUILDING_LABEL_ID,
    IGNORE_INDEX,
    ROOT,
    add_class_legend,
    colorize,
    load_model,
    normalize_image,
    predict,
)


OUT_DIR = ROOT / "BGADR_Thesis_Materials/visualizations_best_improvement"
BASELINE_SPEC = {
    "name": "Baseline",
    "config": ROOT / "A2FPN_Potsdam_R34/configs/potsdam_a2fpn_r34_rgb_1024_overlap768.py",
    "checkpoint": ROOT
    / "A2FPN_Potsdam_R34/continuations/from_best_e075_lr3em05_plus30/checkpoints/resume_from_best_lr_drop.ckpt",
}
OURS_SPEC = {
    "name": "Ours",
    "config": ROOT / "A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_nobuild_noedge_full30_1024_overlap768.py",
    "checkpoint": ROOT / "A2FPN_BGADR/runs/NoBuildNoEdge_Full30/checkpoints/best_buildmix.ckpt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate top BGADR improvement visualization panels.")
    parser.add_argument("--top-k", type=int, default=8, help="Number of top improved samples to save.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap for faster inspection. Use 0 to score all test patches.",
    )
    return parser.parse_args()


def iter_samples(config, max_samples: int = 0) -> list[tuple[str, Path, Path]]:
    image_dir = Path(config.test_image_dir)
    mask_dir = Path(config.test_mask_dir)
    samples = []
    for image_path in sorted(image_dir.glob("*")):
        mask_path = next(iter(mask_dir.glob(f"{image_path.stem}.*")), None)
        if mask_path is None:
            continue
        samples.append((image_path.stem, image_path, mask_path))
        if max_samples and len(samples) >= max_samples:
            break
    return samples


def _miou(mask: np.ndarray, pred: np.ndarray) -> float:
    valid = mask != IGNORE_INDEX
    ious = []
    for cls in range(6):
        pred_cls = (pred == cls) & valid
        mask_cls = (mask == cls) & valid
        union = pred_cls | mask_cls
        if union.any():
            ious.append(float((pred_cls & mask_cls).sum() / union.sum()))
    return float(np.mean(ious)) if ious else 0.0


def score_predictions(mask: np.ndarray, baseline_pred: np.ndarray, ours_pred: np.ndarray) -> dict[str, float]:
    valid = mask != IGNORE_INDEX
    valid_count = max(int(valid.sum()), 1)
    baseline_correct = (baseline_pred == mask) & valid
    ours_correct = (ours_pred == mask) & valid
    fixed = (~baseline_correct) & ours_correct
    regressed = baseline_correct & (~ours_correct)
    building = (mask == BUILDING_LABEL_ID) & valid
    building_count = max(int(building.sum()), 1)
    baseline_miou = _miou(mask, baseline_pred)
    ours_miou = _miou(mask, ours_pred)
    return {
        "baseline_oa": float(baseline_correct.sum() / valid_count),
        "ours_oa": float(ours_correct.sum() / valid_count),
        "oa_delta": float((ours_correct.sum() - baseline_correct.sum()) / valid_count),
        "baseline_miou": baseline_miou,
        "ours_miou": ours_miou,
        "miou_delta": ours_miou - baseline_miou,
        "fixed_ratio": float(fixed.sum() / valid_count),
        "regressed_ratio": float(regressed.sum() / valid_count),
        "building_ratio": float(building.sum() / valid_count),
        "building_oa_delta": float(
            (((ours_pred == mask) & building).sum() - ((baseline_pred == mask) & building).sum())
            / building_count
        ),
    }


def rank_samples(samples, baseline_config, baseline_model, ours_config, ours_model, device):
    rows = []
    for index, (sample_id, image_path, mask_path) in enumerate(samples, start=1):
        image = Image.open(image_path).convert("RGB")
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
        baseline_pred = predict(
            baseline_model,
            normalize_image(image, baseline_config.normalize_mean, baseline_config.normalize_std),
            device,
        )
        ours_pred = predict(
            ours_model,
            normalize_image(image, ours_config.normalize_mean, ours_config.normalize_std),
            device,
        )
        scores = score_predictions(mask, baseline_pred, ours_pred)
        rows.append(
            {
                "sample_id": sample_id,
                "image_path": image_path,
                "mask_path": mask_path,
                "baseline_pred": baseline_pred,
                "ours_pred": ours_pred,
                **scores,
            }
        )
        if index % 50 == 0:
            print(f"Scored {index}/{len(samples)} samples")
    return sorted(rows, key=lambda row: (row["miou_delta"], row["oa_delta"], row["fixed_ratio"]), reverse=True)


def save_panel(row: dict[str, object], rank: int) -> Path:
    image = Image.open(row["image_path"]).convert("RGB")
    mask = np.array(Image.open(row["mask_path"]).convert("L"), dtype=np.uint8)
    panels = [
        ("RGB", np.array(image)),
        ("GT", colorize(mask)),
        (f"Baseline\nmIoU {row['baseline_miou']:.3f}", colorize(row["baseline_pred"])),
        (f"Ours\nmIoU {row['ours_miou']:.3f}", colorize(row["ours_pred"])),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.5), dpi=150)
    for ax, (title, arr) in zip(axes, panels):
        ax.imshow(arr)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(
        f"#{rank} {row['sample_id']} | mIoU delta {row['miou_delta']:+.4f} | OA delta {row['oa_delta']:+.4f}",
        fontsize=12,
        fontweight="bold",
    )
    add_class_legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    out_path = OUT_DIR / f"rank{rank:02d}_{row['sample_id']}_baseline_vs_ours.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_manifest(rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "rank",
        "sample_id",
        "baseline_oa",
        "ours_oa",
        "oa_delta",
        "baseline_miou",
        "ours_miou",
        "miou_delta",
        "fixed_ratio",
        "regressed_ratio",
        "building_ratio",
        "building_oa_delta",
        "image_path",
        "mask_path",
        "output",
        "baseline_checkpoint",
        "ours_checkpoint",
    ]
    with (OUT_DIR / "best_improvement_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in OUT_DIR.glob("rank*_baseline_vs_*.png"):
        path.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_config, baseline_model = load_model(BASELINE_SPEC["config"], BASELINE_SPEC["checkpoint"], device)
    ours_config, ours_model = load_model(OURS_SPEC["config"], OURS_SPEC["checkpoint"], device)
    samples = iter_samples(ours_config, max_samples=args.max_samples)
    ranked = rank_samples(samples, baseline_config, baseline_model, ours_config, ours_model, device)

    manifest_rows = []
    for rank, row in enumerate(ranked[: args.top_k], start=1):
        out_path = save_panel(row, rank)
        manifest_rows.append(
            {
                "rank": rank,
                "sample_id": row["sample_id"],
                "baseline_oa": f"{row['baseline_oa']:.6f}",
                "ours_oa": f"{row['ours_oa']:.6f}",
                "oa_delta": f"{row['oa_delta']:.6f}",
                "baseline_miou": f"{row['baseline_miou']:.6f}",
                "ours_miou": f"{row['ours_miou']:.6f}",
                "miou_delta": f"{row['miou_delta']:.6f}",
                "fixed_ratio": f"{row['fixed_ratio']:.6f}",
                "regressed_ratio": f"{row['regressed_ratio']:.6f}",
                "building_ratio": f"{row['building_ratio']:.6f}",
                "building_oa_delta": f"{row['building_oa_delta']:.6f}",
                "image_path": str(row["image_path"]),
                "mask_path": str(row["mask_path"]),
                "output": str(out_path),
                "baseline_checkpoint": str(BASELINE_SPEC["checkpoint"]),
                "ours_checkpoint": str(OURS_SPEC["checkpoint"]),
            }
        )
    write_manifest(manifest_rows)
    print(f"Saved {len(manifest_rows)} panels to {OUT_DIR}")


if __name__ == "__main__":
    main()
