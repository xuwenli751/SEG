import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _import_load_config():
    if __package__ in (None, ""):
        import sys

        seg_root = Path(__file__).resolve().parents[2]
        if str(seg_root) not in sys.path:
            sys.path.insert(0, str(seg_root))
        from TAM_A2FPN.shared.common import load_config
    else:
        from .common import load_config
    return load_config


def parse_args(argv=None, default_config=None):
    parser = argparse.ArgumentParser(description="Plot training curves from metrics.csv.")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        required=default_config is None,
        help="Path to the experiment config file.",
    )
    return parser.parse_args(args=argv)


def _read_metrics(csv_path):
    with Path(csv_path).open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _to_floats(rows, key):
    return [float(row[key]) for row in rows]


def _plot_pair(epochs, train_values, val_values, title, ylabel, output_path):
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_values, label="train")
    plt.plot(epochs, val_values, label="val")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_curves(metrics_csv, figures_dir):
    metrics_csv = Path(metrics_csv)
    if not metrics_csv.exists():
        return
    rows = _read_metrics(metrics_csv)
    if not rows:
        return

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    epochs = _to_floats(rows, "epoch")
    train_loss = _to_floats(rows, "train_loss")
    val_loss = _to_floats(rows, "val_loss")
    train_oa = _to_floats(rows, "train_oa")
    val_oa = _to_floats(rows, "val_oa")
    train_f1 = _to_floats(rows, "train_mean_f1_5cls")
    val_f1 = _to_floats(rows, "val_mean_f1_5cls")
    train_miou = _to_floats(rows, "train_mean_iou_5cls")
    val_miou = _to_floats(rows, "val_mean_iou_5cls")

    _plot_pair(epochs, train_loss, val_loss, "Loss Curve", "Loss", figures_dir / "loss_curve.png")
    _plot_pair(epochs, train_oa, val_oa, "OA Curve", "OA", figures_dir / "oa_curve.png")
    _plot_pair(epochs, train_f1, val_f1, "F1 Curve", "Mean F1 (5 classes)", figures_dir / "f1_curve.png")
    _plot_pair(epochs, train_miou, val_miou, "mIoU Curve", "Mean IoU (5 classes)", figures_dir / "miou_curve.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    curve_specs = [
        (train_loss, val_loss, "Loss", "Loss"),
        (train_oa, val_oa, "OA", "OA"),
        (train_f1, val_f1, "F1", "Mean F1 (5 classes)"),
        (train_miou, val_miou, "mIoU", "Mean IoU (5 classes)"),
    ]
    for axis, (train_values, val_values, title, ylabel) in zip(axes.flatten(), curve_specs):
        axis.plot(epochs, train_values, label="train")
        axis.plot(epochs, val_values, label="val")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        axis.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "summary_curve.png", dpi=200)
    plt.close(fig)


def main(argv=None, default_config=None):
    load_config = _import_load_config()
    args = parse_args(argv=argv, default_config=default_config)
    config = load_config(args.config)
    plot_curves(config.logs_dir / "metrics.csv", config.figures_dir)


if __name__ == "__main__":
    main()
