import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Plot Exp-C v2 vs baseline v2 convergence analysis figures.")
    parser.add_argument(
        "--expc-metrics",
        type=Path,
        default=Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34_BuildAux_ExpC_V2_BuildMix/logs/metrics.csv"),
    )
    parser.add_argument(
        "--baseline-metrics",
        type=Path,
        default=Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34_Baseline_V2_BuildMix/logs/metrics.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34_BuildAux_ExpC_V2_BuildMix/analysis_plots"),
    )
    return parser.parse_args()


def read_metrics(csv_path):
    with Path(csv_path).open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def to_floats(rows, key):
    return [float(row[key]) for row in rows]


def plot_global(rows_baseline, rows_expc, output_path):
    plt.figure(figsize=(10, 6), facecolor="white")
    epochs_b = to_floats(rows_baseline, "epoch")
    epochs_c = to_floats(rows_expc, "epoch")

    plt.plot(epochs_b, to_floats(rows_baseline, "val_mean_f1_5cls"), label="Baseline v2 val_mean_f1_5cls", linewidth=2.0)
    plt.plot(epochs_b, to_floats(rows_baseline, "val_mean_iou_5cls"), label="Baseline v2 val_mean_iou_5cls", linewidth=2.0)
    plt.plot(epochs_b, to_floats(rows_baseline, "val_buildmix_score"), label="Baseline v2 val_buildmix_score", linewidth=2.0)

    plt.plot(epochs_c, to_floats(rows_expc, "val_mean_f1_5cls"), label="Exp-C v2 val_mean_f1_5cls", linewidth=2.0, linestyle="--")
    plt.plot(epochs_c, to_floats(rows_expc, "val_mean_iou_5cls"), label="Exp-C v2 val_mean_iou_5cls", linewidth=2.0, linestyle="--")
    plt.plot(epochs_c, to_floats(rows_expc, "val_buildmix_score"), label="Exp-C v2 val_buildmix_score", linewidth=2.0, linestyle="--")

    plt.xlabel("Epoch")
    plt.ylabel("Metric Value")
    plt.title("Global Convergence: Baseline v2 vs Exp-C v2")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, facecolor="white")
    plt.close()


def plot_building(rows_baseline, rows_expc, output_path):
    plt.figure(figsize=(10, 6), facecolor="white")
    epochs_b = to_floats(rows_baseline, "epoch")
    epochs_c = to_floats(rows_expc, "epoch")
    keys = [
        ("val_building_precision", "Building Precision"),
        ("val_building_recall", "Building Recall"),
        ("val_building_f1", "Building F1"),
        ("val_building_iou", "Building IoU"),
    ]
    for key, label in keys:
        plt.plot(epochs_b, to_floats(rows_baseline, key), label=f"Baseline v2 {label}", linewidth=2.0)
        plt.plot(epochs_c, to_floats(rows_expc, key), label=f"Exp-C v2 {label}", linewidth=2.0, linestyle="--")

    plt.xlabel("Epoch")
    plt.ylabel("Metric Value")
    plt.title("Building Convergence: Baseline v2 vs Exp-C v2")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, facecolor="white")
    plt.close()


def plot_loss(rows_baseline, rows_expc, output_path):
    plt.figure(figsize=(10, 6), facecolor="white")
    epochs_b = to_floats(rows_baseline, "epoch")
    epochs_c = to_floats(rows_expc, "epoch")

    plt.plot(epochs_b, to_floats(rows_baseline, "train_loss"), label="Baseline v2 train_loss", linewidth=2.0)
    plt.plot(epochs_b, to_floats(rows_baseline, "val_loss"), label="Baseline v2 val_loss", linewidth=2.0)
    plt.plot(epochs_c, to_floats(rows_expc, "train_loss"), label="Exp-C v2 train_loss", linewidth=2.0, linestyle="--")
    plt.plot(epochs_c, to_floats(rows_expc, "val_loss"), label="Exp-C v2 val_loss", linewidth=2.0, linestyle="--")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Convergence: Baseline v2 vs Exp-C v2")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, facecolor="white")
    plt.close()


def main():
    args = parse_args()
    rows_baseline = read_metrics(args.baseline_metrics)
    rows_expc = read_metrics(args.expc_metrics)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_global(rows_baseline, rows_expc, args.output_dir / "exp_c_v2_vs_baseline_global.png")
    plot_building(rows_baseline, rows_expc, args.output_dir / "exp_c_v2_vs_baseline_building.png")
    plot_loss(rows_baseline, rows_expc, args.output_dir / "exp_c_v2_vs_baseline_loss.png")


if __name__ == "__main__":
    main()
