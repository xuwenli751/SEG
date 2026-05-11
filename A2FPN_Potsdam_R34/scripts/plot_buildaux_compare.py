import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Plot Exp-A vs Exp-C convergence curves.")
    parser.add_argument(
        "--exp-a-metrics",
        type=Path,
        default=Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34_BuildAux_ExpA_Baseline/logs/metrics.csv"),
        help="Path to Exp-A metrics.csv",
    )
    parser.add_argument(
        "--exp-c-metrics",
        type=Path,
        default=Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34_BuildAux_ExpC_HeadLoss/logs/metrics.csv"),
        help="Path to Exp-C metrics.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34_BuildAux_Comparison/figures/exp_a_vs_exp_c_summary.png"),
        help="Output figure path",
    )
    return parser.parse_args()


def read_metrics(csv_path):
    with Path(csv_path).open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def to_floats(rows, key):
    return [float(row[key]) for row in rows]


def plot_metric(axis, epochs_a, rows_a, epochs_c, rows_c, train_key, val_key, title, ylabel):
    axis.plot(epochs_a, to_floats(rows_a, train_key), label="Exp-A train", linewidth=2.0)
    axis.plot(epochs_a, to_floats(rows_a, val_key), label="Exp-A val", linewidth=2.0, linestyle="--")
    axis.plot(epochs_c, to_floats(rows_c, train_key), label="Exp-C train", linewidth=2.0)
    axis.plot(epochs_c, to_floats(rows_c, val_key), label="Exp-C val", linewidth=2.0, linestyle="--")
    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    axis.legend(fontsize=9)


def main():
    args = parse_args()
    rows_a = read_metrics(args.exp_a_metrics)
    rows_c = read_metrics(args.exp_c_metrics)

    if not rows_a or not rows_c:
        raise ValueError("Both metrics.csv files must contain at least one row.")

    epochs_a = to_floats(rows_a, "epoch")
    epochs_c = to_floats(rows_c, "epoch")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    plot_metric(axes[0, 0], epochs_a, rows_a, epochs_c, rows_c, "train_loss", "val_loss", "Loss", "Loss")
    plot_metric(axes[0, 1], epochs_a, rows_a, epochs_c, rows_c, "train_oa", "val_oa", "OA", "OA")
    plot_metric(
        axes[1, 0],
        epochs_a,
        rows_a,
        epochs_c,
        rows_c,
        "train_mean_f1_5cls",
        "val_mean_f1_5cls",
        "Mean F1 (5 classes)",
        "F1",
    )
    plot_metric(
        axes[1, 1],
        epochs_a,
        rows_a,
        epochs_c,
        rows_c,
        "train_mean_iou_5cls",
        "val_mean_iou_5cls",
        "Mean IoU (5 classes)",
        "mIoU",
    )
    fig.suptitle("Exp-A vs Exp-C Convergence Curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
