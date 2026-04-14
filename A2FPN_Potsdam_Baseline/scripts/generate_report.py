import argparse
from pathlib import Path

from common import load_config, markdown_table, read_csv_rows, write_text


def parse_args():
    parser = argparse.ArgumentParser(description="Generate the final Markdown report for the A2FPN baseline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_baseline.py",
        help="Path to the baseline config file.",
    )
    return parser.parse_args()


def generate_report(config):
    metrics_rows = read_csv_rows(config.logs_dir / "test_metrics.csv")
    per_class_best_rows = read_csv_rows(config.tables_dir / "per_class_f1_best.csv")

    config_rows = [
        {"Key": "seed", "Value": config.seed},
        {"Key": "epochs", "Value": config.epochs},
        {"Key": "input", "Value": config.input_type},
        {"Key": "patch", "Value": f"{config.patch_size} x {config.patch_size}"},
        {
            "Key": "stride",
            "Value": (
                f"train={getattr(config, 'train_stride', config.stride)}, "
                f"val={getattr(config, 'val_stride', config.stride)}, "
                f"test={getattr(config, 'test_stride', config.stride)}"
            ),
        },
        {"Key": "optimizer", "Value": config.optimizer_name},
        {"Key": "lr", "Value": config.lr},
        {"Key": "weight_decay", "Value": config.weight_decay},
        {"Key": "scheduler", "Value": f"{config.scheduler_name}(power={config.poly_power})"},
        {"Key": "train_batch_size", "Value": config.train_batch_size},
        {"Key": "val_batch_size", "Value": config.val_batch_size},
        {"Key": "test_batch_size", "Value": config.test_batch_size},
        {"Key": "monitor_metric", "Value": config.monitor_metric},
        {"Key": "tta_enabled", "Value": config.use_tta},
    ]

    metric_headers = [
        "checkpoint_tag",
        "split",
        "use_tta",
        "loss",
        "oa",
        "mean_f1_5cls",
        "mean_iou_5cls",
        "mean_f1_6cls",
        "mean_iou_6cls",
    ]

    report_lines = [
        "# A2FPN Potsdam Baseline Report",
        "",
        "## Training Config",
        "",
        markdown_table(["Key", "Value"], config_rows),
        "",
        "## Dataset Split",
        "",
        f"- Train tiles: `{', '.join(config.train_tiles)}`",
        f"- Val tiles: `{', '.join(config.val_tiles)}`",
        f"- Test tiles: `{', '.join(config.test_tiles)}`",
        "",
        "## Test Metrics",
        "",
        markdown_table(metric_headers, metrics_rows) if metrics_rows else "_No test metrics found._",
        "",
        "## Curves",
        "",
        "![Loss](../figures/loss_curve.png)",
        "",
        "![OA](../figures/oa_curve.png)",
        "",
        "![F1](../figures/f1_curve.png)",
        "",
        "![mIoU](../figures/miou_curve.png)",
        "",
        "![Summary](../figures/summary_curve.png)",
        "",
        "## Best Per-Class F1",
        "",
        markdown_table(["Class", "F1", "IoU", "Precision", "Recall"], per_class_best_rows)
        if per_class_best_rows
        else "_No per-class table found._",
        "",
        "## Artifacts",
        "",
        "- Checkpoints: `../checkpoints/best.ckpt`, `../checkpoints/last.ckpt`",
        "- Config snapshot: `../checkpoints/train_config.json`",
        "- Model summary: `../checkpoints/model_summary.md`",
        "- Metrics log: `../logs/metrics.csv`",
        "- Per-class metrics: `../logs/per_class_metrics_best.csv`, `../logs/per_class_metrics_last.csv`",
        "- Test metrics: `../logs/test_metrics.csv`",
    ]

    write_text(config.reports_dir / "baseline_report.md", "\n".join(report_lines) + "\n")


def main():
    args = parse_args()
    config = load_config(args.config)
    generate_report(config)


if __name__ == "__main__":
    main()
