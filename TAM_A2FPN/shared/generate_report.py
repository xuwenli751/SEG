import argparse
from pathlib import Path


def _import_helpers():
    if __package__ in (None, ""):
        import sys

        seg_root = Path(__file__).resolve().parents[2]
        if str(seg_root) not in sys.path:
            sys.path.insert(0, str(seg_root))
        from TAM_A2FPN.shared.common import load_config, markdown_table, read_csv_rows, write_text
    else:
        from .common import load_config, markdown_table, read_csv_rows, write_text
    return load_config, markdown_table, read_csv_rows, write_text


def parse_args(argv=None, default_config=None):
    parser = argparse.ArgumentParser(description="Generate the Markdown report for a TAM_A2FPN experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        required=default_config is None,
        help="Path to the experiment config file.",
    )
    return parser.parse_args(args=argv)


def generate_report(config):
    _load_config, markdown_table, read_csv_rows, write_text = _import_helpers()
    metrics_rows = read_csv_rows(config.logs_dir / "test_metrics.csv")
    per_class_best_rows = read_csv_rows(config.tables_dir / "per_class_f1_best.csv")

    scheduler_value = config.scheduler_name
    if str(config.scheduler_name).lower() == "poly":
        scheduler_value = f"{config.scheduler_name}(power={config.poly_power})"

    config_rows = [
        {"Key": "experiment_name", "Value": config.experiment_name},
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
        {"Key": "scheduler", "Value": scheduler_value},
        {"Key": "train_batch_size", "Value": config.train_batch_size},
        {"Key": "val_batch_size", "Value": config.val_batch_size},
        {"Key": "test_batch_size", "Value": config.test_batch_size},
        {"Key": "monitor_metric", "Value": config.monitor_metric},
        {"Key": "tta_enabled", "Value": config.use_tta},
        {"Key": "model_source", "Value": config.model_source},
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

    report_title = getattr(config, "report_title", f"{config.experiment_name} report")
    report_lines = [
        f"# {report_title}",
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


def main(argv=None, default_config=None):
    load_config, _markdown_table, _read_csv_rows, _write_text = _import_helpers()
    args = parse_args(argv=argv, default_config=default_config)
    config = load_config(args.config)
    generate_report(config)


if __name__ == "__main__":
    main()
