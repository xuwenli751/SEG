import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


def _import_helpers():
    if __package__ in (None, ""):
        import sys

        seg_root = Path(__file__).resolve().parents[2]
        if str(seg_root) not in sys.path:
            sys.path.insert(0, str(seg_root))
        from TAM_A2FPN.shared.common import (
            build_model,
            choose_device,
            load_checkpoint,
            load_config,
            save_markdown_table,
            summarize_evaluator,
            write_csv_rows,
        )
        from TAM_A2FPN.shared.dataset import build_datasets
    else:
        from .common import (
            build_model,
            choose_device,
            load_checkpoint,
            load_config,
            save_markdown_table,
            summarize_evaluator,
            write_csv_rows,
        )
        from .dataset import build_datasets
    return build_model, build_datasets, choose_device, load_checkpoint, load_config, save_markdown_table, summarize_evaluator, write_csv_rows


PER_CLASS_FIELDS = ["Class", "Precision", "Recall", "F1", "IoU", "Accuracy"]
BEST_TABLE_FIELDS = ["Class", "F1", "IoU", "Precision", "Recall"]
TEST_METRIC_FIELDS = [
    "checkpoint_tag",
    "split",
    "use_tta",
    "loss",
    "oa",
    "mean_f1_5cls",
    "mean_iou_5cls",
    "mean_f1_6cls",
    "mean_iou_6cls",
    "checkpoint_path",
]


def parse_args(argv=None, default_config=None):
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint for a TAM_A2FPN experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        required=default_config is None,
        help="Path to the experiment config file.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint path to evaluate.")
    parser.add_argument("--tag", type=str, required=True, help="Checkpoint tag, e.g. best or last.")
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g. cpu or cuda.")
    parser.add_argument("--tta", action="store_true", help="Enable test time augmentation.")
    return parser.parse_args(args=argv)


def _apply_tta(model, images, tta_transforms):
    logits_sum = model(images)
    count = 1

    if "hflip" in tta_transforms:
        logits_sum += torch.flip(model(torch.flip(images, dims=[3])), dims=[3])
        count += 1

    if "vflip" in tta_transforms:
        logits_sum += torch.flip(model(torch.flip(images, dims=[2])), dims=[2])
        count += 1

    if "rot90" in tta_transforms:
        for turns in (1, 2, 3):
            rotated = torch.rot90(images, k=turns, dims=[2, 3])
            logits = model(rotated)
            logits_sum += torch.rot90(logits, k=-turns, dims=[2, 3])
            count += 1

    return logits_sum / count


def evaluate_checkpoint(config, checkpoint_path, checkpoint_tag, device, use_tta=None):
    (
        build_model,
        build_datasets,
        _choose_device,
        load_checkpoint,
        _load_config,
        _save_markdown_table,
        summarize_evaluator,
        _write_csv_rows,
    ) = _import_helpers()
    checkpoint_path = Path(checkpoint_path)
    model = build_model(config)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    _, _, test_dataset = build_datasets(config)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.test_batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and device.type == "cuda",
        shuffle=False,
        drop_last=False,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=config.ignore_index)
    total_loss = 0.0
    total_samples = 0
    use_tta = config.use_tta if use_tta is None else use_tta

    if __package__ in (None, ""):
        import sys

        seg_root = Path(__file__).resolve().parents[2]
        if str(seg_root) not in sys.path:
            sys.path.insert(0, str(seg_root))
        from TAM_A2FPN.shared.common import Evaluator
    else:
        from .common import Evaluator

    evaluator = Evaluator(num_class=config.num_classes)

    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            logits = _apply_tta(model, images, config.tta_transforms) if use_tta else model(images)
            loss = criterion(logits, masks)
            predictions = logits.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)
            for index in range(masks.shape[0]):
                evaluator.add_batch(
                    masks[index].detach().cpu().numpy(),
                    predictions[index].detach().cpu().numpy(),
                )

    total_metrics, per_class_rows = summarize_evaluator(
        evaluator=evaluator,
        class_names=config.class_names,
        mean_metric_class_count=config.mean_metric_class_count,
    )
    total_metrics["loss"] = total_loss / max(total_samples, 1)
    total_metrics["checkpoint_tag"] = checkpoint_tag
    total_metrics["split"] = "test"
    total_metrics["use_tta"] = bool(use_tta)
    total_metrics["checkpoint_path"] = str(checkpoint_path)
    return total_metrics, per_class_rows


def persist_evaluation_outputs(config, checkpoint_tag, total_metrics, per_class_rows):
    (
        _build_model,
        _build_datasets,
        _choose_device,
        _load_checkpoint,
        _load_config,
        save_markdown_table,
        _summarize_evaluator,
        write_csv_rows,
    ) = _import_helpers()
    per_class_path = config.logs_dir / f"per_class_metrics_{checkpoint_tag}.csv"
    write_csv_rows(per_class_path, PER_CLASS_FIELDS, per_class_rows)

    if checkpoint_tag == "best":
        best_rows = [{field: row[field] for field in BEST_TABLE_FIELDS} for row in per_class_rows]
        write_csv_rows(config.tables_dir / "per_class_f1_best.csv", BEST_TABLE_FIELDS, best_rows)
        save_markdown_table(
            config.tables_dir / "per_class_f1_best.md",
            BEST_TABLE_FIELDS,
            best_rows,
            title="# Best Checkpoint Per-Class F1",
        )


def _format_test_metric_row(total_metrics):
    return {
        "checkpoint_tag": total_metrics["checkpoint_tag"],
        "split": total_metrics["split"],
        "use_tta": total_metrics["use_tta"],
        "loss": f"{total_metrics['loss']:.6f}",
        "oa": f"{total_metrics['oa']:.6f}",
        "mean_f1_5cls": f"{total_metrics['mean_f1_5cls']:.6f}",
        "mean_iou_5cls": f"{total_metrics['mean_iou_5cls']:.6f}",
        "mean_f1_6cls": f"{total_metrics['mean_f1_6cls']:.6f}",
        "mean_iou_6cls": f"{total_metrics['mean_iou_6cls']:.6f}",
        "checkpoint_path": total_metrics["checkpoint_path"],
    }


def main(argv=None, default_config=None):
    (
        _build_model,
        _build_datasets,
        choose_device,
        _load_checkpoint,
        load_config,
        _save_markdown_table,
        _summarize_evaluator,
        write_csv_rows,
    ) = _import_helpers()
    args = parse_args(argv=argv, default_config=default_config)
    config = load_config(args.config)
    device = choose_device(args.device)
    total_metrics, per_class_rows = evaluate_checkpoint(
        config=config,
        checkpoint_path=args.checkpoint,
        checkpoint_tag=args.tag,
        device=device,
        use_tta=args.tta,
    )
    persist_evaluation_outputs(config, args.tag, total_metrics, per_class_rows)
    write_csv_rows(
        config.logs_dir / "test_metrics.csv",
        TEST_METRIC_FIELDS,
        [_format_test_metric_row(total_metrics)],
    )


if __name__ == "__main__":
    main()
