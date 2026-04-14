import argparse
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


BASELINE_SCRIPTS = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_Baseline/scripts")
if str(BASELINE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BASELINE_SCRIPTS))

from common import (  # noqa: E402
    append_csv_row,
    build_model,
    build_model_summary,
    choose_device,
    config_to_dict,
    ensure_runtime_dirs,
    init_csv,
    load_checkpoint,
    load_config,
    save_checkpoint,
    seed_everything,
    summarize_evaluator,
    write_csv_rows,
    write_json,
    write_text,
)
from dataset import build_datasets  # noqa: E402
from evaluate import TEST_METRIC_FIELDS, evaluate_checkpoint, persist_evaluation_outputs  # noqa: E402
from generate_report import generate_report  # noqa: E402
from plot_curves import plot_curves  # noqa: E402


METRIC_FIELDS = [
    "epoch",
    "lr",
    "train_loss",
    "val_loss",
    "train_oa",
    "val_oa",
    "train_mean_f1_5cls",
    "val_mean_f1_5cls",
    "train_mean_iou_5cls",
    "val_mean_iou_5cls",
    "train_mean_f1_6cls",
    "val_mean_f1_6cls",
    "train_mean_iou_6cls",
    "val_mean_iou_6cls",
    "train_nonfinite_batch_count",
    "val_nonfinite_batch_count",
    "train_skipped_batch_count",
    "val_skipped_batch_count",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Potsdam A2FPN ResNet-34 experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_r34_rgb.py",
        help="Path to the ResNet-34 config file.",
    )
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g. cpu or cuda.")
    parser.add_argument("--skip-test", action="store_true", help="Skip final best/last checkpoint evaluation.")
    parser.add_argument("--epochs-override", type=int, default=None, help="Override total training epochs.")
    parser.add_argument("--max-train-batches", type=int, default=None, help="Limit train batches per epoch for smoke tests.")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Limit val batches per epoch for smoke tests.")
    parser.add_argument("--print-freq", type=int, default=10, help="Print batch progress every N batches.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from a checkpoint.")
    return parser.parse_args()


def _build_dataloaders(config, device):
    train_dataset, val_dataset, _ = build_datasets(config)
    loader_kwargs = {
        "num_workers": config.num_workers,
        "pin_memory": config.pin_memory and device.type == "cuda",
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.val_batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    return train_loader, val_loader


def _build_optimizer(model, config):
    optimizer_name = getattr(config, "optimizer_name", "Adam").lower()
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    raise ValueError(f"Unsupported optimizer: {config.optimizer_name}")


def _build_scheduler(optimizer, config, total_epochs):
    scheduler_name = getattr(config, "scheduler_name", "Constant").lower()
    if scheduler_name == "poly":
        def poly_lambda(epoch_index):
            progress = min(epoch_index / float(total_epochs), 1.0)
            return max((1.0 - progress) ** config.poly_power, 0.0)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=poly_lambda)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)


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


def _run_epoch(
    model,
    loader,
    criterion,
    device,
    config,
    optimizer=None,
    scaler=None,
    epoch_index=None,
    split_name="train",
    max_batches=None,
    print_freq=10,
):
    from tools.metric import Evaluator

    is_train = optimizer is not None
    evaluator = Evaluator(num_class=config.num_classes)
    total_loss = 0.0
    total_samples = 0
    nonfinite_batch_count = 0
    skipped_batch_count = 0

    model.train(mode=is_train)
    total_batches = len(loader)
    for batch_index, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        grad_context = nullcontext() if is_train else torch.inference_mode()
        with grad_context:
            with torch.cuda.amp.autocast(enabled=config.use_amp and device.type == "cuda"):
                if (not is_train) and getattr(config, "use_tta", False):
                    logits = _apply_tta(model, images, config.tta_transforms)
                else:
                    logits = model(images)
                loss = criterion(logits, masks)

        loss_value = float(loss.detach().cpu().item())
        logits_finite = bool(torch.isfinite(logits).all().item())
        loss_finite = math.isfinite(loss_value)
        if not (loss_finite and logits_finite):
            nonfinite_batch_count += 1
            skipped_batch_count += 1
            sample_ids = batch.get("id", [])
            sample_preview = list(sample_ids[:3]) if sample_ids else []
            print(
                f"[Epoch {epoch_index}][{split_name}] non-finite batch skipped "
                f"batch={batch_index}/{total_batches} loss={loss_value} "
                f"logits_finite={logits_finite} samples={sample_preview}",
                flush=True,
            )
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            continue

        if is_train:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip_norm)
                optimizer.step()

        predictions = logits.argmax(dim=1)
        total_loss += loss_value * images.size(0)
        total_samples += images.size(0)

        for index in range(masks.shape[0]):
            evaluator.add_batch(
                masks[index].detach().cpu().numpy(),
                predictions[index].detach().cpu().numpy(),
            )

        if print_freq > 0 and (batch_index == 1 or batch_index % print_freq == 0 or batch_index == total_batches):
            prefix = f"[Epoch {epoch_index}][{split_name}]"
            print(
                f"{prefix} batch {batch_index}/{total_batches} "
                f"loss={loss_value:.4f} batch_size={images.size(0)}",
                flush=True,
            )

        if max_batches is not None and batch_index >= max_batches:
            break

    total_metrics, _ = summarize_evaluator(
        evaluator=evaluator,
        class_names=config.class_names,
        mean_metric_class_count=config.mean_metric_class_count,
    )
    average_loss = total_loss / max(total_samples, 1)
    epoch_stats = {
        "nonfinite_batch_count": nonfinite_batch_count,
        "skipped_batch_count": skipped_batch_count,
    }
    return average_loss, total_metrics, epoch_stats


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


def _build_checkpoint_state(model, optimizer, scheduler, scaler, epoch, best_metric, config):
    return {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": config_to_dict(config),
    }


def main():
    args = parse_args()
    config = load_config(args.config)
    ensure_runtime_dirs(config)
    seed_everything(config.seed)
    total_epochs = args.epochs_override or config.epochs

    device = choose_device(args.device)
    print(
        f"[Setup] device={device} experiment={config.experiment_name} "
        f"epochs={total_epochs} batch(train/val/test)="
        f"{config.train_batch_size}/{config.val_batch_size}/{config.test_batch_size} "
        f"lr={config.lr} optimizer={config.optimizer_name} "
        f"amp={config.use_amp} scheduler={config.scheduler_name}",
        flush=True,
    )

    model = build_model(config)
    model.to(device)
    optimizer = _build_optimizer(model, config)
    scheduler = _build_scheduler(optimizer, config, total_epochs)
    criterion = nn.CrossEntropyLoss(ignore_index=config.ignore_index)
    scaler = torch.cuda.amp.GradScaler(enabled=config.use_amp and device.type == "cuda")

    start_epoch = 1
    best_metric = float("-inf")

    metrics_csv = config.logs_dir / "metrics.csv"
    if args.resume is not None:
        checkpoint = load_checkpoint(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler_state = checkpoint.get("scaler_state_dict")
        if scaler_state is not None and scaler is not None:
            scaler.load_state_dict(scaler_state)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint.get("best_metric", best_metric))
        print(
            f"[Resume] checkpoint={args.resume} start_epoch={start_epoch} best_metric={best_metric:.4f}",
            flush=True,
        )
    else:
        write_text(config.checkpoints_dir / "model_summary.md", build_model_summary(model, config))
        write_json(config.checkpoints_dir / "train_config.json", config_to_dict(config))
        init_csv(metrics_csv, METRIC_FIELDS)

    train_loader, val_loader = _build_dataloaders(config, device)
    print(
        f"[Data] train_batches={len(train_loader)} val_batches={len(val_loader)} "
        f"train_samples={len(train_loader.dataset)} val_samples={len(val_loader.dataset)}",
        flush=True,
    )

    for epoch in range(start_epoch, total_epochs + 1):
        print(f"[Epoch {epoch}] starting", flush=True)
        train_loss, train_metrics, train_stats = _run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            config=config,
            optimizer=optimizer,
            scaler=scaler,
            epoch_index=epoch,
            split_name="train",
            max_batches=args.max_train_batches,
            print_freq=args.print_freq,
        )
        val_loss, val_metrics, val_stats = _run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            config=config,
            optimizer=None,
            scaler=None,
            epoch_index=epoch,
            split_name="val",
            max_batches=args.max_val_batches,
            print_freq=args.print_freq,
        )

        metric_row = {
            "epoch": epoch,
            "lr": f"{optimizer.param_groups[0]['lr']:.8f}",
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "train_oa": f"{train_metrics['oa']:.6f}",
            "val_oa": f"{val_metrics['oa']:.6f}",
            "train_mean_f1_5cls": f"{train_metrics['mean_f1_5cls']:.6f}",
            "val_mean_f1_5cls": f"{val_metrics['mean_f1_5cls']:.6f}",
            "train_mean_iou_5cls": f"{train_metrics['mean_iou_5cls']:.6f}",
            "val_mean_iou_5cls": f"{val_metrics['mean_iou_5cls']:.6f}",
            "train_mean_f1_6cls": f"{train_metrics['mean_f1_6cls']:.6f}",
            "val_mean_f1_6cls": f"{val_metrics['mean_f1_6cls']:.6f}",
            "train_mean_iou_6cls": f"{train_metrics['mean_iou_6cls']:.6f}",
            "val_mean_iou_6cls": f"{val_metrics['mean_iou_6cls']:.6f}",
            "train_nonfinite_batch_count": train_stats["nonfinite_batch_count"],
            "val_nonfinite_batch_count": val_stats["nonfinite_batch_count"],
            "train_skipped_batch_count": train_stats["skipped_batch_count"],
            "val_skipped_batch_count": val_stats["skipped_batch_count"],
        }
        append_csv_row(metrics_csv, METRIC_FIELDS, metric_row)
        plot_curves(metrics_csv, config.figures_dir)
        print(
            f"[Epoch {epoch}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_f1_5cls={train_metrics['mean_f1_5cls']:.4f} "
            f"val_f1_5cls={val_metrics['mean_f1_5cls']:.4f} "
            f"train_iou_5cls={train_metrics['mean_iou_5cls']:.4f} "
            f"val_iou_5cls={val_metrics['mean_iou_5cls']:.4f} "
            f"val_oa={val_metrics['oa']:.4f} "
            f"train_skipped={train_stats['skipped_batch_count']} "
            f"val_skipped={val_stats['skipped_batch_count']}",
            flush=True,
        )

        current_metric = val_metrics["mean_f1_5cls"]
        if current_metric > best_metric:
            best_metric = current_metric
            best_state = _build_checkpoint_state(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_metric,
                config=config,
            )
            save_checkpoint(config.checkpoints_dir / "best.ckpt", best_state)
            print(f"[Epoch {epoch}] updated best checkpoint: metric={best_metric:.4f}", flush=True)

        last_state = _build_checkpoint_state(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_metric=best_metric,
            config=config,
        )
        save_checkpoint(config.checkpoints_dir / "last.ckpt", last_state)

        scheduler.step()
        print(f"[Epoch {epoch}] finished lr_next={optimizer.param_groups[0]['lr']:.8f}", flush=True)

    if not args.skip_test:
        print("[Eval] evaluating best and last checkpoints", flush=True)
        test_rows = []
        for checkpoint_tag in ("best", "last"):
            total_metrics, per_class_rows = evaluate_checkpoint(
                config=config,
                checkpoint_path=config.checkpoints_dir / f"{checkpoint_tag}.ckpt",
                checkpoint_tag=checkpoint_tag,
                device=device,
                use_tta=config.use_tta,
            )
            persist_evaluation_outputs(config, checkpoint_tag, total_metrics, per_class_rows)
            test_rows.append(_format_test_metric_row(total_metrics))
        write_csv_rows(config.logs_dir / "test_metrics.csv", TEST_METRIC_FIELDS, test_rows)
        generate_report(config)
        print("[Eval] reports and tables generated", flush=True)


if __name__ == "__main__":
    main()
