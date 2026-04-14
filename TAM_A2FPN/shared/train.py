import argparse
import math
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
            append_csv_row,
            build_checkpoint_state,
            build_model,
            build_model_summary,
            choose_device,
            config_to_dict,
            ensure_runtime_dirs,
            init_csv,
            load_checkpoint,
            read_csv_rows,
            save_checkpoint,
            seed_everything,
            write_csv_rows,
            write_json,
            write_text,
        )
        from TAM_A2FPN.shared.dataset import build_datasets
        from TAM_A2FPN.shared.evaluate import TEST_METRIC_FIELDS, evaluate_checkpoint, persist_evaluation_outputs
        from TAM_A2FPN.shared.generate_report import generate_report
        from TAM_A2FPN.shared.plot_curves import plot_curves
        from TAM_A2FPN.shared.prepare_dataset import prepare_all_splits
        from TAM_A2FPN.shared.common import load_config, summarize_evaluator
    else:
        from .common import (
            append_csv_row,
            build_checkpoint_state,
            build_model,
            build_model_summary,
            choose_device,
            config_to_dict,
            ensure_runtime_dirs,
            init_csv,
            load_checkpoint,
            load_config,
            read_csv_rows,
            save_checkpoint,
            seed_everything,
            summarize_evaluator,
            write_csv_rows,
            write_json,
            write_text,
        )
        from .dataset import build_datasets
        from .evaluate import TEST_METRIC_FIELDS, evaluate_checkpoint, persist_evaluation_outputs
        from .generate_report import generate_report
        from .plot_curves import plot_curves
        from .prepare_dataset import prepare_all_splits
    return (
        append_csv_row,
        build_checkpoint_state,
        build_datasets,
        build_model,
        build_model_summary,
        choose_device,
        config_to_dict,
        ensure_runtime_dirs,
        evaluate_checkpoint,
        generate_report,
        init_csv,
        load_checkpoint,
        load_config,
        persist_evaluation_outputs,
        plot_curves,
        prepare_all_splits,
        read_csv_rows,
        save_checkpoint,
        seed_everything,
        summarize_evaluator,
        write_csv_rows,
        write_json,
        write_text,
        TEST_METRIC_FIELDS,
    )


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


def parse_args(argv=None, default_config=None):
    parser = argparse.ArgumentParser(description="Train a TAM_A2FPN experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        required=default_config is None,
        help="Path to the experiment config file.",
    )
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g. cpu or cuda.")
    parser.add_argument("--force-prepare", action="store_true", help="Rebuild prepared 512x512 patches.")
    parser.add_argument("--skip-test", action="store_true", help="Skip final best/last checkpoint evaluation.")
    parser.add_argument("--resume", action="store_true", help="Resume from the experiment's last checkpoint.")
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Resume from a specific checkpoint path. Implies --resume.",
    )
    parser.add_argument("--epochs-override", type=int, default=None, help="Override total training epochs.")
    parser.add_argument("--max-train-batches", type=int, default=None, help="Limit train batches per epoch for smoke tests.")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Limit val batches per epoch for smoke tests.")
    parser.add_argument("--print-freq", type=int, default=10, help="Print batch progress every N batches.")
    return parser.parse_args(args=argv)


def _processed_data_ready(config):
    required_dirs = (
        config.train_image_dir,
        config.train_mask_dir,
        config.val_image_dir,
        config.val_mask_dir,
        config.test_image_dir,
        config.test_mask_dir,
    )
    return all(Path(path).exists() and any(Path(path).iterdir()) for path in required_dirs)


def _build_dataloaders(config, device, build_datasets):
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


def _build_scheduler(optimizer, config, total_epochs):
    scheduler_name = getattr(config, "scheduler_name", "Constant").lower()

    if scheduler_name == "poly":
        def poly_lambda(epoch_index):
            progress = min(epoch_index / float(total_epochs), 1.0)
            return max((1.0 - progress) ** config.poly_power, 0.0)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=poly_lambda)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)


def _build_optimizer(model, config):
    optimizer_name = getattr(config, "optimizer_name", "Adam").lower()
    if optimizer_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    raise ValueError(f"Unsupported optimizer: {config.optimizer_name}")


def _run_epoch(
    model,
    loader,
    criterion,
    device,
    config,
    summarize_evaluator,
    optimizer=None,
    scaler=None,
    epoch_index=None,
    split_name="train",
    max_batches=None,
    print_freq=10,
):
    if __package__ in (None, ""):
        import sys

        seg_root = Path(__file__).resolve().parents[2]
        if str(seg_root) not in sys.path:
            sys.path.insert(0, str(seg_root))
        from TAM_A2FPN.shared.common import Evaluator
    else:
        from .common import Evaluator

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

        with torch.cuda.amp.autocast(enabled=config.use_amp and device.type == "cuda"):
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
            print(
                f"[Epoch {epoch_index}][{split_name}] batch {batch_index}/{total_batches} "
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


def _resolve_resume_checkpoint(args, config):
    if args.resume_checkpoint is not None:
        return Path(args.resume_checkpoint)
    if args.resume:
        return Path(config.checkpoints_dir) / "last.ckpt"
    return None


def _restore_training_state(
    load_checkpoint_fn,
    checkpoint_path,
    model,
    optimizer,
    scheduler,
    scaler,
    device,
):
    checkpoint = load_checkpoint_fn(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)

    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_metric = float(checkpoint.get("best_metric", float("-inf")))
    best_checkpoint_path = Path(checkpoint_path).with_name("best.ckpt")
    if best_checkpoint_path.exists():
        best_checkpoint = load_checkpoint_fn(best_checkpoint_path, map_location="cpu")
        best_metric = max(best_metric, float(best_checkpoint.get("best_metric", float("-inf"))))
    return start_epoch, best_metric


def main(argv=None, default_config=None):
    (
        append_csv_row,
        build_checkpoint_state,
        build_datasets,
        build_model,
        build_model_summary,
        choose_device,
        config_to_dict,
        ensure_runtime_dirs,
        evaluate_checkpoint,
        generate_report,
        init_csv,
        load_checkpoint,
        load_config,
        persist_evaluation_outputs,
        plot_curves,
        prepare_all_splits,
        read_csv_rows,
        save_checkpoint,
        seed_everything,
        summarize_evaluator,
        write_csv_rows,
        write_json,
        write_text,
        TEST_METRIC_FIELDS,
    ) = _import_helpers()
    args = parse_args(argv=argv, default_config=default_config)
    config = load_config(args.config)
    ensure_runtime_dirs(config)
    seed_everything(config.seed)
    total_epochs = args.epochs_override or config.epochs

    if args.force_prepare or not _processed_data_ready(config):
        prepare_all_splits(config, force=args.force_prepare)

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
    write_text(config.checkpoints_dir / "model_summary.md", build_model_summary(model, config))
    write_json(config.checkpoints_dir / "train_config.json", config_to_dict(config))
    model.to(device)

    train_loader, val_loader = _build_dataloaders(config, device, build_datasets)
    print(
        f"[Data] train_batches={len(train_loader)} val_batches={len(val_loader)} "
        f"train_samples={len(train_loader.dataset)} val_samples={len(val_loader.dataset)}",
        flush=True,
    )
    optimizer = _build_optimizer(model, config)
    scheduler = _build_scheduler(optimizer, config, total_epochs)
    criterion = nn.CrossEntropyLoss(ignore_index=config.ignore_index)
    scaler = torch.cuda.amp.GradScaler(enabled=config.use_amp and device.type == "cuda")

    metrics_csv = config.logs_dir / "metrics.csv"
    resume_checkpoint = _resolve_resume_checkpoint(args, config)
    start_epoch = 1
    best_metric = float("-inf")

    if resume_checkpoint is not None:
        if not Path(resume_checkpoint).exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint}")
        start_epoch, best_metric = _restore_training_state(
            load_checkpoint_fn=load_checkpoint,
            checkpoint_path=resume_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
        )
        existing_rows = read_csv_rows(metrics_csv)
        if not existing_rows:
            init_csv(metrics_csv, METRIC_FIELDS)
        print(
            f"[Resume] checkpoint={resume_checkpoint} "
            f"start_epoch={start_epoch} best_metric={best_metric:.4f}",
            flush=True,
        )
    else:
        init_csv(metrics_csv, METRIC_FIELDS)

    if start_epoch > total_epochs:
        print(
            f"[Resume] checkpoint epoch already reached target total epochs "
            f"(start_epoch={start_epoch}, total_epochs={total_epochs})",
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
            summarize_evaluator=summarize_evaluator,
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
            summarize_evaluator=summarize_evaluator,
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
            best_state = build_checkpoint_state(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_metric=best_metric,
                config=config,
                scaler=scaler,
            )
            save_checkpoint(config.checkpoints_dir / "best.ckpt", best_state)
            print(f"[Epoch {epoch}] updated best checkpoint: metric={best_metric:.4f}", flush=True)

        last_state = build_checkpoint_state(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_metric=best_metric,
            config=config,
            scaler=scaler,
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
