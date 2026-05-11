import importlib.util
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_bgadr_1024_overlap768.py"
R34_TRAIN = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/scripts/train.py")


def _ensure_default_config_arg():
    if "--config" not in sys.argv:
        sys.argv.extend(["--config", str(DEFAULT_CONFIG)])


def _load_r34_train_module():
    spec = importlib.util.spec_from_file_location("a2fpn_r34_train_reused_bgadr", R34_TRAIN)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


module = _load_r34_train_module()
_base_build_model = module.build_model


def _extract_model_state(checkpoint):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def _partial_warm_start(model, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        print(f"[WarmStart] checkpoint missing, skipped: {checkpoint_path}", flush=True)
        return

    checkpoint = module.load_checkpoint(checkpoint_path, map_location="cpu")
    source_state = _extract_model_state(checkpoint)
    target_state = model.state_dict()
    loadable = {}
    skipped = []

    for name, tensor in source_state.items():
        if name in target_state and target_state[name].shape == tensor.shape:
            loadable[name] = tensor
        else:
            skipped.append(name)

    target_state.update(loadable)
    model.load_state_dict(target_state, strict=True)
    print(
        f"[WarmStart] loaded={len(loadable)} skipped={len(skipped)} "
        f"checkpoint={checkpoint_path}",
        flush=True,
    )


def build_model(config):
    model = _base_build_model(config)
    warm_start_checkpoint = getattr(config, "warm_start_checkpoint", None)
    fallback_checkpoints = list(getattr(config, "warm_start_fallback_checkpoints", []))
    candidate_checkpoints = []
    if warm_start_checkpoint is not None:
        candidate_checkpoints.append(Path(warm_start_checkpoint))
    candidate_checkpoints.extend(Path(path) for path in fallback_checkpoints)

    for checkpoint_path in candidate_checkpoints:
        if checkpoint_path.exists():
            if warm_start_checkpoint is not None and checkpoint_path != Path(warm_start_checkpoint):
                print(
                    f"[WarmStart] primary checkpoint missing, using fallback: {checkpoint_path}",
                    flush=True,
                )
            _partial_warm_start(model, checkpoint_path)
            break
    else:
        if candidate_checkpoints:
            print(
                "[WarmStart] no configured checkpoint exists, skipped: "
                + ", ".join(str(path) for path in candidate_checkpoints),
                flush=True,
            )
    _apply_freeze_policy(model, config)
    return model


def _is_new_parameter(name):
    return (
        name.startswith("bgadr_branch.")
        or name in {"alpha", "gamma_att", "gamma_edge", "gamma_build", "build_beta"}
    )


def _apply_freeze_policy(model, config):
    if not getattr(config, "freeze_baseline_params", False):
        return

    trainable_count = 0
    frozen_count = 0
    for name, parameter in model.named_parameters():
        if _is_new_parameter(name):
            parameter.requires_grad = True
            trainable_count += parameter.numel()
        else:
            parameter.requires_grad = False
            frozen_count += parameter.numel()

    print(
        "[Freeze] baseline params frozen; "
        f"trainable_new_params={trainable_count:,} frozen_params={frozen_count:,}",
        flush=True,
    )


def _set_frozen_modules_eval(model, config):
    if not getattr(config, "freeze_baseline_params", False):
        return
    for module in model.modules():
        local_params = list(module.parameters(recurse=False))
        if local_params and all(not parameter.requires_grad for parameter in local_params):
            module.eval()


def _build_optimizer(model, config):
    optimizer_name = getattr(config, "optimizer_name", "Adam").lower()
    baseline_lr = float(getattr(config, "baseline_lr", getattr(config, "lr", 1e-4)))
    new_lr = float(getattr(config, "new_lr", getattr(config, "lr", 1e-4)))

    baseline_params = []
    new_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if _is_new_parameter(name):
            new_params.append(parameter)
        else:
            baseline_params.append(parameter)

    param_groups = [
        {"params": baseline_params, "lr": baseline_lr},
        {"params": new_params, "lr": new_lr},
    ]
    param_groups = [group for group in param_groups if group["params"]]

    if optimizer_name == "adam":
        return torch.optim.Adam(param_groups, weight_decay=config.weight_decay)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)
    raise ValueError(f"Unsupported optimizer: {config.optimizer_name}")


def _masked_bce_with_logits(logits, targets, valid_mask):
    loss_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss_map = loss_map * valid_mask
    return loss_map.sum() / valid_mask.sum().clamp_min(1.0)


def _soft_dice_loss_with_logits(logits, targets, valid_mask, eps=1e-6):
    probs = torch.sigmoid(logits) * valid_mask
    targets = targets * valid_mask
    intersection = (probs * targets).sum()
    denominator = probs.sum() + targets.sum()
    return 1.0 - (2.0 * intersection + eps) / (denominator + eps)


def _tversky_loss_with_logits(logits, targets, valid_mask, alpha=0.3, beta=0.7, eps=1e-6):
    probs = torch.sigmoid(logits) * valid_mask
    targets = targets * valid_mask
    true_pos = (probs * targets).sum()
    false_pos = (probs * (1.0 - targets) * valid_mask).sum()
    false_neg = ((1.0 - probs) * targets * valid_mask).sum()
    score = (true_pos + eps) / (true_pos + alpha * false_pos + beta * false_neg + eps)
    return 1.0 - score


def _building_edge_target(building_target, valid_mask, kernel_size=3):
    padding = kernel_size // 2
    building_target = building_target * valid_mask
    dilated = F.max_pool2d(building_target, kernel_size=kernel_size, stride=1, padding=padding)
    eroded = 1.0 - F.max_pool2d(1.0 - building_target, kernel_size=kernel_size, stride=1, padding=padding)
    edge = (dilated - eroded).clamp(0.0, 1.0)
    return edge * valid_mask


def _compute_total_loss(seg_criterion, seg_logits, masks, aux_outputs=None, config=None):
    seg_loss = seg_criterion(seg_logits, masks)
    build_loss = seg_loss.new_zeros(())
    edge_loss = seg_loss.new_zeros(())

    if aux_outputs is None:
        total_loss = seg_loss
        return total_loss, seg_loss, build_loss, edge_loss

    if torch.is_tensor(aux_outputs):
        aux_outputs = {"build_logits": aux_outputs}

    building_target = (masks == config.building_class_index).float().unsqueeze(1)
    valid_mask = (masks != config.ignore_index).float().unsqueeze(1)

    build_logits = aux_outputs.get("build_logits")
    if build_logits is not None:
        tversky_alpha = float(getattr(config, "building_tversky_alpha", 0.3))
        tversky_beta = float(getattr(config, "building_tversky_beta", 0.7))
        build_loss = _tversky_loss_with_logits(
            build_logits,
            building_target,
            valid_mask,
            alpha=tversky_alpha,
            beta=tversky_beta,
        )

    edge_logits = aux_outputs.get("edge_logits")
    if edge_logits is not None and getattr(config, "use_edge_aux", False):
        edge_target = _building_edge_target(building_target, valid_mask)
        edge_bce = _masked_bce_with_logits(edge_logits, edge_target, valid_mask)
        edge_dice = _soft_dice_loss_with_logits(edge_logits, edge_target, valid_mask)
        edge_loss = 0.5 * edge_bce + 0.5 * edge_dice

    lambda_build = float(getattr(config, "lambda_build", 0.2))
    lambda_edge = float(getattr(config, "lambda_edge", 0.05))
    total_loss = seg_loss + lambda_build * build_loss + lambda_edge * edge_loss
    return total_loss, seg_loss, build_loss, edge_loss


def _logits_are_finite(seg_logits, aux_outputs):
    logits_finite = bool(torch.isfinite(seg_logits).all().item())
    if aux_outputs is None:
        return logits_finite
    if torch.is_tensor(aux_outputs):
        return logits_finite and bool(torch.isfinite(aux_outputs).all().item())
    for value in aux_outputs.values():
        if value is not None:
            logits_finite = logits_finite and bool(torch.isfinite(value).all().item())
    return logits_finite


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
    if is_train:
        _set_frozen_modules_eval(model, config)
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
                    logits = module._apply_tta(model, images, config.tta_transforms)
                else:
                    if is_train and (getattr(config, "use_build_aux", False) or getattr(config, "use_edge_aux", False)):
                        logits = model(images, return_aux=True)
                    else:
                        logits = model(images)

                if isinstance(logits, tuple):
                    seg_logits, aux_outputs = logits
                else:
                    seg_logits = logits
                    aux_outputs = None

                loss, _, _, _ = _compute_total_loss(
                    seg_criterion=criterion,
                    seg_logits=seg_logits,
                    masks=masks,
                    aux_outputs=aux_outputs,
                    config=config,
                )

        loss_value = float(loss.detach().cpu().item())
        logits_finite = _logits_are_finite(seg_logits, aux_outputs)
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

        predictions = seg_logits.argmax(dim=1)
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

    total_metrics, per_class_rows = module.summarize_evaluator(
        evaluator=evaluator,
        class_names=config.class_names,
        mean_metric_class_count=config.mean_metric_class_count,
    )
    average_loss = total_loss / max(total_samples, 1)
    epoch_stats = {
        "nonfinite_batch_count": nonfinite_batch_count,
        "skipped_batch_count": skipped_batch_count,
    }
    total_metrics = module.attach_monitor_metrics(total_metrics, per_class_rows, config)
    return average_loss, total_metrics, epoch_stats


module.build_model = build_model
module._build_optimizer = _build_optimizer
module._run_epoch = _run_epoch


_base_main = module.main


def _apply_resume_lr_override(optimizer, config):
    if not getattr(config, "resume_lr_override", False):
        return
    baseline_lr = float(getattr(config, "baseline_lr", getattr(config, "lr", 1e-4)))
    new_lr = float(getattr(config, "new_lr", baseline_lr))
    if len(optimizer.param_groups) == 1:
        optimizer.param_groups[0]["lr"] = baseline_lr
    else:
        optimizer.param_groups[0]["lr"] = baseline_lr
        optimizer.param_groups[1]["lr"] = new_lr
    print(
        f"[Resume] lr override applied baseline_lr={baseline_lr:.8f} new_lr={new_lr:.8f}",
        flush=True,
    )


def _apply_resume_scheduler_lr_override(scheduler, optimizer, config):
    if not getattr(config, "resume_lr_override", False):
        return
    current_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    scheduler.base_lrs = list(current_lrs)
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = list(current_lrs)
    print(
        "[Resume] scheduler lr override applied "
        + ", ".join(f"group{i}={lr:.8f}" for i, lr in enumerate(current_lrs)),
        flush=True,
    )


def main():
    original_load_checkpoint = module.load_checkpoint
    original_init_csv = module.init_csv
    original_append_csv_row = module.append_csv_row
    original_write_json = module.write_json
    original_write_text = module.write_text

    def patched_load_checkpoint(path, map_location="cpu"):
        checkpoint = original_load_checkpoint(path, map_location=map_location)
        return checkpoint

    module.load_checkpoint = patched_load_checkpoint

    def patched_append_csv_row(path, fieldnames, row):
        path = Path(path)
        if not path.exists():
            original_init_csv(path, fieldnames)
        original_append_csv_row(path, fieldnames, row)

    module.append_csv_row = patched_append_csv_row

    # Patch by wrapping optimizer.load_state_dict through a lightweight subclass hook is
    # unnecessarily invasive. Instead, patch the train module main loop inputs by
    # monkey-patching torch optimizer state loading after the original call site.
    original_adam_load = torch.optim.Adam.load_state_dict
    original_adamw_load = torch.optim.AdamW.load_state_dict
    original_lambda_lr_load = torch.optim.lr_scheduler.LambdaLR.load_state_dict

    def patched_adam_load(self, state_dict):
        result = original_adam_load(self, state_dict)
        config = module.load_config(module.parse_args().config)
        _apply_resume_lr_override(self, config)
        return result

    def patched_adamw_load(self, state_dict):
        result = original_adamw_load(self, state_dict)
        config = module.load_config(module.parse_args().config)
        _apply_resume_lr_override(self, config)
        return result

    def patched_lambda_lr_load(self, state_dict):
        result = original_lambda_lr_load(self, state_dict)
        config = module.load_config(module.parse_args().config)
        _apply_resume_scheduler_lr_override(self, self.optimizer, config)
        return result

    torch.optim.Adam.load_state_dict = patched_adam_load
    torch.optim.AdamW.load_state_dict = patched_adamw_load
    torch.optim.lr_scheduler.LambdaLR.load_state_dict = patched_lambda_lr_load
    try:
        _base_main()
    finally:
        module.load_checkpoint = original_load_checkpoint
        module.init_csv = original_init_csv
        module.append_csv_row = original_append_csv_row
        module.write_json = original_write_json
        module.write_text = original_write_text
        torch.optim.Adam.load_state_dict = original_adam_load
        torch.optim.AdamW.load_state_dict = original_adamw_load
        torch.optim.lr_scheduler.LambdaLR.load_state_dict = original_lambda_lr_load


if __name__ == "__main__":
    _ensure_default_config_arg()
    main()
