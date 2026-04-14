import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import torch


BASELINE_SCRIPTS = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_Baseline/scripts")
if str(BASELINE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BASELINE_SCRIPTS))

from common import (  # noqa: E402
    build_model,
    build_model_summary,
    config_to_dict,
    load_config,
    write_json,
    write_text,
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare an isolated low-LR continuation run from the R34 best checkpoint."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_r34_rgb.py",
        help="Path to the original R34 config file.",
    )
    parser.add_argument(
        "--source-ckpt",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "checkpoints" / "best.ckpt",
        help="Checkpoint to continue from. Defaults to the original best checkpoint.",
    )
    parser.add_argument("--lr", type=float, default=3e-5, help="New learning rate for continuation.")
    parser.add_argument(
        "--extra-epochs",
        type=int,
        default=30,
        help="Additional epochs to train after the source checkpoint epoch.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device passed to train.py, e.g. cpu, cuda, or cuda:0.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually launch the continuation training after preparation.",
    )
    parser.add_argument("--skip-test", action="store_true", help="Pass --skip-test to the existing train script.")
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Pass through to train.py for CPU smoke tests.",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Pass through to train.py for CPU smoke tests.",
    )
    parser.add_argument(
        "--print-freq",
        type=int,
        default=10,
        help="Pass through to train.py to control log frequency.",
    )
    return parser.parse_args()


def _format_lr_slug(lr_value):
    text = f"{lr_value:.10g}"
    return text.replace("-", "m").replace(".", "p")


def _continuation_name(source_epoch, lr_value, extra_epochs):
    return f"from_best_e{source_epoch:03d}_lr{_format_lr_slug(lr_value)}_plus{extra_epochs}"


def _read_csv_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _write_csv_rows(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _ensure_missing_or_prepared(continuation_root, manifest_path, expected_name, allow_existing):
    if not continuation_root.exists():
        return
    if not allow_existing:
        raise FileExistsError(
            f"Continuation directory already exists: {continuation_root}. "
            "Refusing to overwrite an existing result directory."
        )
    if not manifest_path.exists():
        raise FileExistsError(
            f"Continuation directory exists but manifest is missing: {continuation_root}. "
            "Refusing to reuse a directory that was not prepared by this script."
        )
    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest.get("continuation_name") != expected_name:
        raise FileExistsError(
            f"Continuation directory exists with a different manifest name: {continuation_root}."
        )


def _patch_optimizer_state(optimizer_state, new_lr):
    for group in optimizer_state.get("param_groups", []):
        group["lr"] = new_lr
        if "initial_lr" in group:
            group["initial_lr"] = new_lr


def _patch_scheduler_state(scheduler_state, new_lr):
    if "base_lrs" in scheduler_state:
        scheduler_state["base_lrs"] = [new_lr for _ in scheduler_state["base_lrs"]]
    if "_last_lr" in scheduler_state:
        scheduler_state["_last_lr"] = [new_lr for _ in scheduler_state["_last_lr"]]


def _write_derived_config(derived_config_path, base_config_path, continuation_root, experiment_name, total_epochs, lr_value):
    content = f"""from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(r"{base_config_path}")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "{experiment_name}"
experiment_root = Path(r"{continuation_root}")
epochs = {total_epochs}
lr = {lr_value!r}
checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"
"""
    write_text(derived_config_path, content)


def _prepare_metrics_copy(source_metrics_path, target_metrics_path, source_epoch):
    rows = _read_csv_rows(source_metrics_path)
    if not rows:
        _write_csv_rows(target_metrics_path, METRIC_FIELDS, [])
        return 0

    kept_rows = [row for row in rows if int(row["epoch"]) <= source_epoch]
    _write_csv_rows(target_metrics_path, METRIC_FIELDS, kept_rows)
    return len(kept_rows)


def _build_train_command(train_script_path, derived_config_path, patched_resume_ckpt, total_epochs, args):
    command = [
        sys.executable,
        str(train_script_path),
        "--config",
        str(derived_config_path),
        "--resume",
        str(patched_resume_ckpt),
        "--epochs-override",
        str(total_epochs),
        "--device",
        str(args.device),
        "--print-freq",
        str(args.print_freq),
    ]
    if args.skip_test:
        command.append("--skip-test")
    if args.max_train_batches is not None:
        command.extend(["--max-train-batches", str(args.max_train_batches)])
    if args.max_val_batches is not None:
        command.extend(["--max-val-batches", str(args.max_val_batches)])
    return command


def _select_resume_checkpoint(continuation_root, seeded_resume_path):
    continuation_last_ckpt = continuation_root / "checkpoints" / "last.ckpt"
    if continuation_last_ckpt.exists():
        return continuation_last_ckpt, "continuation_last"
    return seeded_resume_path, "seeded_best"


def _prepare_continuation(args):
    base_config = load_config(args.config)
    experiment_root = Path(base_config.experiment_root)
    continuation_name = _continuation_name(
        source_epoch=torch.load(args.source_ckpt, map_location="cpu")["epoch"],
        lr_value=args.lr,
        extra_epochs=args.extra_epochs,
    )
    continuation_root = experiment_root / "continuations" / continuation_name
    manifest_path = continuation_root / "resume_manifest.json"
    _ensure_missing_or_prepared(continuation_root, manifest_path, continuation_name, allow_existing=args.run)

    source_checkpoint = torch.load(args.source_ckpt, map_location="cpu")
    source_epoch = int(source_checkpoint["epoch"])
    best_metric = float(source_checkpoint.get("best_metric", float("-inf")))
    total_epochs = source_epoch + args.extra_epochs

    if not continuation_root.exists():
        for relative_dir in ("checkpoints", "logs", "figures", "tables", "reports", "configs"):
            (continuation_root / relative_dir).mkdir(parents=True, exist_ok=False)

        continuation_experiment_name = f"{base_config.experiment_name}_{continuation_name}"
        derived_config_path = continuation_root / "configs" / "derived_resume_config.py"
        _write_derived_config(
            derived_config_path=derived_config_path,
            base_config_path=Path(args.config).resolve(),
            continuation_root=continuation_root,
            experiment_name=continuation_experiment_name,
            total_epochs=total_epochs,
            lr_value=args.lr,
        )
        derived_config = load_config(derived_config_path)

        patched_resume = deepcopy(source_checkpoint)
        _patch_optimizer_state(patched_resume["optimizer_state_dict"], args.lr)
        _patch_scheduler_state(patched_resume["scheduler_state_dict"], args.lr)
        patched_resume["config"] = config_to_dict(derived_config)

        patched_resume_path = continuation_root / "checkpoints" / "resume_from_best_lr_drop.ckpt"
        torch.save(patched_resume, patched_resume_path)
        torch.save(patched_resume, continuation_root / "checkpoints" / "best.ckpt")

        model = build_model(derived_config)
        write_text(
            continuation_root / "checkpoints" / "model_summary.md",
            build_model_summary(model, derived_config),
        )
        write_json(
            continuation_root / "checkpoints" / "train_config.json",
            config_to_dict(derived_config),
        )

        copied_metric_rows = _prepare_metrics_copy(
            source_metrics_path=Path(base_config.logs_dir) / "metrics.csv",
            target_metrics_path=continuation_root / "logs" / "metrics.csv",
            source_epoch=source_epoch,
        )

        manifest = {
            "continuation_name": continuation_name,
            "source_config": str(Path(args.config).resolve()),
            "source_checkpoint": str(Path(args.source_ckpt).resolve()),
            "source_metrics_csv": str(Path(base_config.logs_dir) / "metrics.csv"),
            "source_epoch": source_epoch,
            "source_best_metric": best_metric,
            "source_lr": source_checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"],
            "new_lr": args.lr,
            "extra_epochs": args.extra_epochs,
            "target_total_epochs": total_epochs,
            "copied_metric_rows": copied_metric_rows,
            "continuation_root": str(continuation_root),
            "derived_config": str(derived_config_path),
            "resume_checkpoint": str(patched_resume_path),
            "best_checkpoint_seeded": str(continuation_root / "checkpoints" / "best.ckpt"),
        }
        write_json(manifest_path, manifest)
    else:
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        continuation_root = Path(manifest["continuation_root"])
        derived_config_path = Path(manifest["derived_config"])
        patched_resume_path = Path(manifest["resume_checkpoint"])
        source_epoch = int(manifest["source_epoch"])
        total_epochs = int(manifest["target_total_epochs"])
        best_metric = float(manifest["source_best_metric"])

    active_resume_checkpoint, resume_mode = _select_resume_checkpoint(
        continuation_root=continuation_root,
        seeded_resume_path=patched_resume_path,
    )

    train_command = _build_train_command(
        train_script_path=Path(__file__).resolve().parent / "train.py",
        derived_config_path=derived_config_path,
        patched_resume_ckpt=active_resume_checkpoint,
        total_epochs=total_epochs,
        args=args,
    )

    return {
        "continuation_root": continuation_root,
        "manifest_path": manifest_path,
        "derived_config_path": derived_config_path,
        "patched_resume_path": patched_resume_path,
        "active_resume_checkpoint": active_resume_checkpoint,
        "resume_mode": resume_mode,
        "source_epoch": source_epoch,
        "best_metric": best_metric,
        "total_epochs": total_epochs,
        "train_command": train_command,
    }


def main():
    args = parse_args()
    prepared = _prepare_continuation(args)
    continuation_root = prepared["continuation_root"]
    train_command = prepared["train_command"]

    print(
        f"[Prepared] continuation_root={continuation_root} "
        f"source_epoch={prepared['source_epoch']} "
        f"target_total_epochs={prepared['total_epochs']} "
        f"new_lr={args.lr}",
        flush=True,
    )
    print(f"[Prepared] manifest={prepared['manifest_path']}", flush=True)
    print(f"[Prepared] derived_config={prepared['derived_config_path']}", flush=True)
    print(f"[Prepared] seeded_resume_checkpoint={prepared['patched_resume_path']}", flush=True)
    print(
        f"[Prepared] active_resume_checkpoint={prepared['active_resume_checkpoint']} "
        f"mode={prepared['resume_mode']}",
        flush=True,
    )
    print("[Prepared] training command:", flush=True)
    print(" ".join(train_command), flush=True)

    if not args.run:
        print("[Prepared] dry run only, training was not started.", flush=True)
        return

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if str(args.device).lower() == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    print(f"[Run] launching continuation training on device={args.device}", flush=True)
    subprocess.run(train_command, check=True, env=env)


if __name__ == "__main__":
    main()
