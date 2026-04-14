import csv
import importlib.util
import inspect
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SEG_ROOT = PACKAGE_ROOT.parent
GEOSEG_ROOT = SEG_ROOT / "GeoSeg"

for path in (SEG_ROOT, GEOSEG_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from tools.metric import Evaluator  # noqa: E402


def load_config(config_path):
    config_path = Path(config_path).resolve()
    spec = importlib.util.spec_from_file_location(config_path.stem, config_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    config_dict = {}
    for name, value in module.__dict__.items():
        if name.startswith("_") or name.startswith("__"):
            continue
        if inspect.ismodule(value) or inspect.isclass(value) or inspect.isfunction(value):
            continue
        config_dict[name] = value
    return SimpleNamespace(**config_dict)


def _to_serializable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, SimpleNamespace):
        return {key: _to_serializable(val) for key, val in vars(value).items()}
    if isinstance(value, dict):
        return {key: _to_serializable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def config_to_dict(config):
    return {key: _to_serializable(value) for key, value in vars(config).items()}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_runtime_dirs(config):
    for path in (
        config.checkpoints_dir,
        config.logs_dir,
        config.figures_dir,
        config.tables_dir,
        config.reports_dir,
        config.processed_data_root,
    ):
        Path(path).mkdir(parents=True, exist_ok=True)


def dynamic_import_class(module_path, class_name):
    module_path = Path(module_path).resolve()
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def build_model(config):
    model_cls = dynamic_import_class(config.model_source, getattr(config, "model_class_name", "A2FPN"))
    model_kwargs = dict(getattr(config, "model_kwargs", {}))
    model_kwargs.setdefault("band", config.band)
    model_kwargs.setdefault("class_num", config.num_classes)
    return model_cls(**model_kwargs)


def build_model_summary(model, config):
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    input_shape = (1, config.band, config.patch_size, config.patch_size)
    model_device = next(model.parameters()).device
    with torch.no_grad():
        sample = torch.zeros(input_shape, dtype=torch.float32, device=model_device)
        output = model(sample)

    lines = [
        "# Model Summary",
        "",
        f"- Model source: `{config.model_source}`",
        f"- Model class: `{model.__class__.__name__}`",
        f"- Input shape: `{input_shape}`",
        f"- Output shape: `{tuple(output.shape)}`",
        f"- Total parameters: `{total_params:,}`",
        f"- Trainable parameters: `{trainable_params:,}`",
    ]
    return "\n".join(lines) + "\n"


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(_to_serializable(payload), file, ensure_ascii=False, indent=2)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write(text)


def init_csv(path, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()


def append_csv_row(path, fieldnames, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writerow(row)


def write_csv_rows(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def markdown_table(headers, rows):
    header_row = "| " + " | ".join(headers) + " |"
    separator_row = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_rows = ["| " + " | ".join(str(row.get(header, "")) for header in headers) + " |" for row in rows]
    return "\n".join([header_row, separator_row] + body_rows)


def save_markdown_table(path, headers, rows, title=None):
    content = []
    if title:
        content.extend([title, ""])
    content.append(markdown_table(headers, rows))
    write_text(path, "\n".join(content) + "\n")


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, map_location="cpu"):
    return torch.load(Path(path), map_location=map_location)


def choose_device(device_arg=None):
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def summarize_evaluator(evaluator, class_names, mean_metric_class_count):
    precision = np.nan_to_num(evaluator.Precision(), nan=0.0)
    recall = np.nan_to_num(evaluator.Recall(), nan=0.0)
    f1 = np.nan_to_num(evaluator.F1(), nan=0.0)
    iou = np.nan_to_num(evaluator.Intersection_over_Union(), nan=0.0)
    accuracy = np.nan_to_num(evaluator.Pixel_Accuracy_Class(), nan=0.0)
    oa = float(np.nan_to_num(evaluator.OA(), nan=0.0))

    total_metrics = {
        "oa": oa,
        "mean_f1_5cls": float(np.mean(f1[:mean_metric_class_count])),
        "mean_iou_5cls": float(np.mean(iou[:mean_metric_class_count])),
        "mean_f1_6cls": float(np.mean(f1)),
        "mean_iou_6cls": float(np.mean(iou)),
    }

    per_class_rows = []
    for index, class_name in enumerate(class_names):
        per_class_rows.append(
            {
                "Class": class_name,
                "Precision": f"{precision[index]:.6f}",
                "Recall": f"{recall[index]:.6f}",
                "F1": f"{f1[index]:.6f}",
                "IoU": f"{iou[index]:.6f}",
                "Accuracy": f"{accuracy[index]:.6f}",
            }
        )
    return total_metrics, per_class_rows


def build_checkpoint_state(model, optimizer, scheduler, epoch, best_metric, config, scaler=None):
    state = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": config_to_dict(config),
    }
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    return state
