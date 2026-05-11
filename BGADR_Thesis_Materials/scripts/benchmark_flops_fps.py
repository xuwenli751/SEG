from __future__ import annotations

import csv
import importlib.util
import sys
import time
from pathlib import Path

import torch
from torch import nn


ROOT = Path("/root/autodl-tmp/SEG")
OUT = ROOT / "BGADR_Thesis_Materials"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"
BASELINE_SCRIPTS = ROOT / "A2FPN_Potsdam_Baseline/scripts"
if str(BASELINE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BASELINE_SCRIPTS))

from common import build_model, load_checkpoint, load_config  # noqa: E402


MODELS = [
    {
        "name": "Baseline",
        "config": ROOT / "A2FPN_Potsdam_R34/configs/potsdam_a2fpn_r34_rgb_1024_overlap768.py",
        "checkpoint": ROOT
        / "A2FPN_Potsdam_R34/continuations/from_best_e075_lr3em05_plus30/checkpoints/resume_from_best_lr_drop.ckpt",
    },
    {
        "name": "Ours",
        "config": ROOT / "A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_nobuild_noedge_full30_1024_overlap768.py",
        "checkpoint": ROOT / "A2FPN_BGADR/runs/NoBuildNoEdge_Full30/checkpoints/best_buildmix.ckpt",
    },
]


def normalize_output(output):
    if isinstance(output, dict):
        return output.get("logits", output.get("seg_logits"))
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def load_model(config_path: Path, checkpoint_path: Path, device: torch.device) -> tuple[object, nn.Module]:
    config = load_config(config_path)
    model = build_model(config)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys for {checkpoint_path}: {unexpected[:5]}")
    if missing:
        print(f"Warning: missing {len(missing)} keys for {checkpoint_path}; unused new modules may be randomly initialized.")
    model.to(device)
    model.eval()
    return config, model


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_macs(model: nn.Module, sample: torch.Tensor) -> int:
    macs = 0
    hooks = []

    def conv_hook(module: nn.Conv2d, inputs, output):
        nonlocal macs
        out = output if isinstance(output, torch.Tensor) else output[0]
        batch, out_channels, out_h, out_w = out.shape
        kernel_h, kernel_w = module.kernel_size
        in_channels = module.in_channels
        macs_per_out = (in_channels // module.groups) * kernel_h * kernel_w
        macs += int(batch * out_channels * out_h * out_w * macs_per_out)

    def linear_hook(module: nn.Linear, inputs, output):
        nonlocal macs
        out = output if isinstance(output, torch.Tensor) else output[0]
        batch = out.shape[0] if out.ndim > 1 else 1
        macs += int(batch * module.in_features * module.out_features)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    with torch.no_grad():
        _ = normalize_output(model(sample))

    for hook in hooks:
        hook.remove()
    return macs


def benchmark_fps(model: nn.Module, sample: torch.Tensor, warmup: int = 20, iterations: int = 80) -> tuple[float, float]:
    with torch.no_grad():
        for _ in range(warmup):
            _ = normalize_output(model(sample))
        if sample.is_cuda:
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                _ = normalize_output(model(sample))
            end.record()
            torch.cuda.synchronize()
            elapsed_ms = start.elapsed_time(end)
            latency_ms = elapsed_ms / iterations
        else:
            start_time = time.perf_counter()
            for _ in range(iterations):
                _ = normalize_output(model(sample))
            elapsed = time.perf_counter() - start_time
            latency_ms = elapsed * 1000.0 / iterations
    fps = 1000.0 / latency_ms
    return latency_ms, fps


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers: list[str], rows: list[dict[str, object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def write_outputs(rows: list[dict[str, object]], device_name: str) -> None:
    headers = [
        "Model",
        "Params (M)",
        "MACs (G)",
        "FLOPs (G, 2xMACs)",
        "Latency (ms/img)",
        "FPS",
        "Input",
        "Device",
        "Setting",
    ]
    write_csv(TABLES / "flops_fps_summary.csv", headers, rows)
    (TABLES / "flops_fps_summary.md").write_text(
        "# FLOPs and FPS Summary\n\n"
        + markdown_table(headers, rows)
        + "\n\n"
        + "Notes:\n\n"
        + "- FLOPs are estimated as `2 x MACs` for Conv2d/Linear layers.\n"
        + "- FPS is measured with batch size 1, single-scale forward, no TTA, fp32.\n"
        + f"- Device: `{device_name}`.\n",
        encoding="utf-8",
    )
    (REPORTS / "efficiency_analysis.md").write_text(
        "# Efficiency Analysis\n\n"
        "FLOPs measure theoretical computation per forward pass. FPS measures actual inference throughput on the current GPU.\n\n"
        + markdown_table(headers, rows)
        + "\n\n"
        "Use this table to discuss the computational cost of the added C2/C3 detail branch and CBAM module. "
        "`Ours` has a small parameter increase over `Baseline`; the actual FPS difference should be reported together with the hardware and no-TTA setting above.\n",
        encoding="utf-8",
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    rows = []
    for spec in MODELS:
        config, model = load_model(spec["config"], spec["checkpoint"], device)
        input_shape = (1, int(config.band), int(config.patch_size), int(config.patch_size))
        sample = torch.randn(input_shape, device=device)
        total_params, _trainable_params = count_params(model)
        macs = count_macs(model, sample)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        latency_ms, fps = benchmark_fps(model, sample)
        rows.append(
            {
                "Model": spec["name"],
                "Params (M)": f"{total_params / 1e6:.3f}",
                "MACs (G)": f"{macs / 1e9:.3f}",
                "FLOPs (G, 2xMACs)": f"{2 * macs / 1e9:.3f}",
                "Latency (ms/img)": f"{latency_ms:.2f}",
                "FPS": f"{fps:.2f}",
                "Input": f"{input_shape}",
                "Device": device_name,
                "Setting": "batch=1, fp32, no TTA",
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_outputs(rows, device_name)
    print(markdown_table(list(rows[0].keys()), rows))


if __name__ == "__main__":
    main()
