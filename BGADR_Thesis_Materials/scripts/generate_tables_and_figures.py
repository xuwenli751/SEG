from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/root/autodl-tmp/SEG")
OUT = ROOT / "BGADR_Thesis_Materials"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
CURVES = OUT / "copied_curves"
REPORTS = OUT / "reports"


RUNS = {
    "Baseline": ROOT / "A2FPN_Potsdam_R34/eval_compare/test",
    "C2C3 full": ROOT / "A2FPN_BuildingEnhance_C2C3",
    "C2C3 AuxOnly": ROOT / "A2FPN_BuildingEnhance_C2C3_AuxOnly",
    "BGADR full": ROOT / "A2FPN_BGADR",
    "BGADR NoEdge": ROOT / "A2FPN_BGADR/runs/NoEdge",
    "BGADR Tversky08": ROOT / "A2FPN_BGADR/runs/Tversky08",
    "BGADR BuildEdge Full30": ROOT / "A2FPN_BGADR/runs/BuildEdge_Full30",
    "Ours": ROOT / "A2FPN_BGADR/runs/NoBuildNoEdge_Full30",
    "NoAttention": ROOT / "A2FPN_BGADR/runs/NoAttention_NoBuildNoEdge_Full30",
    "BuildAuxOnly": ROOT / "A2FPN_BGADR/runs/BuildAuxOnly_NoGuidance_Full30",
    "EdgeAuxOnly": ROOT / "A2FPN_BGADR/runs/EdgeAuxOnly_NoGuidance_Full30",
    "C2C3C4": ROOT / "A2FPN_BGADR/runs/C2C3C4_NoBuildNoEdge_Full30",
    "C3C4-P3": ROOT / "A2FPN_BGADR/runs/C3C4_P3_NoBuildNoEdge_Full30",
    "NoBuildNoEdge LR3e-6 Plus15": ROOT / "A2FPN_BGADR/runs/NoBuildNoEdge_LR3e6_Plus15",
    "BGADR FrozenBranch 30ep": ROOT / "A2FPN_BGADR/runs/FrozenBranch_30ep",
    "WarmStartOnly": ROOT / "A2FPN_BGADR/runs/WarmStartOnly",
}

SELECTED_TEST_ROWS = [
    ("Baseline", "clean_test_fixed_remap", "A2FPN-R34 baseline"),
    ("BGADR full", "best_buildmix", "early full design with build/edge auxiliary terms"),
    ("Ours", "best_buildmix", "final proposed structure"),
    ("NoAttention", "best_buildmix", "attention ablation"),
    ("BuildAuxOnly", "best_buildmix", "building auxiliary loss ablation"),
    ("EdgeAuxOnly", "best_buildmix", "edge auxiliary loss ablation"),
    ("C2C3C4", "best_buildmix", "feature-level selection ablation"),
    ("C3C4-P3", "best_buildmix", "injection-position ablation"),
    ("NoBuildNoEdge LR3e-6 Plus15", "last", "optimization continuation, supplementary"),
    ("WarmStartOnly", "last", "training-strategy control"),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def markdown_table(headers: list[str], rows: list[dict[str, object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def write_md(path: Path, title: str, headers: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}\n\n{markdown_table(headers, rows)}\n", encoding="utf-8")


def f(value: object, digits: int = 6) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def best_numeric_row(rows: list[dict[str, str]], metric: str = "mean_iou_6cls") -> dict[str, str] | None:
    candidates = [row for row in rows if row.get(metric) not in (None, "")]
    if not candidates:
        return rows[0] if rows else None
    return max(candidates, key=lambda row: float(row[metric]))


def collect_main_results() -> list[dict[str, object]]:
    rows = []
    for name, checkpoint_tag, role in SELECTED_TEST_ROWS:
        run_dir = RUNS[name]
        metrics_rows = read_csv(run_dir / "logs/test_metrics.csv")
        if not metrics_rows:
            continue
        selected = next((row for row in metrics_rows if row.get("checkpoint_tag") == checkpoint_tag), None)
        if selected is None:
            continue
        rows.append(
            {
                "Model": name,
                "Checkpoint": selected.get("checkpoint_tag", ""),
                "OA": f(selected.get("oa", "")),
                "mIoU 5cls": f(selected.get("mean_iou_5cls", "")),
                "mIoU 6cls": f(selected.get("mean_iou_6cls", "")),
                "F1 5cls": f(selected.get("mean_f1_5cls", "")),
                "F1 6cls": f(selected.get("mean_f1_6cls", "")),
                "Role": role,
            }
        )
    return rows


def selected_test_path_index() -> set[tuple[Path, str]]:
    selected = set()
    for name, checkpoint_tag, _role in SELECTED_TEST_ROWS:
        run_dir = RUNS.get(name)
        if run_dir is not None:
            selected.add((run_dir / "logs/test_metrics.csv", checkpoint_tag))
    return selected


def best_test_row(rows: list[dict[str, str]]) -> dict[str, str] | None:
    return best_numeric_row(rows, "mean_iou_6cls")


def inventory_note(rel_path: str, included: bool) -> str:
    if included:
        return "included in main thesis table"
    if rel_path.startswith("BGADR_Thesis_Archive/"):
        return "archive copy or historical duplicate"
    if rel_path.startswith("archive_legacy_test_results/"):
        return "legacy archived evaluation"
    if rel_path.startswith("eval_from_backup/"):
        return "backup evaluation copy"
    if rel_path.startswith("A2FPN_BuildAux/"):
        return "auxiliary-head pre-experiment"
    if rel_path.startswith("A2FPN_BGF/"):
        return "BGF pre-experiment"
    if rel_path.startswith("TAM_A2FPN/") or rel_path.startswith("results/TAM_A2FPN/"):
        return "TAM/AFEM comparison or prior experiment"
    if rel_path.startswith("results/A2FPN/") or rel_path.startswith("A2FPN_Potsdam"):
        return "baseline or baseline continuation"
    return "not selected for main table"


def collect_all_test_inventory() -> list[dict[str, object]]:
    selected = selected_test_path_index()
    rows = []
    for path in sorted(ROOT.glob("**/logs/test_metrics.csv")):
        rel_path = str(path.relative_to(ROOT))
        metrics_rows = read_csv(path)
        if not metrics_rows:
            continue
        best = best_test_row(metrics_rows)
        if best is None:
            continue
        included = (path, best.get("checkpoint_tag", "")) in selected
        rows.append(
            {
                "Path": rel_path,
                "Rows": len(metrics_rows),
                "Best checkpoint by mIoU6": best.get("checkpoint_tag", ""),
                "OA": f(best.get("oa", "")),
                "mIoU 5cls": f(best.get("mean_iou_5cls", "")),
                "mIoU 6cls": f(best.get("mean_iou_6cls", "")),
                "F1 5cls": f(best.get("mean_f1_5cls", "")),
                "In main table": "yes" if included else "no",
                "Note": inventory_note(rel_path, included),
            }
        )
    return rows


def parse_model_summary(path: Path) -> dict[str, str]:
    payload = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("- "):
            continue
        key, _, value = line[2:].partition(":")
        payload[key.strip()] = value.strip().strip("`")
    return payload


def collect_model_parameter_inventory() -> list[dict[str, object]]:
    rows = []
    for path in sorted(ROOT.glob("**/checkpoints/model_summary.md")):
        rel_path = str(path.relative_to(ROOT))
        if rel_path.startswith("BGADR_Thesis_Archive/"):
            continue
        summary = parse_model_summary(path)
        rows.append(
            {
                "Experiment path": str(path.parent.parent.relative_to(ROOT)),
                "Model source": summary.get("Model source", ""),
                "Model class": summary.get("Model class", ""),
                "Input shape": summary.get("Input shape", ""),
                "Output shape": summary.get("Output shape", ""),
                "Total parameters": summary.get("Total parameters", ""),
                "Trainable parameters": summary.get("Trainable parameters", ""),
            }
        )
    return rows


def compact_path(value: object) -> str:
    text = str(value)
    root_text = str(ROOT)
    if text.startswith(root_text):
        return "SEG" + text[len(root_text) :]
    return text


def collect_training_config_inventory() -> list[dict[str, object]]:
    rows = []
    for path in sorted(ROOT.glob("**/checkpoints/train_config.json")):
        rel_path = str(path.relative_to(ROOT))
        if rel_path.startswith("BGADR_Thesis_Archive/"):
            continue
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.append(
            {
                "Experiment path": str(path.parent.parent.relative_to(ROOT)),
                "Experiment name": config.get("experiment_name", ""),
                "Model source": compact_path(config.get("model_source", "")),
                "Epochs": config.get("epochs", ""),
                "Baseline LR": config.get("baseline_lr", config.get("learning_rate", "")),
                "New LR": config.get("new_lr", ""),
                "Monitor": config.get("monitor_metric", ""),
                "Warm start": compact_path(config.get("warm_start_checkpoint", "")),
                "Resume": compact_path(config.get("resume_checkpoint", "")),
                "Build aux": config.get("use_build_aux", ""),
                "Edge aux": config.get("use_edge_aux", ""),
                "Lambda build": config.get("lambda_build", ""),
                "Lambda edge": config.get("lambda_edge", ""),
                "Freeze baseline": config.get("freeze_baseline_params", ""),
                "Model kwargs": re.sub(r"\s+", " ", str(config.get("model_kwargs", ""))),
            }
        )
    return rows


def role_for(name: str) -> str:
    if name == "Baseline":
        return "strong baseline"
    if name.startswith("C2C3"):
        return "early structure attempt"
    if name == "Ours":
        return "final proposed structure"
    if name == "BGADR full":
        return "early full design"
    if name == "BGADR NoEdge":
        return "edge auxiliary ablation"
    if name == "BGADR Tversky08":
        return "recall-oriented building-loss ablation"
    if name == "NoBuildNoEdge LR3e-6 Plus15":
        return "structure continuation"
    if name == "BGADR FrozenBranch 30ep":
        return "frozen-backbone branch-only ablation"
    if name.startswith("WarmStartOnly"):
        return "training-strategy control"
    return ""


def per_class_rows_for(label: str, run_dir: Path, tag: str) -> list[dict[str, object]]:
    path = run_dir / f"logs/per_class_metrics_{tag}.csv"
    rows = []
    for row in read_csv(path):
        rows.append(
            {
                "Model": label,
                "Class": row["Class"],
                "Precision": f(row["Precision"]),
                "Recall": f(row["Recall"]),
                "F1": f(row["F1"]),
                "IoU": f(row["IoU"]),
            }
        )
    return rows


def collect_per_class_results() -> list[dict[str, object]]:
    rows = []
    rows.extend(per_class_rows_for("Baseline", RUNS["Baseline"], "clean_test_fixed_remap"))
    rows.extend(per_class_rows_for("BGADR full", RUNS["BGADR full"], "best_buildmix"))
    rows.extend(per_class_rows_for("Ours", RUNS["Ours"], "best_buildmix"))
    rows.extend(per_class_rows_for("NoAttention", RUNS["NoAttention"], "best_buildmix"))
    rows.extend(per_class_rows_for("BuildAuxOnly", RUNS["BuildAuxOnly"], "best_buildmix"))
    rows.extend(per_class_rows_for("EdgeAuxOnly", RUNS["EdgeAuxOnly"], "best_buildmix"))
    rows.extend(per_class_rows_for("C2C3C4", RUNS["C2C3C4"], "best_buildmix"))
    rows.extend(per_class_rows_for("C3C4-P3", RUNS["C3C4-P3"], "best_buildmix"))
    rows.extend(per_class_rows_for("WarmStartOnly", RUNS["WarmStartOnly"], "last"))
    return rows


def building_summary(per_class_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [row for row in per_class_rows if row["Class"] == "Building"]


def collect_ablation_results() -> list[dict[str, object]]:
    rows = []
    ablations = {
        "BGADR full": ROOT / "A2FPN_BGADR/checkpoints/checkpoint_summary.json",
        "Ours": ROOT / "A2FPN_BGADR/runs/NoBuildNoEdge_Full30/checkpoints/checkpoint_summary.json",
        "NoAttention": ROOT / "A2FPN_BGADR/runs/NoAttention_NoBuildNoEdge_Full30/checkpoints/checkpoint_summary.json",
        "BuildAuxOnly": ROOT / "A2FPN_BGADR/runs/BuildAuxOnly_NoGuidance_Full30/checkpoints/checkpoint_summary.json",
        "EdgeAuxOnly": ROOT / "A2FPN_BGADR/runs/EdgeAuxOnly_NoGuidance_Full30/checkpoints/checkpoint_summary.json",
        "C2C3C4": ROOT / "A2FPN_BGADR/runs/C2C3C4_NoBuildNoEdge_Full30/checkpoints/checkpoint_summary.json",
        "C3C4-P3": ROOT / "A2FPN_BGADR/runs/C3C4_P3_NoBuildNoEdge_Full30/checkpoints/checkpoint_summary.json",
        "BGADR FrozenBranch 30ep": ROOT / "A2FPN_BGADR/runs/FrozenBranch_30ep/checkpoints/checkpoint_summary.json",
    }
    for name, path in ablations.items():
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "Experiment": name,
                "Best global epoch": payload.get("best_global", {}).get("epoch", ""),
                "Best global score": f(payload.get("best_global", {}).get("score", "")),
                "Best buildmix epoch": payload.get("best_buildmix", {}).get("epoch", ""),
                "Best buildmix score": f(payload.get("best_buildmix", {}).get("score", "")),
                "Note": ablation_note(name),
            }
        )
    return rows


def ablation_note(name: str) -> str:
    return {
        "BGADR full": "C2/C3 + CBAM + building aux + edge aux + probability guidance",
        "Ours": "C2/C3 + CBAM + gated residual P2 injection; no build/edge aux or guidance",
        "NoAttention": "removes CBAM from Ours",
        "BuildAuxOnly": "adds building auxiliary loss only",
        "EdgeAuxOnly": "adds edge auxiliary loss only",
        "C2C3C4": "adds C4 to the P2 detail branch",
        "C3C4-P3": "moves detail fusion and residual injection to P3",
        "BGADR FrozenBranch 30ep": "baseline backbone/FPN frozen; only BGADR branch and gates train",
    }.get(name, "")


def copy_curves() -> None:
    mapping = {
        "baseline": ROOT / "results/A2FPN/Potsdam_R34/figures",
        "bgadr_full": ROOT / "A2FPN_BGADR/figures",
        "bgadr_noedge": ROOT / "A2FPN_BGADR/runs/NoEdge/figures",
        "bgadr_tversky08": ROOT / "A2FPN_BGADR/runs/Tversky08/figures",
        "bgadr_nobuild_noedge_full30": ROOT / "A2FPN_BGADR/runs/NoBuildNoEdge_Full30/figures",
        "noattention": ROOT / "A2FPN_BGADR/runs/NoAttention_NoBuildNoEdge_Full30/figures",
        "buildaux_only": ROOT / "A2FPN_BGADR/runs/BuildAuxOnly_NoGuidance_Full30/figures",
        "edgeaux_only": ROOT / "A2FPN_BGADR/runs/EdgeAuxOnly_NoGuidance_Full30/figures",
        "c2c3c4": ROOT / "A2FPN_BGADR/runs/C2C3C4_NoBuildNoEdge_Full30/figures",
        "c3c4_p3": ROOT / "A2FPN_BGADR/runs/C3C4_P3_NoBuildNoEdge_Full30/figures",
        "nobuild_noedge_lr3e6_plus15": ROOT / "A2FPN_BGADR/runs/NoBuildNoEdge_LR3e6_Plus15/figures",
        "bgadr_frozen_branch_30ep": ROOT / "A2FPN_BGADR/runs/FrozenBranch_30ep/figures",
        "warmstart_only": ROOT / "A2FPN_BGADR/runs/WarmStartOnly/figures",
    }
    CURVES.mkdir(parents=True, exist_ok=True)
    for prefix, fig_dir in mapping.items():
        if not fig_dir.exists():
            continue
        for src in fig_dir.glob("*.png"):
            dst = CURVES / f"{prefix}_{src.name}"
            shutil.copy2(src, dst)


def read_metrics(run_dir: Path) -> list[dict[str, float]]:
    rows = []
    for row in read_csv(run_dir / "logs/metrics.csv"):
        parsed = {}
        try:
            parsed["epoch"] = float(row["epoch"])
        except Exception:
            continue
        for key, value in row.items():
            if key == "epoch" or value == "":
                continue
            try:
                parsed[key] = float(value)
            except Exception:
                pass
        rows.append(parsed)
    return rows


def plot_metric_comparison() -> None:
    series = {
        "Baseline": ROOT / "results/A2FPN/Potsdam_R34",
        "BGADR full": RUNS["BGADR full"],
        "Ours": RUNS["Ours"],
        "NoAttention": RUNS["NoAttention"],
    }
    metrics = [
        ("val_mean_iou_6cls", "Validation mIoU 6cls"),
        ("val_mean_f1_5cls", "Validation F1 5cls"),
        ("val_buildmix_score", "BuildMix score"),
        ("val_loss", "Validation loss"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=160)
    fig.suptitle("Baseline vs Ours Convergence and Ablation Comparison", fontweight="bold")
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        for label, run_dir in series.items():
            rows = read_metrics(run_dir)
            if not rows or metric not in rows[0]:
                continue
            ax.plot([r["epoch"] for r in rows], [r[metric] for r in rows], linewidth=1.8, label=label)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "baseline_ours_convergence_comparison.png", bbox_inches="tight")


def plot_test_bar_chart(rows: list[dict[str, object]]) -> None:
    labels = [row["Model"] for row in rows]
    miou6 = [float(row["mIoU 6cls"]) for row in rows]
    oa = [float(row["OA"]) for row in rows]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(12, 5), dpi=160)
    ax.bar([i - 0.18 for i in x], miou6, width=0.36, label="mIoU 6cls")
    ax.bar([i + 0.18 for i in x], oa, width=0.36, label="OA")
    ax.set_ylim(0.74, 0.93)
    ax.set_ylabel("Score")
    ax.set_title("Test Performance Summary")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "test_performance_bar_chart.png", bbox_inches="tight")


def draw_bgadr_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13, 7), dpi=160)
    ax.axis("off")
    ax.set_title("Ours: C2/C3 Detail-Enhanced A2FPN", fontsize=15, fontweight="bold")

    boxes = {
        "Input RGB": (0.05, 0.72, 0.12, 0.08),
        "ResNet-34\\nEncoder": (0.22, 0.72, 0.14, 0.08),
        "C2": (0.22, 0.50, 0.08, 0.06),
        "C3": (0.22, 0.38, 0.08, 0.06),
        "C4/C5": (0.22, 0.24, 0.10, 0.06),
        "A2FPN\\nP5->P2": (0.42, 0.62, 0.14, 0.10),
        "C2/C3 Detail\\nFusion": (0.42, 0.40, 0.16, 0.10),
        "CBAM\\nAttention": (0.64, 0.42, 0.12, 0.08),
        "Gated P2\\nResidual": (0.78, 0.56, 0.13, 0.08),
        "Segmentation\\nLogits": (0.82, 0.72, 0.13, 0.08),
    }
    for label, (x, y, w, h) in boxes.items():
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, linewidth=1.8))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=1.5))

    arrow((0.17, 0.76), (0.22, 0.76))
    arrow((0.36, 0.76), (0.42, 0.67))
    arrow((0.30, 0.53), (0.42, 0.46))
    arrow((0.30, 0.41), (0.42, 0.44))
    arrow((0.32, 0.27), (0.42, 0.64))
    arrow((0.58, 0.45), (0.64, 0.46))
    arrow((0.76, 0.46), (0.78, 0.60))
    arrow((0.56, 0.67), (0.78, 0.60))
    arrow((0.91, 0.60), (0.88, 0.72))
    ax.text(0.42, 0.33, "No building/edge auxiliary loss; no probability guidance; no logit correction", fontsize=9, color="dimgray")
    fig.savefig(FIGURES / "ours_architecture_schematic.png", bbox_inches="tight")


def write_report(main_rows, building_rows, ablation_rows) -> None:
    content = [
        "# BGADR Thesis Materials Index",
        "",
        "This folder collects thesis-ready result tables, copied training curves, generated comparison figures, and qualitative visualization assets for the current experiment design. In thesis figures and tables, the final method is named `Ours`.",
        "",
        "## Start Here",
        "",
        "- `reports/project_overview.md`: standalone project summary, method name, folder map, and main conclusion.",
        "- `reports/model_architecture_catalog.md`: network structures for Baseline, Ours, controls, ablations, and exploratory models.",
        "- `reports/training_configuration_catalog.md`: training settings, losses, warm-start/resume logic, and ablation configs.",
        "- `reports/results_interpretation.md`: what can and cannot be claimed from the results.",
        "- `reports/experiment_lineage.md`: experiment history from baseline to final structural method.",
        "- `reports/thesis_writing_checklist.md`: where to place each table/figure in the thesis.",
        "- `source_snapshots/`: copied model and config files for architecture/config review.",
        "",
        "## Recommended Thesis Usage",
        "",
        "- Use `Ours` as the final proposed method: C2/C3 detail fusion, CBAM attention, and gated residual injection into P2.",
        "- Use `BGADR full` only as an early full design with building/edge auxiliary losses and probability guidance.",
        "- Use `NoAttention`, `BuildAuxOnly`, `EdgeAuxOnly`, `C2C3C4`, and `C3C4-P3` as the main ablations.",
        "- Use `WarmStartOnly` as a training-strategy control, not as the proposed structure.",
        "- Avoid claiming that the method specifically improves Building IoU over the original baseline; the strongest claim is overall segmentation improvement.",
        "",
        "## Main Test Results",
        "",
        markdown_table(list(main_rows[0].keys()), main_rows) if main_rows else "",
        "",
        "## Building Class Summary",
        "",
        markdown_table(list(building_rows[0].keys()), building_rows) if building_rows else "",
        "",
        "## Validation Ablation Summary",
        "",
        markdown_table(list(ablation_rows[0].keys()), ablation_rows) if ablation_rows else "",
        "",
        "## Generated Assets",
        "",
        "- `tables/main_test_results.csv` and `.md`",
        "- `tables/per_class_key_models.csv` and `.md`",
        "- `tables/building_class_summary.csv` and `.md`",
        "- `tables/validation_ablation_summary.csv` and `.md`",
        "- `tables/model_parameter_inventory.csv` and `.md`",
        "- `tables/training_config_inventory.csv` and `.md`",
        "- `tables/all_test_results_inventory.csv` and `.md`",
        "- `figures/test_performance_bar_chart.png`",
        "- `figures/baseline_ours_convergence_comparison.png`",
        "- `figures/ours_architecture_schematic.png`",
        "- `copied_curves/` for original run curves",
        "- `visualizations/` and `visualizations_best_improvement/` for qualitative Baseline-vs-Ours comparisons",
        "- `source_snapshots/` for copied model/config source files",
        "",
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "materials_index.md").write_text("\n".join(content), encoding="utf-8")


def main() -> None:
    for path in (TABLES, FIGURES, CURVES, REPORTS):
        path.mkdir(parents=True, exist_ok=True)

    main_rows = collect_main_results()
    main_headers = ["Model", "Checkpoint", "OA", "mIoU 5cls", "mIoU 6cls", "F1 5cls", "F1 6cls", "Role"]
    write_csv(TABLES / "main_test_results.csv", main_headers, main_rows)
    write_md(TABLES / "main_test_results.md", "Main Test Results", main_headers, main_rows)

    per_class = collect_per_class_results()
    per_class_headers = ["Model", "Class", "Precision", "Recall", "F1", "IoU"]
    write_csv(TABLES / "per_class_key_models.csv", per_class_headers, per_class)
    write_md(TABLES / "per_class_key_models.md", "Per-Class Metrics for Key Models", per_class_headers, per_class)

    building_rows = building_summary(per_class)
    building_headers = per_class_headers
    write_csv(TABLES / "building_class_summary.csv", building_headers, building_rows)
    write_md(TABLES / "building_class_summary.md", "Building Class Summary", building_headers, building_rows)

    ablation_rows = collect_ablation_results()
    ablation_headers = [
        "Experiment",
        "Best global epoch",
        "Best global score",
        "Best buildmix epoch",
        "Best buildmix score",
        "Note",
    ]
    write_csv(TABLES / "validation_ablation_summary.csv", ablation_headers, ablation_rows)
    write_md(TABLES / "validation_ablation_summary.md", "Validation Ablation Summary", ablation_headers, ablation_rows)

    model_rows = collect_model_parameter_inventory()
    model_headers = [
        "Experiment path",
        "Model source",
        "Model class",
        "Input shape",
        "Output shape",
        "Total parameters",
        "Trainable parameters",
    ]
    write_csv(TABLES / "model_parameter_inventory.csv", model_headers, model_rows)
    write_md(TABLES / "model_parameter_inventory.md", "Model Parameter Inventory", model_headers, model_rows)

    config_rows = collect_training_config_inventory()
    config_headers = [
        "Experiment path",
        "Experiment name",
        "Model source",
        "Epochs",
        "Baseline LR",
        "New LR",
        "Monitor",
        "Warm start",
        "Resume",
        "Build aux",
        "Edge aux",
        "Lambda build",
        "Lambda edge",
        "Freeze baseline",
        "Model kwargs",
    ]
    write_csv(TABLES / "training_config_inventory.csv", config_headers, config_rows)
    write_md(TABLES / "training_config_inventory.md", "Training Configuration Inventory", config_headers, config_rows)

    inventory_rows = collect_all_test_inventory()
    inventory_headers = [
        "Path",
        "Rows",
        "Best checkpoint by mIoU6",
        "OA",
        "mIoU 5cls",
        "mIoU 6cls",
        "F1 5cls",
        "In main table",
        "Note",
    ]
    write_csv(TABLES / "all_test_results_inventory.csv", inventory_headers, inventory_rows)
    write_md(TABLES / "all_test_results_inventory.md", "All Discovered Test Results Inventory", inventory_headers, inventory_rows)

    copy_curves()
    plot_metric_comparison()
    plot_test_bar_chart(main_rows)
    draw_bgadr_architecture()
    write_report(main_rows, building_rows, ablation_rows)


if __name__ == "__main__":
    main()
