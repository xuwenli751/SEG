from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_bgadr_nobuild_noedge_full30_1024_overlap768.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_bgadr_c3c4_p3_nobuild_noedge_full30_r34_tta_1024_overlap768"
report_title = "A2FPN-BGADR C3C4-P3 NoBuildNoEdge Full30 (ResNet-34 + TTA, 1024 overlap768) Report"
experiment_root = Path("/root/autodl-tmp/SEG/A2FPN_BGADR/runs/C3C4_P3_NoBuildNoEdge_Full30")

checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

model_kwargs = dict(model_kwargs)
model_kwargs["detail_inputs"] = ("c3", "c4")
model_kwargs["detail_target"] = "c3"
model_kwargs["detail_injection_target"] = "p3"
