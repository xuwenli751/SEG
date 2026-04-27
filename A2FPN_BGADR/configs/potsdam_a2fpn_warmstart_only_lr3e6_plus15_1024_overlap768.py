from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_warmstart_only_1024_overlap768.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_warmstart_only_lr3e6_plus15_r34_tta_1024_overlap768"
report_title = "A2FPN WarmStartOnly LR3e-6 Plus15 (ResNet-34 + TTA, 1024 overlap768) Report"
experiment_root = Path("/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly_LR3e6_Plus15")

checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

epochs = 45
baseline_lr = 3e-6
new_lr = 3e-6
resume_lr_override = True
