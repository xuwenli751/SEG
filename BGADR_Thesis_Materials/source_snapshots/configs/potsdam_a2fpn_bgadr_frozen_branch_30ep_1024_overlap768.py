from pathlib import Path
import importlib.util


_BASE_CONFIG = Path("/root/autodl-tmp/SEG/A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_1024_overlap768.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_bgadr_frozen_branch_30ep_r34_tta_1024_overlap768"
report_title = "A2FPN-BGADR Frozen-Branch Ablation (30ep, ResNet-34 + TTA, 1024 overlap768) Report"
experiment_root = Path("/root/autodl-tmp/SEG/A2FPN_BGADR/runs/FrozenBranch_30ep")

checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

# Freeze the warm-started A2FPN body and train only BGADR new parameters:
# bgadr_branch, alpha, gamma_att, gamma_edge, and build_beta if present.
freeze_baseline_params = True

epochs = 30
monitor_metric = "buildmix_score"

baseline_lr = 0.0
new_lr = 1e-4

use_build_aux = True
use_edge_aux = True
lambda_build = 0.2
lambda_edge = 0.05
