from pathlib import Path
import importlib.util


_BASE_CONFIG = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/configs/potsdam_a2fpn_r34_rgb_1024_overlap768.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_warmstart_only_r34_tta_1024_overlap768"
report_title = "A2FPN WarmStartOnly (ResNet-34 + TTA, 1024 overlap768) Report"
experiment_root = Path("/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly")
model_source = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/models/A2FPN_R34.py")
model_class_name = "A2FPN"

checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

epochs = 30
monitor_metric = "buildmix_score"

use_build_aux = False
use_edge_aux = False

baseline_lr = 1e-5
new_lr = 1e-5
warm_start_checkpoint = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/checkpoints/best.ckpt")
warm_start_fallback_checkpoints = [
    Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/continuations/from_best_e075_lr3em05_plus30/checkpoints/best.ckpt"),
]

model_kwargs = {}
