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

experiment_name = "a2fpn_bgadr_r34_tta_1024_overlap768"
report_title = "A2FPN-BGADR (ResNet-34 + TTA, 1024 overlap768) Report"
experiment_root = Path("/root/autodl-tmp/SEG/A2FPN_BGADR")
model_source = experiment_root / "models" / "a2fpn_bgadr.py"
model_class_name = "A2FPN"

checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

epochs = 30
monitor_metric = "buildmix_score"

use_build_aux = True
use_edge_aux = True
aux_loss_type = "tversky"
aux_weight = 1.0
lambda_build = 0.2
lambda_edge = 0.05
building_class_index = 1

baseline_lr = 1e-5
new_lr = 1e-4
warm_start_checkpoint = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/checkpoints/best.ckpt")
warm_start_fallback_checkpoints = [
    Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/continuations/from_best_e075_lr3em05_plus30/checkpoints/best.ckpt"),
]

model_kwargs = {
    "building_class_index": building_class_index,
    "building_dropout": 0.1,
    "use_building_logit_correction": False,
    "cbam_reduction": 16,
}
