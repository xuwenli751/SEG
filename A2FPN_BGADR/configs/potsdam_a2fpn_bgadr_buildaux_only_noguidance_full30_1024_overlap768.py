from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_bgadr_1024_overlap768.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_bgadr_buildaux_only_noguidance_full30_r34_tta_1024_overlap768"
report_title = "A2FPN-BGADR BuildAuxOnly NoGuidance Full30 (ResNet-34 + TTA, 1024 overlap768) Report"
experiment_root = Path("/root/autodl-tmp/SEG/A2FPN_BGADR/runs/BuildAuxOnly_NoGuidance_Full30")

checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

use_build_aux = True
use_edge_aux = False
lambda_build = 0.2
lambda_edge = 0.0
building_tversky_alpha = 0.3
building_tversky_beta = 0.7

model_kwargs = dict(model_kwargs)
model_kwargs["use_building_logit_correction"] = False
model_kwargs["use_edge_detail_guidance"] = False
model_kwargs["use_building_detail_guidance"] = False
