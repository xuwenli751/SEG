from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_r34_baseline_v2_buildmix_1024_overlap768.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_r34_buildaux_dual_v1_tversky_1024_overlap768"
experiment_root = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34_BuildAux_Dual_V1_Tversky")
model_source = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/models/a2fpn_build_aux_dual.py")
checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

use_build_aux = True
aux_weight = 0.3
build_aux_weight = aux_weight
aux_loss_type = "tversky"
monitor_metric = "buildmix_score"

model_kwargs = {
    "use_build_aux": use_build_aux,
    "aux_weight": aux_weight,
    "build_aux_weight": build_aux_weight,
    "shallow_fusion_weight": 0.5,
}
