from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_r34_rgb_1024_overlap768.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_r34_buildaux_exp_a_baseline_1024_overlap768"
experiment_root = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34_BuildAux_ExpA_Baseline")
model_source = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/models/a2fpn_build_aux.py")
checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

use_build_aux = False
build_aux_weight = 0.0
model_kwargs = {
    "use_build_aux": use_build_aux,
    "build_aux_weight": build_aux_weight,
}
