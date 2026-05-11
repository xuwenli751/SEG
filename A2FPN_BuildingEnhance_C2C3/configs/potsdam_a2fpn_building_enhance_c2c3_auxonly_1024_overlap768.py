from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_building_enhance_c2c3_1024_overlap768.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_building_enhance_c2c3_auxonly_r34_tta_1024_overlap768"
report_title = "A2FPN BuildingEnhance C2C3 AuxOnly (ResNet-34 + TTA, 1024 overlap768) Report"
experiment_root = Path("/root/autodl-tmp/SEG/A2FPN_BuildingEnhance_C2C3_AuxOnly")

model_source = Path("/root/autodl-tmp/SEG/A2FPN_BuildingEnhance_C2C3/models/a2fpn_building_enhance_c2c3.py")
checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

model_kwargs = {
    "building_class_index": building_class_index,
    "alpha_logit_init": -4.0,
    "beta_logit_init": -4.0,
    "building_dropout": 0.1,
    "use_building_logit_correction": False,
}
