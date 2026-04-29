from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_afem_c2c3_1024_overlap768.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_potsdam_afem_c2c3_r34_tta_1024_overlap768_resume_smoke_e28"
run_root = experiment_root / "resume_smoke_e28"
checkpoints_dir = run_root / "checkpoints"
logs_dir = run_root / "logs"
figures_dir = run_root / "figures"
tables_dir = run_root / "tables"
reports_dir = run_root / "reports"
