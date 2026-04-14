from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_baseline.py")
_SPEC = importlib.util.spec_from_file_location("potsdam_a2fpn_baseline", _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if not _name.startswith("__"):
        globals()[_name] = _value


experiment_name = "a2fpn_potsdam_baseline_4090_aggressive"
train_batch_size = 24
val_batch_size = 24
test_batch_size = 24
lr = 1e-3
