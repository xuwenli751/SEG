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


experiment_name = "a2fpn_potsdam_irrg_40e"
epochs = 40
input_type = "IRRG"
processed_data_root = experiment_root / "data" / "potsdam_irrg"
train_image_dir = processed_data_root / "train" / "images_512"
train_mask_dir = processed_data_root / "train" / "masks_512"
val_image_dir = processed_data_root / "val" / "images_512"
val_mask_dir = processed_data_root / "val" / "masks_512"
test_image_dir = processed_data_root / "test" / "images_512"
test_mask_dir = processed_data_root / "test" / "masks_512"
