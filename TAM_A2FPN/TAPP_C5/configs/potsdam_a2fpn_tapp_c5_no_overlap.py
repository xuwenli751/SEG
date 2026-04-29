from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_tapp_c5.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_potsdam_tapp_c5_r34_tta_no_overlap"
report_title = "A2FPN Potsdam + TAPP@c5 (ResNet-34 + TTA, No Overlap)"
processed_data_root = baseline_root / "data" / "potsdam_no_overlap"
train_image_dir = processed_data_root / "train" / "images_512"
train_mask_dir = processed_data_root / "train" / "masks_512"
val_image_dir = processed_data_root / "val" / "images_512"
val_mask_dir = processed_data_root / "val" / "masks_512"
test_image_dir = processed_data_root / "test" / "images_512"
test_mask_dir = processed_data_root / "test" / "masks_512"

train_stride = 512
val_stride = 512
test_stride = 512
stride = train_stride
