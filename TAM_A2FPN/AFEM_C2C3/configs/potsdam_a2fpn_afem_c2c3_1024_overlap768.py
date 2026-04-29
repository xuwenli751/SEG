from pathlib import Path
import importlib.util


_BASE_CONFIG = Path(__file__).resolve().with_name("potsdam_a2fpn_afem_c2c3.py")
_SPEC = importlib.util.spec_from_file_location(_BASE_CONFIG.stem, _BASE_CONFIG)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in _MODULE.__dict__.items():
    if _name.startswith("_"):
        continue
    globals()[_name] = _value

experiment_name = "a2fpn_potsdam_afem_c2c3_r34_tta_1024_overlap768"
report_title = "A2FPN Potsdam + AFEM@c2+c3 (ResNet-34 + TTA, 1024 overlap768) Report"
processed_data_root = baseline_root / "data" / "potsdam_1024_overlap768"
canonical_test_root = baseline_root / "data" / "potsdam_1024_overlap768_test"
patch_size = 1024
train_stride = 768
val_stride = 1024
test_stride = 1024
stride = train_stride

train_image_dir = processed_data_root / "train" / "images_1024"
train_mask_dir = processed_data_root / "train" / "masks_1024"
val_image_dir = processed_data_root / "val" / "images_1024"
val_mask_dir = processed_data_root / "val" / "masks_1024"
test_image_dir = canonical_test_root / "test" / "images_1024"
test_mask_dir = canonical_test_root / "test" / "masks_1024"

train_batch_size = 8
val_batch_size = 8
test_batch_size = 8
use_amp = True
