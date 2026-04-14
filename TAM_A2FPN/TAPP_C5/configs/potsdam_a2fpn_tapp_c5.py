from pathlib import Path


experiment_name = "a2fpn_potsdam_tapp_c5_r34_tta"
report_title = "A2FPN Potsdam + TAPP@c5 (ResNet-34 + TTA) Report"
seed = 42
epochs = 100

experiment_root = Path(__file__).resolve().parents[1]
package_root = experiment_root.parent
seg_root = package_root.parent
baseline_root = seg_root / "A2FPN_Potsdam_Baseline"
model_source = experiment_root / "models" / "a2fpn_tapp_c5.py"
model_class_name = "A2FPN"
raw_data_root = Path("/root/autodl-tmp/Potsdam_data/01/Potsdam")

processed_data_root = baseline_root / "data" / "potsdam"
checkpoints_dir = experiment_root / "checkpoints"
logs_dir = experiment_root / "logs"
figures_dir = experiment_root / "figures"
tables_dir = experiment_root / "tables"
reports_dir = experiment_root / "reports"

train_image_dir = processed_data_root / "train" / "images_512"
train_mask_dir = processed_data_root / "train" / "masks_512"
val_image_dir = processed_data_root / "val" / "images_512"
val_mask_dir = processed_data_root / "val" / "masks_512"
test_image_dir = processed_data_root / "test" / "images_512"
test_mask_dir = processed_data_root / "test" / "masks_512"

num_classes = 6
class_names = ("ImSurf", "Building", "LowVeg", "Tree", "Car", "Clutter")
mean_metric_class_count = 5
ignore_index = 255

input_type = "RGB"
patch_size = 512
train_stride = 256
val_stride = 512
test_stride = 512
stride = train_stride
band = 3

train_batch_size = 16
val_batch_size = 16
test_batch_size = 16
num_workers = 4
pin_memory = True
use_amp = False
grad_clip_norm = 1.0

optimizer_name = "Adam"
lr = 1e-4
weight_decay = 0.0
scheduler_name = "Constant"
poly_power = 0.9

monitor_metric = "val_mean_f1_5cls"
monitor_mode = "max"
use_tta = True
tta_transforms = ("hflip", "vflip", "rot90")

normalize_mean = (0.485, 0.456, 0.406)
normalize_std = (0.229, 0.224, 0.225)
gaussian_noise_sigma = (5.0, 15.0)
scale_range = (0.5, 2.0)

tapp_num_levels = 200
tapp_dilations = (4, 6, 8)
model_kwargs = {
    "tapp_num_levels": tapp_num_levels,
    "tapp_dilations": tapp_dilations,
}

train_tiles = (
    "2_11", "2_12", "3_10", "3_11", "3_12", "4_10", "4_11", "4_12",
    "5_10", "5_11", "5_12", "6_7", "6_8", "6_9", "6_10", "6_11", "6_12",
    "7_7", "7_8", "7_9", "7_11", "7_12",
)
val_tiles = ("2_10",)
test_tiles = (
    "2_13", "2_14", "3_13", "3_14", "4_13", "4_14", "4_15",
    "5_13", "5_14", "5_15", "6_13", "6_14", "6_15", "7_13",
)

palette = (
    (255, 255, 255),
    (255, 0, 0),
    (255, 255, 0),
    (0, 255, 0),
    (0, 255, 255),
    (0, 0, 255),
)
