import glob
import os
import numpy as np
import cv2
import multiprocessing.pool as mpp
import multiprocessing as mp
import time
import argparse
import random

SEED = 42

CLASSES = (
    'background',
    'ship',
    'store_tank',
    'baseball_diamond',
    'tennis_court',
    'basketball_court',
    'Ground_Track_Field',
    'Bridge',
    'Large_Vehicle',
    'Small_Vehicle',
    'Helicopter',
    'Swimming_pool',
    'Roundabout',
    'Soccer_ball_field',
    'plane',
    'Harbor',
)

PALETTE = [
    [0, 0, 0],
    [0, 0, 63],
    [0, 63, 63],
    [0, 63, 0],
    [0, 63, 127],
    [0, 63, 191],
    [0, 63, 255],
    [0, 127, 63],
    [0, 127, 127],
    [0, 0, 127],
    [0, 0, 191],
    [0, 0, 255],
    [0, 191, 127],
    [0, 127, 191],
    [0, 127, 255],
    [0, 100, 155],
]


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask-dir", default="data/isaid/train/semantic_masks")
    parser.add_argument("--output-mask-dir", default="data/isaid/train/masks_index")
    parser.add_argument("--output-mask-rgb-dir", default=None)
    return parser.parse_args()


def rgb2label(mask):
    mask = np.asarray(mask, dtype=np.uint8)
    label = np.zeros(mask.shape[:2], dtype=np.uint8)
    for class_id, color in enumerate(PALETTE):
        label[np.all(mask == color, axis=-1)] = class_id
    return label


def label2rgb(mask):
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]
    for class_id, color in enumerate(PALETTE):
        mask_rgb[np.all(mask_convert == class_id, axis=0)] = color
    return mask_rgb


def convert_one(inp):
    mask_path, output_mask_dir, output_mask_rgb_dir = inp
    mask_filename = os.path.splitext(os.path.basename(mask_path))[0]
    if mask_filename.endswith('_instance_color_RGB'):
        mask_filename = mask_filename[:-len('_instance_color_RGB')]
    mask = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    label = rgb2label(mask)
    out_mask_path = os.path.join(output_mask_dir, "{}.png".format(mask_filename))
    cv2.imwrite(out_mask_path, label)

    if output_mask_rgb_dir is not None:
        rgb_label = label2rgb(label)
        rgb_label = cv2.cvtColor(rgb_label, cv2.COLOR_RGB2BGR)
        out_mask_path_rgb = os.path.join(output_mask_rgb_dir, "{}.png".format(mask_filename))
        cv2.imwrite(out_mask_path_rgb, rgb_label)


if __name__ == "__main__":
    seed_everything(SEED)
    args = parse_args()
    masks_dir = args.mask_dir
    masks_output_dir = args.output_mask_dir
    masks_output_rgb_dir = args.output_mask_rgb_dir
    mask_paths = glob.glob(os.path.join(masks_dir, "*.png"))

    if not os.path.exists(masks_output_dir):
        os.makedirs(masks_output_dir)
    if masks_output_rgb_dir is not None and not os.path.exists(masks_output_rgb_dir):
        os.makedirs(masks_output_rgb_dir)

    inp = [(mask_path, masks_output_dir, masks_output_rgb_dir) for mask_path in mask_paths]

    t0 = time.time()
    mpp.Pool(processes=mp.cpu_count()).map(convert_one, inp)
    t1 = time.time()
    convert_time = t1 - t0
    print('mask converting spends: {} s'.format(convert_time))
