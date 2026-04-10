import argparse
import glob
import multiprocessing as mp
import multiprocessing.pool as mpp
import os
import time

import albumentations as albu
import cv2
import numpy as np
import random


SEED = 42
IGNORE_INDEX = 16


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", default="data/isaid/train/images")
    parser.add_argument("--mask-dir", default="data/isaid/train/masks_index")
    parser.add_argument("--output-img-dir", default="data/isaid/train/images_1024")
    parser.add_argument("--output-mask-dir", default="data/isaid/train/masks_1024")
    parser.add_argument("--mode", type=str, default='train')
    parser.add_argument("--split-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    return parser.parse_args()


def get_img_mask_padded(image, mask, patch_size):
    oh, ow = image.shape[0], image.shape[1]
    rh, rw = oh % patch_size, ow % patch_size
    width_pad = 0 if rw == 0 else patch_size - rw
    height_pad = 0 if rh == 0 else patch_size - rh

    h, w = oh + height_pad, ow + width_pad
    pad_img = albu.PadIfNeeded(
        min_height=h, min_width=w, position='bottom_right',
        border_mode=cv2.BORDER_CONSTANT, value=0
    )(image=image)
    pad_mask = albu.PadIfNeeded(
        min_height=h, min_width=w, position='bottom_right',
        border_mode=cv2.BORDER_CONSTANT, value=IGNORE_INDEX
    )(image=mask)
    return pad_img['image'], pad_mask['image']


def split_one(inp):
    img_path, mask_path, imgs_output_dir, masks_output_dir, mode, split_size, stride = inp
    img_filename = os.path.splitext(os.path.basename(img_path))[0]
    mask_filename = os.path.splitext(os.path.basename(mask_path))[0]
    assert img_filename == mask_filename

    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask.ndim == 3:
        mask = mask[:, :, 0]

    img, mask = get_img_mask_padded(img, mask, split_size)
    assert img.shape[:2] == mask.shape[:2]

    k = 0
    for y in range(0, img.shape[0], stride):
        for x in range(0, img.shape[1], stride):
            img_tile = img[y:y + split_size, x:x + split_size]
            mask_tile = mask[y:y + split_size, x:x + split_size]

            if img_tile.shape[0] == split_size and img_tile.shape[1] == split_size \
                    and mask_tile.shape[0] == split_size and mask_tile.shape[1] == split_size:
                out_img_path = os.path.join(imgs_output_dir, "{}_{}.png".format(img_filename, k))
                out_mask_path = os.path.join(masks_output_dir, "{}_{}.png".format(mask_filename, k))
                cv2.imwrite(out_img_path, cv2.cvtColor(img_tile, cv2.COLOR_RGB2BGR))
                cv2.imwrite(out_mask_path, mask_tile)
            k += 1


if __name__ == "__main__":
    seed_everything(SEED)
    args = parse_args()
    imgs_dir = args.img_dir
    masks_dir = args.mask_dir
    imgs_output_dir = args.output_img_dir
    masks_output_dir = args.output_mask_dir
    mode = args.mode
    split_size = args.split_size
    stride = args.stride

    img_paths = []
    for ext in ("*.png", "*.jpg", "*.tif"):
        img_paths.extend(glob.glob(os.path.join(imgs_dir, ext)))
    mask_paths = glob.glob(os.path.join(masks_dir, "*.png"))

    img_paths.sort()
    mask_paths.sort()

    if not os.path.exists(imgs_output_dir):
        os.makedirs(imgs_output_dir)
    if not os.path.exists(masks_output_dir):
        os.makedirs(masks_output_dir)

    inp = [
        (img_path, mask_path, imgs_output_dir, masks_output_dir, mode, split_size, stride)
        for img_path, mask_path in zip(img_paths, mask_paths)
    ]

    t0 = time.time()
    mpp.Pool(processes=mp.cpu_count()).map(split_one, inp)
    t1 = time.time()
    split_time = t1 - t0
    print('images spliting spends: {} s'.format(split_time))
