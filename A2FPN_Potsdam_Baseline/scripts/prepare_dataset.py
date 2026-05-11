import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from common import load_config, seed_everything, write_csv_rows


COLOR_TO_LABEL = {
    (255, 255, 255): 0,
    (255, 0, 0): 1,
    (255, 255, 0): 2,
    (0, 255, 0): 3,
    (0, 255, 255): 4,
    (0, 0, 255): 5,
}
BOUNDARY_COLOR = (0, 0, 0)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Potsdam RGB patches for the A2FPN baseline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_baseline.py",
        help="Path to the baseline config file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing prepared patches.",
    )
    return parser.parse_args()


def rgb_mask_to_label(mask_rgb):
    label_mask = np.full(mask_rgb.shape[:2], fill_value=255, dtype=np.uint8)
    for color, label in COLOR_TO_LABEL.items():
        matches = np.all(mask_rgb == np.array(color, dtype=np.uint8), axis=-1)
        label_mask[matches] = label
    boundary_matches = np.all(mask_rgb == np.array(BOUNDARY_COLOR, dtype=np.uint8), axis=-1)
    label_mask[boundary_matches] = 255
    unknown_mask = label_mask == 255
    if np.any(unknown_mask):
        unknown_colors = np.unique(mask_rgb[unknown_mask], axis=0)
        if len(unknown_colors) == 1 and tuple(unknown_colors[0].tolist()) == BOUNDARY_COLOR:
            return label_mask
        raise ValueError(
            "Found unmapped colors in mask: {}".format(
                unknown_colors.tolist()[:10]
            )
        )
    return label_mask


def pad_array(array, target_height, target_width, fill_value):
    if array.ndim == 3:
        padded = np.full((target_height, target_width, array.shape[2]), fill_value=fill_value, dtype=array.dtype)
    else:
        padded = np.full((target_height, target_width), fill_value=fill_value, dtype=array.dtype)
    padded[: array.shape[0], : array.shape[1]] = array
    return padded


def _iter_positions(size, tile_size, stride):
    if stride <= 0:
        raise ValueError(f"Stride must be positive, got {stride}.")
    if tile_size > size:
        raise ValueError(f"Tile size {tile_size} exceeds padded size {size}.")

    max_start = size - tile_size
    positions = list(range(0, max_start + 1, stride))
    if positions[-1] != max_start:
        positions.append(max_start)
    return positions


def iter_tiles(tile_size, stride, height, width):
    top_positions = _iter_positions(height, tile_size, stride)
    left_positions = _iter_positions(width, tile_size, stride)
    for top in top_positions:
        for left in left_positions:
            yield top, left


def get_split_stride(config, split_name):
    return getattr(config, f"{split_name}_stride", getattr(config, "stride"))


def save_patch(image_patch, mask_patch, image_path, mask_path):
    Image.fromarray(image_patch).save(image_path)
    Image.fromarray(mask_patch).save(mask_path)


def resolve_image_path(raw_root, tile_id):
    image_path = raw_root / "2_Ortho_RGB" / f"top_potsdam_{tile_id}_RGB.tif"
    if not image_path.exists():
        raise FileNotFoundError(f"Missing RGB image for tile {tile_id}: {image_path}")
    return image_path


def resolve_mask_path(raw_root, tile_id):
    mask_name = f"top_potsdam_{tile_id}_label_noBoundary.tif"
    candidates = [
        raw_root / "5_Labels_for_participants_no_Boundary" / mask_name,
        raw_root / mask_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Missing no-boundary label for tile {}. Checked: {}".format(
            tile_id, [str(path) for path in candidates]
        )
    )


def prepare_split(split_name, tile_ids, config, force):
    images_dir = config.processed_data_root / split_name / f"images_{config.patch_size}"
    masks_dir = config.processed_data_root / split_name / f"masks_{config.patch_size}"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    if force:
        for path in images_dir.glob("*"):
            path.unlink()
        for path in masks_dir.glob("*"):
            path.unlink()

    manifest_rows = []
    for tile_id in tile_ids:
        image_path = resolve_image_path(config.raw_data_root, tile_id)
        mask_path = resolve_mask_path(config.raw_data_root, tile_id)

        image = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        mask_rgb = np.array(Image.open(mask_path).convert("RGB"), dtype=np.uint8)
        if image.shape[:2] != mask_rgb.shape[:2]:
            raise ValueError(
                f"Image/mask size mismatch for tile {tile_id}: "
                f"{image.shape[:2]} vs {mask_rgb.shape[:2]}"
            )
        mask = rgb_mask_to_label(mask_rgb)

        height, width = image.shape[:2]
        padded_height = ((height + config.patch_size - 1) // config.patch_size) * config.patch_size
        padded_width = ((width + config.patch_size - 1) // config.patch_size) * config.patch_size

        image = pad_array(image, padded_height, padded_width, fill_value=0)
        mask = pad_array(mask, padded_height, padded_width, fill_value=config.ignore_index)

        split_stride = get_split_stride(config, split_name)
        for top, left in iter_tiles(config.patch_size, split_stride, padded_height, padded_width):
            image_patch = image[top : top + config.patch_size, left : left + config.patch_size]
            mask_patch = mask[top : top + config.patch_size, left : left + config.patch_size]
            patch_id = f"top_potsdam_{tile_id}_RGB_{top}_{left}"
            image_patch_path = images_dir / f"{patch_id}.tif"
            mask_patch_path = masks_dir / f"{patch_id}.png"
            if force or (not image_patch_path.exists()) or (not mask_patch_path.exists()):
                save_patch(image_patch, mask_patch, image_patch_path, mask_patch_path)
            ignore_ratio = float(np.mean(mask_patch == config.ignore_index))
            manifest_rows.append(
                {
                    "split": split_name,
                    "tile_id": tile_id,
                    "patch_id": patch_id,
                    "top": top,
                    "left": left,
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                    "ignore_ratio": f"{ignore_ratio:.6f}",
                }
            )

    write_csv_rows(
        config.processed_data_root / f"{split_name}_manifest.csv",
        fieldnames=["split", "tile_id", "patch_id", "top", "left", "image_path", "mask_path", "ignore_ratio"],
        rows=manifest_rows,
    )


def prepare_all_splits(config, force=False):
    prepare_split("train", config.train_tiles, config, force=force)
    prepare_split("val", config.val_tiles, config, force=force)
    prepare_split("test", config.test_tiles, config, force=force)


def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config.seed)
    prepare_all_splits(config, force=args.force)


if __name__ == "__main__":
    main()
