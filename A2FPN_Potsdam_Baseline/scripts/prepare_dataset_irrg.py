import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import load_config, seed_everything, write_csv_rows
from prepare_dataset import COLOR_TO_LABEL, BOUNDARY_COLOR, pad_array, iter_tiles, save_patch, resolve_mask_path


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Potsdam IRRG patches for the A2FPN baseline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_irrg_40e.py",
        help="Path to the IRRG baseline config file.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing prepared patches.")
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
        raise ValueError(f"Found unmapped colors in mask: {unknown_colors.tolist()[:10]}")
    return label_mask


def resolve_irrg_image_path(raw_root, tile_id):
    filename = f"top_potsdam_{tile_id}_IRRG.tif"
    candidates = [
        raw_root / "4_Ortho_IRRG" / filename,
        raw_root / "3_Ortho_IRRG" / filename,
        raw_root / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Missing IRRG image for tile {}. Checked: {}".format(
            tile_id, [str(path) for path in candidates]
        )
    )


def prepare_split(split_name, tile_ids, config, force):
    images_dir = config.processed_data_root / split_name / "images_512"
    masks_dir = config.processed_data_root / split_name / "masks_512"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    if force:
        for path in images_dir.glob("*"):
            path.unlink()
        for path in masks_dir.glob("*"):
            path.unlink()

    manifest_rows = []
    for tile_id in tile_ids:
        image_path = resolve_irrg_image_path(config.raw_data_root, tile_id)
        mask_path = resolve_mask_path(config.raw_data_root, tile_id)

        image = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        mask_rgb = np.array(Image.open(mask_path).convert("RGB"), dtype=np.uint8)
        if image.shape[:2] != mask_rgb.shape[:2]:
            raise ValueError(
                f"Image/mask size mismatch for tile {tile_id}: {image.shape[:2]} vs {mask_rgb.shape[:2]}"
            )
        mask = rgb_mask_to_label(mask_rgb)

        height, width = image.shape[:2]
        padded_height = ((height + config.patch_size - 1) // config.patch_size) * config.patch_size
        padded_width = ((width + config.patch_size - 1) // config.patch_size) * config.patch_size

        image = pad_array(image, padded_height, padded_width, fill_value=0)
        mask = pad_array(mask, padded_height, padded_width, fill_value=config.ignore_index)

        for top, left in iter_tiles(config.patch_size, config.stride, padded_height, padded_width):
            image_patch = image[top : top + config.patch_size, left : left + config.patch_size]
            mask_patch = mask[top : top + config.patch_size, left : left + config.patch_size]
            patch_id = f"top_potsdam_{tile_id}_IRRG_{top}_{left}"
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
