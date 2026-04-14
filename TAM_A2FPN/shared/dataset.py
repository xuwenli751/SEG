import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def _load_rgb_image(path):
    return Image.open(path).convert("RGB")


def _load_mask(path):
    return Image.open(path).convert("L")


def _random_rotate_90(image, mask):
    turns = random.randint(0, 3)
    if turns == 0:
        return image, mask
    angle = 90 * turns
    return image.rotate(angle, resample=Image.BICUBIC, expand=True), mask.rotate(
        angle, resample=Image.NEAREST, expand=True
    )


def _random_scale(image, mask, scale_range):
    scale = random.uniform(scale_range[0], scale_range[1])
    width, height = image.size
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return (
        image.resize((new_width, new_height), resample=Image.BICUBIC),
        mask.resize((new_width, new_height), resample=Image.NEAREST),
    )


def _pad_or_crop(image, mask, patch_size, ignore_index):
    width, height = image.size
    target_width = max(width, patch_size)
    target_height = max(height, patch_size)

    if width < patch_size or height < patch_size:
        paste_x = random.randint(0, target_width - width)
        paste_y = random.randint(0, target_height - height)
        image_canvas = Image.new("RGB", (target_width, target_height), color=(0, 0, 0))
        mask_canvas = Image.new("L", (target_width, target_height), color=ignore_index)
        image_canvas.paste(image, (paste_x, paste_y))
        mask_canvas.paste(mask, (paste_x, paste_y))
        image, mask = image_canvas, mask_canvas
        width, height = image.size

    crop_x = 0 if width == patch_size else random.randint(0, width - patch_size)
    crop_y = 0 if height == patch_size else random.randint(0, height - patch_size)
    crop_box = (crop_x, crop_y, crop_x + patch_size, crop_y + patch_size)
    return image.crop(crop_box), mask.crop(crop_box)


def _gaussian_noise(image, sigma_range):
    sigma = random.uniform(sigma_range[0], sigma_range[1])
    image_np = np.array(image, dtype=np.float32)
    noise = np.random.normal(0.0, sigma, size=image_np.shape).astype(np.float32)
    image_np = np.clip(image_np + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(image_np)


def _normalize(image_np, mean, std):
    image_np = image_np.astype(np.float32) / 255.0
    mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    return (image_np - mean) / std


class PotsdamPatchDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        class_names,
        patch_size,
        ignore_index,
        mean,
        std,
        is_train,
        scale_range,
        gaussian_noise_sigma,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.class_names = tuple(class_names)
        self.patch_size = patch_size
        self.ignore_index = ignore_index
        self.mean = mean
        self.std = std
        self.is_train = is_train
        self.scale_range = scale_range
        self.gaussian_noise_sigma = gaussian_noise_sigma
        self.sample_ids = self._discover_sample_ids()

    def _discover_sample_ids(self):
        image_ids = {path.stem for path in self.image_dir.glob("*")}
        mask_ids = {path.stem for path in self.mask_dir.glob("*")}
        sample_ids = sorted(image_ids & mask_ids)
        if not sample_ids:
            raise FileNotFoundError(f"No paired samples found in {self.image_dir} and {self.mask_dir}")
        return sample_ids

    def __len__(self):
        return len(self.sample_ids)

    def _locate_file(self, directory, stem):
        for path in directory.glob(f"{stem}.*"):
            return path
        raise FileNotFoundError(f"Unable to locate file for sample {stem} in {directory}")

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        image_path = self._locate_file(self.image_dir, sample_id)
        mask_path = self._locate_file(self.mask_dir, sample_id)

        image = _load_rgb_image(image_path)
        mask = _load_mask(mask_path)

        if self.is_train:
            image, mask = _random_rotate_90(image, mask)
            image, mask = _random_scale(image, mask, scale_range=self.scale_range)
            image, mask = _pad_or_crop(image, mask, self.patch_size, self.ignore_index)
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
                mask = ImageOps.mirror(mask)
            if random.random() < 0.5:
                image = ImageOps.flip(image)
                mask = ImageOps.flip(mask)
            image = _gaussian_noise(image, sigma_range=self.gaussian_noise_sigma)

        image_np = np.array(image, dtype=np.uint8)
        mask_np = np.array(mask, dtype=np.uint8)
        image_np = _normalize(image_np, self.mean, self.std)

        image_tensor = torch.from_numpy(np.ascontiguousarray(image_np)).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_np)).long()

        return {
            "id": sample_id,
            "image": image_tensor,
            "mask": mask_tensor,
        }


def build_datasets(config):
    train_dataset = PotsdamPatchDataset(
        image_dir=config.train_image_dir,
        mask_dir=config.train_mask_dir,
        class_names=config.class_names,
        patch_size=config.patch_size,
        ignore_index=config.ignore_index,
        mean=config.normalize_mean,
        std=config.normalize_std,
        is_train=True,
        scale_range=config.scale_range,
        gaussian_noise_sigma=config.gaussian_noise_sigma,
    )
    val_dataset = PotsdamPatchDataset(
        image_dir=config.val_image_dir,
        mask_dir=config.val_mask_dir,
        class_names=config.class_names,
        patch_size=config.patch_size,
        ignore_index=config.ignore_index,
        mean=config.normalize_mean,
        std=config.normalize_std,
        is_train=False,
        scale_range=config.scale_range,
        gaussian_noise_sigma=config.gaussian_noise_sigma,
    )
    test_dataset = PotsdamPatchDataset(
        image_dir=config.test_image_dir,
        mask_dir=config.test_mask_dir,
        class_names=config.class_names,
        patch_size=config.patch_size,
        ignore_index=config.ignore_index,
        mean=config.normalize_mean,
        std=config.normalize_std,
        is_train=False,
        scale_range=config.scale_range,
        gaussian_noise_sigma=config.gaussian_noise_sigma,
    )
    return train_dataset, val_dataset, test_dataset
