from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import torch
from torchvision import transforms


@dataclass(frozen=True)
class TransformConfig:
    """
    Defines preprocessing and augmentation.

    model_input:
      - "gray1": outputs tensor shape (1, H, W) for SmallCNN
      - "rgb3": outputs tensor shape (3, H, W) for pretrained ResNet/EfficientNet

    image_size: final square size (e.g., 224)
    """
    model_input: Literal["gray1", "rgb3"] = "rgb3"
    image_size: int = 224

    # Augmentation toggles
    use_augmentation: bool = True

    # Normalization (defaults are common ImageNet stats for rgb3)
    # For gray1, we'll use (0.5, 0.5) by default.
    mean: Tuple[float, ...] | None = None
    std: Tuple[float, ...] | None = None


class GrayscaleToRGB:
    """
    Convert a PIL grayscale image to 3-channel by duplication.
    Keeps underlying content but matches pretrained model expectations.
    """
    def __call__(self, img):
        # img is a PIL image in mode "L"
        return img.convert("RGB")


def _default_norm(cfg: TransformConfig) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if cfg.model_input == "rgb3":
        mean = cfg.mean if cfg.mean is not None else (0.485, 0.456, 0.406)
        std = cfg.std if cfg.std is not None else (0.229, 0.224, 0.225)
        return mean, std

    # gray1
    mean = cfg.mean if cfg.mean is not None else (0.5,)
    std = cfg.std if cfg.std is not None else (0.5,)
    return mean, std


def build_transforms(cfg: TransformConfig):
    """
    Returns (train_transform, val_transform) for PIL inputs.
    Dataset loader returns PIL grayscale ('L') images.
    """
    mean, std = _default_norm(cfg)

    # Shared base
    resize = transforms.Resize((cfg.image_size, cfg.image_size), antialias=True)

    # Channel handling:
    # - For gray1: keep grayscale and ToTensor() -> (1,H,W)
    # - For rgb3: convert grayscale->RGB then ToTensor() -> (3,H,W)
    if cfg.model_input == "rgb3":
        to_channels = GrayscaleToRGB()
    else:
        to_channels = transforms.Lambda(lambda x: x)  # identity

    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(mean=mean, std=std)

    if cfg.use_augmentation:
        # Augmentations that make sense for surface defects:
        # - mild geometric transforms
        # - mild brightness/contrast (simulate different illumination)
        # Avoid extreme rotations if domain doesn't support it.
        train_aug = transforms.Compose([
            resize,
            to_channels,
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=10),
            # ColorJitter expects RGB, but works fine on converted grayscale->RGB.
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            to_tensor,
            normalize,
        ])
    else:
        train_aug = transforms.Compose([
            resize,
            to_channels,
            to_tensor,
            normalize,
        ])

    val_tf = transforms.Compose([
        resize,
        to_channels,
        to_tensor,
        normalize,
    ])

    return train_aug, val_tf
