"""
Data augmentation and preprocessing transforms.
"""

import torch
import torchvision.transforms as T
from torchvision.transforms import functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from typing import Tuple, Optional


def get_train_transforms(image_size: Tuple[int, int] = (224, 224)) -> A.Compose:
    """
    Get training data augmentation pipeline using Albumentations.
    
    Args:
        image_size: Target image size (height, width)
    
    Returns:
        Albumentations compose object with augmentation pipeline
    """
    return A.Compose([
        # Resize
        A.Resize(height=image_size[0], width=image_size[1]),
        
        # Geometric transforms
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=15,
            p=0.5
        ),
        
        # Color/intensity augmentations
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=20,
            sat_shift_limit=30,
            val_shift_limit=20,
            p=0.3
        ),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        
        # Normalize and convert to tensor
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


def get_val_transforms(image_size: Tuple[int, int] = (224, 224)) -> A.Compose:
    """
    Get validation/test data preprocessing pipeline.
    
    Args:
        image_size: Target image size (height, width)
    
    Returns:
        Albumentations compose object with preprocessing pipeline
    """
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


def get_tta_transforms(image_size: Tuple[int, int] = (224, 224)) -> list:
    """
    Get test-time augmentation transforms.
    Returns a list of different augmentation variations.
    
    Args:
        image_size: Target image size (height, width)
    
    Returns:
        List of Albumentations compose objects
    """
    base_transform = [
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ]
    
    transforms = [
        # Original
        A.Compose(base_transform),
        
        # Horizontal flip
        A.Compose([A.HorizontalFlip(p=1.0)] + base_transform),
        
        # Vertical flip
        A.Compose([A.VerticalFlip(p=1.0)] + base_transform),
        
        # Rotate 90
        A.Compose([A.Rotate(limit=(90, 90), p=1.0)] + base_transform),
        
        # Brightness adjustment
        A.Compose([A.RandomBrightnessContrast(
            brightness_limit=0.1, contrast_limit=0.1, p=1.0
        )] + base_transform),
    ]
    
    return transforms


class UnNormalize:
    """Reverse normalization for visualization."""
    
    def __init__(self, mean: Tuple[float, float, float], std: Tuple[float, float, float]):
        self.mean = mean
        self.std = std
    
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tensor: Normalized tensor image of size (C, H, W)
        
        Returns:
            Denormalized tensor
        """
        for t, m, s in zip(tensor, self.mean, self.std):
            t.mul_(s).add_(m)
        return tensor


# Standard ImageNet normalization values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Create unnormalize function for visualization
unnormalize = UnNormalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def get_torchvision_transforms(
    image_size: Tuple[int, int] = (224, 224),
    is_training: bool = True
) -> T.Compose:
    """
    Get transforms using torchvision (alternative to Albumentations).
    
    Args:
        image_size: Target image size (height, width)
        is_training: Whether to apply training augmentations
    
    Returns:
        Torchvision compose object with transforms
    """
    if is_training:
        return T.Compose([
            T.Resize(image_size),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(30),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        return T.Compose([
            T.Resize(image_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
