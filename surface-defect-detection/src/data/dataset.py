"""
PyTorch Dataset classes for surface defect detection.
"""

import os
from typing import Optional, Callable, Tuple, List
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import numpy as np


class SurfaceDefectDataset(Dataset):
    """
    Dataset class for surface defect detection.
    
    Args:
        root_dir: Root directory containing images
        csv_file: Path to CSV file with annotations
        transform: Optional transform to be applied on images
        class_names: List of class names
    """
    
    def __init__(
        self,
        root_dir: str,
        csv_file: str,
        transform: Optional[Callable] = None,
        class_names: Optional[List[str]] = None
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.annotations = pd.read_csv(csv_file)
        
        # Set class names
        if class_names is None:
            self.class_names = sorted(self.annotations['defect_class'].unique())
        else:
            self.class_names = class_names
        
        # Create class to index mapping
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.class_names)}
        
    def __len__(self) -> int:
        return len(self.annotations)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # Get image path and load image
        img_name = self.annotations.iloc[idx]['image_id']
        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # Get label
        defect_class = self.annotations.iloc[idx]['defect_class']
        label = self.class_to_idx[defect_class]
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self) -> dict:
        """Get the distribution of classes in the dataset."""
        return self.annotations['defect_class'].value_counts().to_dict()
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Calculate class weights for handling imbalanced datasets.
        Uses inverse frequency weighting.
        """
        class_counts = self.annotations['defect_class'].value_counts()
        total_samples = len(self.annotations)
        
        weights = []
        for cls_name in self.class_names:
            count = class_counts.get(cls_name, 0)
            weight = total_samples / (len(self.class_names) * count) if count > 0 else 0
            weights.append(weight)
        
        return torch.FloatTensor(weights)


class InferenceDataset(Dataset):
    """
    Simple dataset for inference on images without labels.
    
    Args:
        image_paths: List of paths to images
        transform: Optional transform to be applied on images
    """
    
    def __init__(
        self,
        image_paths: List[str],
        transform: Optional[Callable] = None
    ):
        self.image_paths = image_paths
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, img_path


class AugmentedDataset(Dataset):
    """
    Wrapper dataset that applies multiple augmentation versions.
    Useful for test-time augmentation or training with multiple views.
    
    Args:
        base_dataset: Base dataset to wrap
        n_augmentations: Number of augmented versions per sample
    """
    
    def __init__(self, base_dataset: Dataset, n_augmentations: int = 1):
        self.base_dataset = base_dataset
        self.n_augmentations = n_augmentations
    
    def __len__(self) -> int:
        return len(self.base_dataset) * self.n_augmentations
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        base_idx = idx // self.n_augmentations
        return self.base_dataset[base_idx]
