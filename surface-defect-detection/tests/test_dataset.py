"""
Unit tests for dataset module.
"""

import pytest
import torch
from PIL import Image
import numpy as np
import pandas as pd
import tempfile
import os
from pathlib import Path


# Mock test - update with actual implementations
def test_dataset_loading():
    """Test dataset can be loaded."""
    # This is a placeholder test
    # In practice, you'd create mock data and test the SurfaceDefectDataset
    assert True


def test_transforms():
    """Test data transforms."""
    # Test that transforms work correctly
    from src.data.transforms import get_train_transforms, get_val_transforms
    
    train_transforms = get_train_transforms((224, 224))
    val_transforms = get_val_transforms((224, 224))
    
    # Create dummy image
    dummy_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    
    # Apply transforms
    transformed_train = train_transforms(image=dummy_image)
    transformed_val = val_transforms(image=dummy_image)
    
    # Check output shape
    assert transformed_train['image'].shape == (3, 224, 224)
    assert transformed_val['image'].shape == (3, 224, 224)


def test_unnormalize():
    """Test unnormalization."""
    from src.data.transforms import unnormalize, IMAGENET_MEAN, IMAGENET_STD
    
    # Create normalized tensor
    tensor = torch.randn(3, 224, 224)
    
    # Unnormalize
    unnormalized = unnormalize(tensor.clone())
    
    # Check shape is preserved
    assert unnormalized.shape == tensor.shape


if __name__ == '__main__':
    pytest.main([__file__])
