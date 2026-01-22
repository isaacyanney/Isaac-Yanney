"""
Unit tests for models.
"""

import pytest
import torch
from src.models import (
    get_baseline_model,
    get_resnet50,
    count_parameters,
    get_model_size_mb
)


def test_baseline_model():
    """Test baseline model creation."""
    model = get_baseline_model(num_classes=6)
    
    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    
    assert output.shape == (2, 6)
    assert count_parameters(model) > 0


def test_resnet50_model():
    """Test ResNet50 model creation."""
    model = get_resnet50(num_classes=6, pretrained=False)
    
    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    
    assert output.shape == (2, 6)


def test_model_size():
    """Test model size calculation."""
    model = get_baseline_model(num_classes=6)
    size_mb = get_model_size_mb(model)
    
    assert size_mb > 0
    assert isinstance(size_mb, float)


def test_feature_extraction():
    """Test feature extraction."""
    model = get_baseline_model(num_classes=6)
    
    x = torch.randn(2, 3, 224, 224)
    features = model.extract_features(x)
    
    assert features.shape[0] == 2
    assert features.ndim == 2


if __name__ == '__main__':
    pytest.main([__file__])
