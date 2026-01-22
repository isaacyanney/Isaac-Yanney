"""
Training module for surface defect detection.
Consolidated structure with models, dataset, metrics, train/eval.
"""

from .models import SmallCNN
from .dataset import NEUSurfaceDefectDataset
from .metrics import MetricsCalculator
from .losses import get_loss_function, FocalLoss, LabelSmoothingCrossEntropy

__all__ = [
    # Models
    'SmallCNN',
    # Dataset
    'NEUSurfaceDefectDataset',
    # Metrics
    'MetricsCalculator',
    # Losses
    'get_loss_function',
    'FocalLoss',
    'LabelSmoothingCrossEntropy'
]
