"""
Custom loss functions for surface defect detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Focal Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Weighting factor for class imbalance
        gamma: Focusing parameter for hard examples
        reduction: Reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Predictions (logits) of shape (batch_size, num_classes)
            targets: Ground truth labels of shape (batch_size,)
        
        Returns:
            Focal loss
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label smoothing cross entropy loss.
    Helps prevent overconfident predictions.
    
    Args:
        smoothing: Label smoothing factor (0.0 to 1.0)
        reduction: Reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(self, smoothing: float = 0.1, reduction: str = 'mean'):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Predictions (logits) of shape (batch_size, num_classes)
            targets: Ground truth labels of shape (batch_size,)
        
        Returns:
            Label smoothing cross entropy loss
        """
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # Create smoothed labels
        num_classes = inputs.size(-1)
        targets_one_hot = F.one_hot(targets, num_classes).float()
        targets_smooth = (1 - self.smoothing) * targets_one_hot + \
                        self.smoothing / num_classes
        
        # Compute loss
        loss = -(targets_smooth * log_probs).sum(dim=-1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinedLoss(nn.Module):
    """
    Combination of multiple losses.
    Useful for multi-task learning or combining different loss objectives.
    
    Args:
        losses: List of loss functions
        weights: Weights for each loss
    """
    
    def __init__(self, losses: list, weights: Optional[list] = None):
        super(CombinedLoss, self).__init__()
        self.losses = losses
        self.weights = weights if weights is not None else [1.0] * len(losses)
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Model predictions
            targets: Ground truth labels
        
        Returns:
            Combined weighted loss
        """
        total_loss = 0
        for loss_fn, weight in zip(self.losses, self.weights):
            total_loss += weight * loss_fn(inputs, targets)
        return total_loss


def get_loss_function(
    loss_name: str = 'cross_entropy',
    class_weights: Optional[torch.Tensor] = None,
    **kwargs
) -> nn.Module:
    """
    Get loss function by name.
    
    Args:
        loss_name: Name of loss function
        class_weights: Optional class weights for imbalanced data
        **kwargs: Additional arguments for the loss function
    
    Returns:
        Loss function
    """
    if loss_name == 'cross_entropy':
        return nn.CrossEntropyLoss(weight=class_weights)
    
    elif loss_name == 'focal':
        gamma = kwargs.get('gamma', 2.0)
        return FocalLoss(alpha=class_weights, gamma=gamma)
    
    elif loss_name == 'label_smoothing':
        smoothing = kwargs.get('smoothing', 0.1)
        return LabelSmoothingCrossEntropy(smoothing=smoothing)
    
    elif loss_name == 'combined':
        # Combine cross entropy with focal loss
        ce = nn.CrossEntropyLoss(weight=class_weights)
        focal = FocalLoss(alpha=class_weights, gamma=2.0)
        return CombinedLoss([ce, focal], weights=[0.5, 0.5])
    
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")
