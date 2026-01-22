"""
Baseline CNN models for surface defect detection.

Baseline A (Day 1): Simple CNN for sanity checks
Baseline B (Real): Transfer learning for strong reference
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    Baseline A: Day 1 baseline - Simple CNN for sanity checks.
    
    Purpose:
        - Verify data pipeline works
        - Catch data/label issues quickly
        - Fast training on CPU/GPU
        - Baseline you can beat with transfer learning
    
    Architecture (for 1×200×200 grayscale):
        - 4 conv blocks with BatchNorm + ReLU + MaxPool
        - Global Average Pooling
        - Single Linear classifier to 6 classes
        - Parameters: ~2M (modest, trains fast)
    
    Args:
        num_classes: Number of defect classes (default: 6)
        in_channels: Input channels (1 for grayscale, 3 for RGB)
        dropout: Dropout rate (0.2-0.5 recommended)
    """
    
    def __init__(self, num_classes: int = 6, in_channels: int = 1, dropout: float = 0.3):
        super(SimpleCNN, self).__init__()
        
        # 4 convolutional blocks: 1/3 -> 32 -> 64 -> 128 -> 256
        self.conv1 = self._make_conv_block(in_channels, 32)   # 200x200 -> 100x100
        self.conv2 = self._make_conv_block(32, 64)             # 100x100 -> 50x50
        self.conv3 = self._make_conv_block(64, 128)            # 50x50 -> 25x25
        self.conv4 = self._make_conv_block(128, 256)           # 25x25 -> 12x12
        
        # Global average pooling: 12x12x256 -> 256
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _make_conv_block(self, in_channels: int, out_channels: int) -> nn.Sequential:
        """Create a convolutional block with Conv2d -> BatchNorm -> ReLU -> MaxPool."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
    
    def _initialize_weights(self):
        """Initialize network weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, in_channels, H, W)
                Expected: (B, 1, 200, 200) for grayscale
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        # Global pooling and classifier
        x = self.global_pool(x)          # (B, 256, 1, 1)
        x = torch.flatten(x, 1)          # (B, 256)
        x = self.dropout(x)
        x = self.fc(x)                   # (B, num_classes)
        
        return x
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before the classifier.
        Useful for visualization and transfer learning.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
        
        Returns:
            Feature tensor of shape (batch_size, 256)
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        
        return x


# Backward compatibility
BaselineCNN = SimpleCNN


class ImprovedCNN(nn.Module):
    """
    Improved CNN with residual connections and attention.
    
    Args:
        num_classes: Number of defect classes
        dropout: Dropout rate
    """
    
    def __init__(self, num_classes: int = 6, dropout: float = 0.5):
        super(ImprovedCNN, self).__init__()
        
        # Initial convolution
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)
        
        self._initialize_weights()
    
    def _make_layer(self, in_channels: int, out_channels: int, 
                    num_blocks: int, stride: int = 1) -> nn.Sequential:
        """Create a layer with residual blocks."""
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


class ResidualBlock(nn.Module):
    """Residual block with skip connection."""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += self.shortcut(residual)
        out = F.relu(out)
        
        return out


def get_baseline_model(num_classes: int = 6, dropout: float = 0.5) -> nn.Module:
    """
    Get baseline CNN model.
    
    Args:
        num_classes: Number of classes
        dropout: Dropout rate
    
    Returns:
        BaselineCNN model
    """
    return BaselineCNN(num_classes=num_classes, dropout=dropout)


def get_improved_model(num_classes: int = 6, dropout: float = 0.5) -> nn.Module:
    """
    Get improved CNN model with residual connections.
    
    Args:
        num_classes: Number of classes
        dropout: Dropout rate
    
    Returns:
        ImprovedCNN model
    """
    return ImprovedCNN(num_classes=num_classes, dropout=dropout)
