"""
Transfer learning models using pretrained backbones.

Baseline B (Real): ResNet18 for strong performance fast.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class GrayscaleToRGB(nn.Module):
    """Convert grayscale (1-channel) to RGB (3-channel) by duplication."""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, 1, H, W)
        Returns:
            Tensor of shape (B, 3, H, W) with duplicated channels
        """
        if x.size(1) == 1:
            return x.repeat(1, 3, 1, 1)
        return x


class TransferLearningModel(nn.Module):
    """
    Baseline B: Transfer learning model using pretrained backbone.
    
    Recommended: ResNet18 for strong default performance.
    - Fast training
    - Credible benchmark for later improvements
    - Well-understood architecture (interview-friendly)
    
    Grayscale Handling (Option 1 - Recommended):
    - Convert 1-channel → 3-channel by duplication
    - Works with ImageNet pretrained weights directly
    - Simpler and less error-prone than modifying first conv layer
    
    Args:
        backbone_name: Name of the backbone ('resnet18', 'resnet50', 'efficientnet_b0', etc.)
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        freeze_backbone: Whether to freeze backbone weights initially
        grayscale_input: Whether input is grayscale (will convert to RGB)
    """
    
    def __init__(
        self,
        backbone_name: str = 'resnet18',
        num_classes: int = 6,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        grayscale_input: bool = True
    ):
        super(TransferLearningModel, self).__init__()
        
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.grayscale_input = grayscale_input
        
        # Grayscale to RGB conversion layer (Option 1: recommended for simplicity)
        self.gray_to_rgb = GrayscaleToRGB() if grayscale_input else nn.Identity()
        
        # Load backbone
        self.backbone = self._load_backbone(backbone_name, pretrained)
        
        # Freeze backbone if specified
        if freeze_backbone:
            self.freeze_backbone()
        
        # Get feature dimension
        feature_dim = self._get_feature_dim()
        
        # Simpler classifier head for 6 classes (not too deep)
        self.classifier = nn.Linear(feature_dim, num_classes)
        
        # Initialize the new classifier
        nn.init.normal_(self.classifier.weight, 0, 0.01)
        nn.init.constant_(self.classifier.bias, 0)
    
    def _load_backbone(self, backbone_name: str, pretrained: bool) -> nn.Module:
        """Load pretrained backbone model."""
        if backbone_name == 'resnet18':
            model = models.resnet18(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])  # Remove FC layer
        
        elif backbone_name == 'resnet50':
            model = models.resnet50(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])
        
        elif backbone_name == 'resnet101':
            model = models.resnet101(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])
        
        elif backbone_name == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=pretrained)
            model.classifier = nn.Identity()  # Remove classifier
        
        elif backbone_name == 'efficientnet_b3':
            model = models.efficientnet_b3(pretrained=pretrained)
            model.classifier = nn.Identity()
        
        elif backbone_name == 'mobilenet_v3_large':
            model = models.mobilenet_v3_large(pretrained=pretrained)
            model.classifier = nn.Identity()
        
        elif backbone_name == 'densenet121':
            model = models.densenet121(pretrained=pretrained)
            model.classifier = nn.Identity()
        
        elif backbone_name == 'vgg16':
            model = models.vgg16(pretrained=pretrained)
            model.classifier = nn.Identity()
        
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        
        return model
    
    def _get_feature_dim(self) -> int:
        """Get feature dimension of backbone."""
        feature_dims = {
            'resnet18': 512,
            'resnet50': 2048,
            'resnet101': 2048,
            'efficientnet_b0': 1280,
            'efficientnet_b3': 1536,
            'mobilenet_v3_large': 960,
            'densenet121': 1024,
            'vgg16': 25088,
        }
        return feature_dims.get(self.backbone_name, 2048)
    
    def freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 1 or 3, H, W)
               If grayscale_input=True, expects (B, 1, H, W)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Convert grayscale to RGB if needed (Option 1: channel duplication)
        x = self.gray_to_rgb(x)  # (B, 1, H, W) -> (B, 3, H, W) or identity
        
        # Extract features
        features = self.backbone(x)
        features = torch.flatten(features, 1)
        
        # Classify
        output = self.classifier(features)
        
        return output
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before the classifier.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
        
        Returns:
            Feature tensor
        """
        features = self.backbone(x)
        features = torch.flatten(features, 1)
        return features


def get_resnet18(num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """Get ResNet18 model."""
    return TransferLearningModel(
        backbone_name='resnet18',
        num_classes=num_classes,
        pretrained=pretrained
    )


def get_resnet50(num_classes: int = 6, pretrained: bool = True, 
                 freeze_backbone: bool = False) -> nn.Module:
    """Get ResNet50 model."""
    return TransferLearningModel(
        backbone_name='resnet50',
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )


def get_efficientnet_b0(num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """Get EfficientNet-B0 model."""
    return TransferLearningModel(
        backbone_name='efficientnet_b0',
        num_classes=num_classes,
        pretrained=pretrained
    )


def get_efficientnet_b3(num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """Get EfficientNet-B3 model."""
    return TransferLearningModel(
        backbone_name='efficientnet_b3',
        num_classes=num_classes,
        pretrained=pretrained
    )


def get_mobilenet(num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """Get MobileNetV3 model (lightweight for edge deployment)."""
    return TransferLearningModel(
        backbone_name='mobilenet_v3_large',
        num_classes=num_classes,
        pretrained=pretrained
    )
