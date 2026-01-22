from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn

try:
    from torchvision import models
except ImportError as e:
    raise ImportError(
        "torchvision is required for pretrained models. Install with: pip install torchvision"
    ) from e


class SmallCNN(nn.Module):
    """
    Simple baseline CNN for grayscale images.
    Expects input shape: (B, 1, H, W)
    """

    def __init__(self, num_classes: int = 6, dropout: float = 0.3):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            )

        self.features = nn.Sequential(
            conv_block(1, 32),   # -> (B, 32, H/2, W/2)
            conv_block(32, 64),  # -> (B, 64, H/4, W/4)
            conv_block(64, 128), # -> (B, 128, H/8, W/8)
            conv_block(128, 256) # -> (B, 256, H/16, W/16)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def build_resnet18(num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """
    ResNet18 transfer learning model.

    NOTE: This expects 3-channel input (B, 3, H, W).
    For grayscale datasets, convert grayscale -> 3 channels in transforms.
    """
    if pretrained:
        # torchvision>=0.13 uses weights enums
        try:
            weights = models.ResNet18_Weights.DEFAULT
            model = models.resnet18(weights=weights)
        except Exception:
            model = models.resnet18(pretrained=True)
    else:
        model = models.resnet18(weights=None)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


@dataclass(frozen=True)
class ModelConfig:
    name: Literal["small_cnn", "resnet18"] = "resnet18"
    num_classes: int = 6
    pretrained: bool = True
    dropout: float = 0.3


def build_model(cfg: ModelConfig) -> nn.Module:
    """
    Model factory.
    """
    if cfg.name == "small_cnn":
        return SmallCNN(num_classes=cfg.num_classes, dropout=cfg.dropout)
    if cfg.name == "resnet18":
        return build_resnet18(num_classes=cfg.num_classes, pretrained=cfg.pretrained)

    raise ValueError(f"Unknown model name: {cfg.name}")
