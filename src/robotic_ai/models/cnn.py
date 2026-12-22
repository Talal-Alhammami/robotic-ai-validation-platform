"""Compact CNN policy for 3-action robot imitation learning."""
import torch
from torch import nn


class RobotActionCNN(nn.Module):
    """Input: normalized RGB [N, 3, 224, 224]; output: 3 action logits."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        if num_classes != 3:
            raise ValueError("RobotActionCNN currently supports exactly 3 actions")
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[2:] != (224, 224):
            raise ValueError(f"Expected input shape [N, 3, 224, 224], got {tuple(x.shape)}")
        return self.classifier(self.features(x))
