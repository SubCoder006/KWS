"""Two models over the same MFCC input: an ANN (MLP) baseline and a small CNN."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Plain fully-connected ANN: flatten the MFCC "image" and classify."""

    def __init__(self, n_classes: int, in_shape: tuple[int, int], dropout: float = 0.3):
        super().__init__()
        n_in = in_shape[0] * in_shape[1]
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_in, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, n_mfcc, frames)
        return self.net(x)


class SmallCNN(nn.Module):
    """~100k-parameter CNN. Usually several points better than the MLP."""

    def __init__(self, n_classes: int, in_shape: tuple[int, int], dropout: float = 0.3):
        super().__init__()

        def block(cin: int, cout: int, pool: bool) -> nn.Sequential:
            layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU()]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(block(1, 32, True), block(32, 64, True), block(64, 128, False))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, n_mfcc, frames)
        return self.head(self.features(x.unsqueeze(1)))


ARCHS = {"mlp": MLP, "cnn": SmallCNN}


def build_model(arch: str, n_classes: int, in_shape: tuple[int, int]) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch '{arch}'. Choose from {list(ARCHS)}")
    return ARCHS[arch](n_classes, in_shape)
