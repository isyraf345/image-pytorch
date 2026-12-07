"""PatchGAN Discriminator for crisp local pixel-art texture realism."""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """70x70-style PatchGAN discriminator classifying local patches as real or fake.

    Instead of collapsing the image into a single scalar, outputs a spatial grid
    of real/fake logits so the generator learns sharp local outlines and shading.
    """

    def __init__(self, in_channels: int = 3, base_filters: int = 64) -> None:
        super().__init__()
        self.model = nn.Sequential(
            # 128x128 -> 64x64 (no normalization on first layer)
            nn.Conv2d(in_channels, base_filters, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # 64x64 -> 32x32
            nn.Conv2d(
                base_filters, base_filters * 2, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.InstanceNorm2d(base_filters * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # 32x32 -> 16x16
            nn.Conv2d(
                base_filters * 2, base_filters * 4, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.InstanceNorm2d(base_filters * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # 16x16 -> 15x15
            nn.Conv2d(
                base_filters * 4, base_filters * 8, kernel_size=4, stride=1, padding=1, bias=False
            ),
            nn.InstanceNorm2d(base_filters * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # 15x15 -> 14x14 patch logits (used with LSGAN MSE loss)
            nn.Conv2d(base_filters * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
