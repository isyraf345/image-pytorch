"""ResNet-based Generator with multi-scale encoder feature hooks for CUT."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Standard InstanceNorm residual block with reflection padding."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResNetGenerator(nn.Module):
    """Lightweight ResNet Encoder-Decoder for 128x128 Portrait -> 16-bit Pixel Art.

    Supports `encode_only=True` to extract intermediate encoder feature maps
    at multiple spatial scales for PatchNCE contrastive learning.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_filters: int = 64,
        n_res_blocks: int = 6,
    ) -> None:
        super().__init__()

        # Encoder layers (kept as an explicit ModuleList for multi-scale PatchNCE hooks)
        self.encoder = nn.ModuleList(
            [
                # Layer 0: RGB input -> 64ch @ 128x128
                nn.Sequential(
                    nn.ReflectionPad2d(3),
                    nn.Conv2d(in_channels, base_filters, kernel_size=7, bias=False),
                    nn.InstanceNorm2d(base_filters),
                    nn.ReLU(inplace=True),
                ),
                # Layer 1: Downsample -> 128ch @ 64x64
                nn.Sequential(
                    nn.Conv2d(
                        base_filters,
                        base_filters * 2,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.InstanceNorm2d(base_filters * 2),
                    nn.ReLU(inplace=True),
                ),
                # Layer 2: Downsample -> 256ch @ 32x32
                nn.Sequential(
                    nn.Conv2d(
                        base_filters * 2,
                        base_filters * 4,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.InstanceNorm2d(base_filters * 4),
                    nn.ReLU(inplace=True),
                ),
            ]
        )

        # Bottleneck residual blocks (also hooked for deeper semantic PatchNCE features)
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(base_filters * 4) for _ in range(n_res_blocks)]
        )

        # Decoder: Upsample + Conv (avoids checkerboard artifacts vs ConvTranspose2d)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_filters * 4, base_filters * 2, kernel_size=3, bias=False),
            nn.InstanceNorm2d(base_filters * 2),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_filters * 2, base_filters, kernel_size=3, bias=False),
            nn.InstanceNorm2d(base_filters),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(3),
            nn.Conv2d(base_filters, out_channels, kernel_size=7),
            nn.Tanh(),  # Output in [-1, 1]
        )

        # Default layer indices to hook: [0 (RGB), 1 (64ch), 2 (128ch), 3 (256ch), 5 (ResBlock 2)]
        self.default_nce_layers = [0, 1, 2, 3, 5]

    def encode_features(
        self,
        x: torch.Tensor,
        layers: list[int] | None = None,
    ) -> list[torch.Tensor]:
        """Extract multi-scale feature maps from the encoder + early residual blocks."""
        target_layers = set(layers if layers is not None else self.default_nce_layers)
        feats: list[torch.Tensor] = []

        h = x
        layer_idx = 0
        if layer_idx in target_layers:
            feats.append(h)

        for block in self.encoder:
            layer_idx += 1
            h = block(h)
            if layer_idx in target_layers:
                feats.append(h)

        for block in self.res_blocks:
            layer_idx += 1
            h = block(h)
            if layer_idx in target_layers:
                feats.append(h)

        return feats

    def forward(
        self,
        x: torch.Tensor,
        encode_only: bool = False,
        nce_layers: list[int] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        if encode_only:
            return self.encode_features(x, layers=nce_layers)

        h = x
        for block in self.encoder:
            h = block(h)
        for block in self.res_blocks:
            h = block(h)
        return self.decoder(h)
