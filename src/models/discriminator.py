"""PatchGAN discriminator for CycleGAN."""

from __future__ import annotations

import torch
from torch import nn


class PatchGANDiscriminator(nn.Module):
    """Classify overlapping image patches as real or generated."""

    def __init__(
        self,
        input_channels: int = 3,
        base_filters: int = 64,
        layers: int = 3,
        max_filter_multiplier: int = 8,
    ):
        super().__init__()
        if min(input_channels, base_filters, layers, max_filter_multiplier) <= 0:
            raise ValueError("Discriminator dimensions and layer counts must be positive.")

        modules: list[nn.Module] = [
            nn.Conv2d(
                input_channels,
                base_filters,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        previous_multiplier = 1
        for layer in range(1, layers):
            multiplier = min(2**layer, max_filter_multiplier)
            modules.extend(
                [
                    nn.Conv2d(
                        base_filters * previous_multiplier,
                        base_filters * multiplier,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.InstanceNorm2d(base_filters * multiplier),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            previous_multiplier = multiplier

        multiplier = min(2**layers, max_filter_multiplier)
        modules.extend(
            [
                nn.Conv2d(
                    base_filters * previous_multiplier,
                    base_filters * multiplier,
                    kernel_size=4,
                    stride=1,
                    padding=1,
                    bias=False,
                ),
                nn.InstanceNorm2d(base_filters * multiplier),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(
                    base_filters * multiplier,
                    1,
                    kernel_size=4,
                    stride=1,
                    padding=1,
                ),
            ]
        )
        self.model = nn.Sequential(*modules)
        self.input_channels = input_channels

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError("Discriminator input must have shape (N, C, H, W).")
        if inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got {inputs.shape[1]}."
            )
        if inputs.shape[-2] < 32 or inputs.shape[-1] < 32:
            raise ValueError("PatchGAN input height and width must be at least 32.")
        return self.model(inputs)
