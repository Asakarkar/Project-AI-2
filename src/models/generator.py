"""ResNet generators used by the CycleGAN image-translation model."""

from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Two-convolution residual block with reflection padding and instance norm."""

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        layers.extend(
            [
                nn.ReflectionPad2d(1),
                nn.Conv2d(channels, channels, kernel_size=3, bias=False),
                nn.InstanceNorm2d(channels),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.block(inputs)


class ResNetGenerator(nn.Module):
    """ResNet image generator with two down/up-sampling stages and tanh output."""

    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 3,
        base_filters: int = 64,
        residual_blocks: int = 9,
        dropout: float = 0.0,
    ):
        super().__init__()
        if input_channels <= 0 or output_channels <= 0 or base_filters <= 0:
            raise ValueError("Channel counts and base_filters must be positive.")
        if residual_blocks < 0:
            raise ValueError("residual_blocks must be non-negative.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, base_filters, kernel_size=7, bias=False),
            nn.InstanceNorm2d(base_filters),
            nn.ReLU(inplace=True),
        ]
        filters = base_filters
        for _ in range(2):
            layers.extend(
                [
                    nn.Conv2d(
                        filters,
                        filters * 2,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.InstanceNorm2d(filters * 2),
                    nn.ReLU(inplace=True),
                ]
            )
            filters *= 2

        layers.extend(
            ResidualBlock(filters, dropout=dropout)
            for _ in range(residual_blocks)
        )

        for _ in range(2):
            layers.extend(
                [
                    nn.ConvTranspose2d(
                        filters,
                        filters // 2,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                        bias=False,
                    ),
                    nn.InstanceNorm2d(filters // 2),
                    nn.ReLU(inplace=True),
                ]
            )
            filters //= 2

        layers.extend(
            [
                nn.ReflectionPad2d(3),
                nn.Conv2d(filters, output_channels, kernel_size=7),
                nn.Tanh(),
            ]
        )
        self.model = nn.Sequential(*layers)
        self.input_channels = input_channels
        self.output_channels = output_channels

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError("Generator input must have shape (N, C, H, W).")
        if inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got {inputs.shape[1]}."
            )
        if inputs.shape[-2] < 16 or inputs.shape[-1] < 16:
            raise ValueError("Generator input height and width must be at least 16.")
        if inputs.shape[-2] % 4 or inputs.shape[-1] % 4:
            raise ValueError("Generator input height and width must be divisible by 4.")
        return self.model(inputs)
