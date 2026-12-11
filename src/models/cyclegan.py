"""CycleGAN model bundle: two ResNet generators and two PatchGAN critics."""

from __future__ import annotations

import torch
from torch import nn

from src.models.discriminator import PatchGANDiscriminator
from src.models.generator import ResNetGenerator


class CycleGAN(nn.Module):
    """Bidirectional day/night image translation model.

    Domain A is daytime and domain B is nighttime. Generator outputs are
    expected to use the ``[-1, 1]`` range produced by ``tanh``.
    """

    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 3,
        generator_filters: int = 64,
        discriminator_filters: int = 64,
        residual_blocks: int = 9,
        discriminator_layers: int = 3,
        generator_dropout: float = 0.0,
    ):
        super().__init__()
        self.G_A2B = ResNetGenerator(
            input_channels=input_channels,
            output_channels=output_channels,
            base_filters=generator_filters,
            residual_blocks=residual_blocks,
            dropout=generator_dropout,
        )
        self.G_B2A = ResNetGenerator(
            input_channels=output_channels,
            output_channels=input_channels,
            base_filters=generator_filters,
            residual_blocks=residual_blocks,
            dropout=generator_dropout,
        )
        self.D_A = PatchGANDiscriminator(
            input_channels=input_channels,
            base_filters=discriminator_filters,
            layers=discriminator_layers,
        )
        self.D_B = PatchGANDiscriminator(
            input_channels=output_channels,
            base_filters=discriminator_filters,
            layers=discriminator_layers,
        )

    def forward(
        self,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        fake_b = self.G_A2B(real_a)
        fake_a = self.G_B2A(real_b)
        return {
            "fake_B": fake_b,
            "rec_A": self.G_B2A(fake_b),
            "fake_A": fake_a,
            "rec_B": self.G_A2B(fake_a),
        }

    def initialize_weights(self, standard_deviation: float = 0.02) -> None:
        """Apply the common CycleGAN normal initialization."""
        if standard_deviation <= 0:
            raise ValueError("standard_deviation must be positive.")

        def initialize(module: nn.Module) -> None:
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(module.weight, mean=0.0, std=standard_deviation)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.InstanceNorm2d) and module.affine:
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        self.apply(initialize)
