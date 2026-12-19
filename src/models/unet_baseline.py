"""Block B3: deterministic 2D U-Net baseline (9-channel conditioning -> peak depth)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two (Conv3x3 -> GroupNorm(8) -> SiLU) layers."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(groups, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(groups, out_ch), nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    """Bilinear x2 upsample + conv, concatenate the skip, then a :class:`ConvBlock`."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(groups, out_ch), nn.SiLU())
        self.block = ConvBlock(out_ch + skip_ch, out_ch, groups)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([self.reduce(x), skip], dim=1))


class DeterministicFloodUNet(nn.Module):
    """4-stage encoder-decoder U-Net with skip connections and a Softplus head.

    Args:
        in_channels: Conditioning channels (9).
        out_channels: Output channels (1, peak depth in metres).
        channels: Feature widths of the four stages.
    """

    def __init__(self, in_channels: int = 9, out_channels: int = 1,
                 channels: tuple[int, int, int, int] = (32, 64, 128, 256)) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.enc1 = ConvBlock(in_channels, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.enc4 = ConvBlock(c3, c4)
        self.pool = nn.MaxPool2d(2)
        self.up3 = UpBlock(c4, c3, c3)
        self.up2 = UpBlock(c3, c2, c2)
        self.up1 = UpBlock(c2, c1, c1)
        self.head = nn.Conv2d(c1, out_channels, 1)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map normalized inputs (B, 9, H, W) to non-negative depth (B, 1, H, W)."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d3 = self.up3(e4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        return self.softplus(self.head(d1))
