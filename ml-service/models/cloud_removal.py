"""
cloud_removal.py — Pix2Pix Conditional GAN for Cloud Removal
==============================================================
Implements the two core components of a Pix2Pix architecture for removing
clouds from Sentinel-2 satellite imagery:

    1. **Generator (U-Net)**   — Encoder-decoder with skip connections.
       Input:  (B, 3, 256, 256) cloudy RGB patch
       Output: (B, 3, 256, 256) predicted clear RGB patch

    2. **Discriminator (PatchGAN)** — Classifies overlapping 70×70 receptive
       field patches as real or fake.
       Input:  (B, 6, 256, 256) concatenated [input | target_or_generated]
       Output: (B, 1, 30, 30) patch-level predictions

Architecture Reference:
    Isola et al., "Image-to-Image Translation with Conditional Adversarial
    Networks" (Pix2Pix), CVPR 2017.
"""

import torch
import torch.nn as nn
from typing import Optional


# =============================================================================
# Weight Initialization
# =============================================================================
def init_weights(net: nn.Module, mean: float = 0.0, std: float = 0.02) -> None:
    """
    Initialize network weights from a normal distribution, following the
    original Pix2Pix / DCGAN convention.

    Applies to Conv2d, ConvTranspose2d, and BatchNorm2d layers:
        - Conv / ConvTranspose:  N(mean, std)
        - BatchNorm:             N(1.0, std), bias = 0

    Args:
        net  : The network module to initialize.
        mean : Mean of the normal distribution (default 0.0).
        std  : Standard deviation (default 0.02).
    """
    def _init_fn(m: nn.Module) -> None:
        classname = m.__class__.__name__
        if classname.find("Conv") != -1 and hasattr(m, "weight"):
            nn.init.normal_(m.weight.data, mean, std)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find("BatchNorm") != -1:
            nn.init.normal_(m.weight.data, 1.0, std)
            nn.init.constant_(m.bias.data, 0.0)

    net.apply(_init_fn)


# =============================================================================
# U-Net Building Blocks
# =============================================================================
class _EncoderBlock(nn.Module):
    """
    Single encoder (downsampling) block:
        Conv2d(4×4, stride 2, pad 1) → [BatchNorm] → LeakyReLU(0.2)

    Halves the spatial resolution while doubling the feature depth.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=4,
                      stride=2, padding=1, bias=False),
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DecoderBlock(nn.Module):
    """
    Single decoder (upsampling) block:
        ConvTranspose2d(4×4, stride 2, pad 1) → BatchNorm → [Dropout(0.5)] → ReLU

    Doubles the spatial resolution.  Input channels are doubled when skip
    connections are concatenated (handled externally in the Generator).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_dropout: bool = False,
    ) -> None:
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4,
                               stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# =============================================================================
# Generator — U-Net with Skip Connections
# =============================================================================
class Generator(nn.Module):
    """
    U-Net Generator for Pix2Pix cloud removal.

    Architecture (for 256×256 input):
        ┌───────────────────────────────────────────────────────┐
        │  Encoder                Decoder (+ skip connections)  │
        │  e1: 256→128  ──────►  d7: 128→256  → concat(e1)     │
        │  e2: 128→64   ──────►  d6:  64→128  → concat(e2)     │
        │  e3:  64→32   ──────►  d5:  32→ 64  → concat(e3)     │
        │  e4:  32→16   ──────►  d4:  16→ 32  → concat(e4)     │
        │  e5:  16→8    ──────►  d3:   8→ 16  → concat(e5)     │
        │  e6:   8→4    ──────►  d2:   4→  8  → concat(e6)     │
        │  e7:   4→2    ──────►  d1:   2→  4  → concat(e7)     │
        │  e8:   2→1 (bottleneck)                                │
        └───────────────────────────────────────────────────────┘

    Args:
        in_channels  : Number of input channels (default 3, RGB).
        out_channels : Number of output channels (default 3, RGB).
        ngf          : Base number of generator filters (default 64).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        ngf: int = 64,
    ) -> None:
        super().__init__()

        # ── Encoder ──────────────────────────────────────────────────────
        # No batchnorm on e1 (first encoder layer) per Pix2Pix convention.
        self.e1 = _EncoderBlock(in_channels, ngf, use_batchnorm=False)  # 256→128
        self.e2 = _EncoderBlock(ngf, ngf * 2)                           # 128→64
        self.e3 = _EncoderBlock(ngf * 2, ngf * 4)                       # 64→32
        self.e4 = _EncoderBlock(ngf * 4, ngf * 8)                       # 32→16
        self.e5 = _EncoderBlock(ngf * 8, ngf * 8)                       # 16→8
        self.e6 = _EncoderBlock(ngf * 8, ngf * 8)                       # 8→4
        self.e7 = _EncoderBlock(ngf * 8, ngf * 8)                       # 4→2

        # Bottleneck — no batchnorm, uses ReLU instead of LeakyReLU.
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4,
                      stride=2, padding=1, bias=False),              # 2→1
            nn.ReLU(inplace=True),
        )

        # ── Decoder ──────────────────────────────────────────────────────
        # d1–d3 use dropout (0.5) per Pix2Pix convention.
        # In-channels are doubled due to skip-connection concatenation.
        self.d1 = _DecoderBlock(ngf * 8, ngf * 8, use_dropout=True)      # 1→2
        self.d2 = _DecoderBlock(ngf * 8 * 2, ngf * 8, use_dropout=True)  # 2→4
        self.d3 = _DecoderBlock(ngf * 8 * 2, ngf * 8, use_dropout=True)  # 4→8
        self.d4 = _DecoderBlock(ngf * 8 * 2, ngf * 8)                    # 8→16
        self.d5 = _DecoderBlock(ngf * 8 * 2, ngf * 4)                    # 16→32
        self.d6 = _DecoderBlock(ngf * 4 * 2, ngf * 2)                    # 32→64
        self.d7 = _DecoderBlock(ngf * 2 * 2, ngf)                        # 64→128

        # Final layer — upsample to original resolution + Tanh for [-1, 1].
        self.final = nn.Sequential(
            nn.ConvTranspose2d(ngf * 2, out_channels, kernel_size=4,
                               stride=2, padding=1),                 # 128→256
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x : Input tensor of shape (B, in_channels, 256, 256).

        Returns:
            Output tensor of shape (B, out_channels, 256, 256) in [-1, 1].
        """
        # ── Encoder path ─────────────────────────────────────────────────
        e1 = self.e1(x)          # (B, 64, 128, 128)
        e2 = self.e2(e1)         # (B, 128, 64, 64)
        e3 = self.e3(e2)         # (B, 256, 32, 32)
        e4 = self.e4(e3)         # (B, 512, 16, 16)
        e5 = self.e5(e4)         # (B, 512, 8, 8)
        e6 = self.e6(e5)         # (B, 512, 4, 4)
        e7 = self.e7(e6)         # (B, 512, 2, 2)

        # ── Bottleneck ───────────────────────────────────────────────────
        b = self.bottleneck(e7)  # (B, 512, 1, 1)

        # ── Decoder path with skip connections ───────────────────────────
        d1 = self.d1(b)                            # (B, 512, 2, 2)
        d2 = self.d2(torch.cat([d1, e7], dim=1))   # (B, 512, 4, 4)
        d3 = self.d3(torch.cat([d2, e6], dim=1))   # (B, 512, 8, 8)
        d4 = self.d4(torch.cat([d3, e5], dim=1))   # (B, 512, 16, 16)
        d5 = self.d5(torch.cat([d4, e4], dim=1))   # (B, 256, 32, 32)
        d6 = self.d6(torch.cat([d5, e3], dim=1))   # (B, 128, 64, 64)
        d7 = self.d7(torch.cat([d6, e2], dim=1))   # (B, 64, 128, 128)

        return self.final(torch.cat([d7, e1], dim=1))  # (B, 3, 256, 256)


# =============================================================================
# Discriminator — 70×70 PatchGAN
# =============================================================================
class Discriminator(nn.Module):
    """
    PatchGAN Discriminator that classifies whether overlapping 70×70
    image patches are real or fake.

    The final output is a 2D map where each value represents the
    discriminator's confidence that the corresponding receptive-field
    patch is real.

    Architecture:
        C64 → C128 → C256 → C512 → 1-channel prediction
        (C = Conv2d 4×4 stride 2, BatchNorm, LeakyReLU 0.2)

    For 256×256 input the output is (B, 1, 30, 30).

    Args:
        in_channels : Number of input channels (default 6 = input 3 + target 3).
        ndf         : Base number of discriminator filters (default 64).
    """

    def __init__(
        self,
        in_channels: int = 6,
        ndf: int = 64,
    ) -> None:
        super().__init__()

        self.model = nn.Sequential(
            # Layer 1 — no BatchNorm per DCGAN/Pix2Pix convention.
            # Input: (B, 6, 256, 256) → (B, 64, 128, 128)
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2,
                      padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 2: (B, 64, 128, 128) → (B, 128, 64, 64)
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2,
                      padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 3: (B, 128, 64, 64) → (B, 256, 32, 32)
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2,
                      padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 4: stride=1 to control receptive-field size.
            # (B, 256, 32, 32) → (B, 512, 31, 31)
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 5: 1-channel prediction map (no activation — raw logits).
            # (B, 512, 31, 31) → (B, 1, 30, 30)
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1,
                      padding=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x : Concatenated input+target tensor (B, in_channels, 256, 256).

        Returns:
            Patch-level prediction map (B, 1, 30, 30).  Raw logits —
            apply sigmoid externally or use ``BCEWithLogitsLoss``.
        """
        return self.model(x)
