"""
super_resolution.py — SRGAN for Super-Resolution
====================================================
Implements the full SRGAN architecture for 4× upscaling of Sentinel-2
satellite imagery:

    1. **Generator (SRResNet)** — Residual blocks + PixelShuffle upsampling.
       Input:  (B, 3, 64, 64)   low-resolution RGB patch
       Output: (B, 3, 256, 256) super-resolved RGB patch

    2. **Discriminator** — VGG-style classifier that distinguishes real HR
       patches from super-resolved fakes.
       Input:  (B, 3, 256, 256) HR-sized patch
       Output: (B, 1) real/fake logit

Architecture References:
    Ledig et al., "Photo-Realistic Single Image Super-Resolution Using a
    Generative Adversarial Network" (SRGAN), CVPR 2017.

    Wang et al., "ESRGAN: Enhanced Super-Resolution Generative Adversarial
    Networks", ECCV 2018 Workshops.
"""

import math
import torch
import torch.nn as nn
from typing import Optional


# =============================================================================
# Weight Initialization
# =============================================================================
def init_weights(net: nn.Module, mean: float = 0.0, std: float = 0.02) -> None:
    """
    Initialize network weights from a normal distribution.

    Applies to Conv2d and BatchNorm2d layers:
        - Conv:       N(mean, std), bias = 0
        - BatchNorm:  N(1.0, std),  bias = 0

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
# Generator Building Blocks
# =============================================================================
class _ResidualBlock(nn.Module):
    """
    Standard SRResNet residual block:
        Conv(3×3) → BatchNorm → PReLU → Conv(3×3) → BatchNorm → + skip

    Maintains spatial resolution and channel count throughout.
    """

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _UpsampleBlock(nn.Module):
    """
    Sub-pixel upsampling block (PixelShuffle):
        Conv(3×3) → PixelShuffle(2×) → PReLU

    Doubles the spatial resolution using learned sub-pixel convolution,
    which is more memory-efficient and produces fewer checkerboard
    artifacts than transposed convolution.
    """

    def __init__(self, in_channels: int, scale_factor: int = 2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * (scale_factor ** 2),
                      kernel_size=3, stride=1, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.PReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# =============================================================================
# Generator — SRResNet
# =============================================================================
class Generator(nn.Module):
    """
    SRResNet Generator for 4× super-resolution.

    Architecture:
        ┌─────────────────────────────────────────────────┐
        │  Initial feature extraction                     │
        │    Conv(9×9) → PReLU                            │
        │                                                 │
        │  Residual body (16 blocks)                      │
        │    [Conv(3×3) → BN → PReLU → Conv(3×3) → BN]   │
        │     + global skip                               │
        │                                                 │
        │  Post-residual                                  │
        │    Conv(3×3) → BN  + initial skip               │
        │                                                 │
        │  Upsampling (×4 = two ×2 PixelShuffle blocks)   │
        │    Conv(3×3) → PixelShuffle(2) → PReLU  (×2)   │
        │                                                 │
        │  Output                                         │
        │    Conv(9×9) → Tanh → [-1, 1]                   │
        └─────────────────────────────────────────────────┘

    Args:
        in_channels         : Input channels (default 3, RGB).
        out_channels        : Output channels (default 3, RGB).
        num_residual_blocks : Number of residual blocks (default 16).
        ngf                 : Base feature count (default 64).
        upscale_factor      : Total upscaling factor (default 4; must be
                              a power of 2).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_residual_blocks: int = 16,
        ngf: int = 64,
        upscale_factor: int = 4,
    ) -> None:
        super().__init__()

        if upscale_factor < 1 or (upscale_factor & (upscale_factor - 1)):
            raise ValueError(
                f"upscale_factor must be a power of 2, got {upscale_factor}"
            )

        # ── Initial feature extraction ───────────────────────────────────
        # Large 9×9 kernel captures broader spatial context from the LR input.
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, ngf, kernel_size=9, stride=1, padding=4),
            nn.PReLU(),
        )

        # ── Residual body ────────────────────────────────────────────────
        self.residual_blocks = nn.Sequential(
            *[_ResidualBlock(ngf) for _ in range(num_residual_blocks)]
        )

        # Post-residual conv + BN (receives the global skip connection).
        self.post_residual = nn.Sequential(
            nn.Conv2d(ngf, ngf, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
        )

        # ── Upsampling ───────────────────────────────────────────────────
        # 4× = two successive 2× PixelShuffle blocks.
        num_upsample_blocks = int(math.log2(upscale_factor))
        self.upsample = nn.Sequential(
            *[_UpsampleBlock(ngf, scale_factor=2)
              for _ in range(num_upsample_blocks)]
        )

        # ── Final output layer ───────────────────────────────────────────
        # 9×9 kernel mirrors the initial conv; Tanh clamps output to [-1, 1]
        # which matches the normalized training data.
        self.output = nn.Sequential(
            nn.Conv2d(ngf, out_channels, kernel_size=9, stride=1, padding=4),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x : Low-resolution input (B, 3, H, W).
                For the default 4× model: (B, 3, 64, 64).

        Returns:
            Super-resolved output (B, 3, H*4, W*4).
                For the default 4× model: (B, 3, 256, 256) in [-1, 1].
        """
        # Initial feature extraction.
        initial = self.initial(x)                    # (B, 64, 64, 64)

        # Residual body with global skip connection.
        residual = self.residual_blocks(initial)      # (B, 64, 64, 64)
        residual = self.post_residual(residual)       # (B, 64, 64, 64)
        features = residual + initial                 # Global skip

        # Upsample 4×.
        upsampled = self.upsample(features)           # (B, 64, 256, 256)

        # Final output.
        return self.output(upsampled)                 # (B, 3, 256, 256)


# =============================================================================
# Discriminator Building Blocks
# =============================================================================
class _DiscConvBlock(nn.Module):
    """
    Single discriminator convolutional block:
        Conv(3×3) → [BatchNorm] → LeakyReLU(0.2)

    Args:
        in_ch    : Input channels.
        out_ch   : Output channels.
        stride   : Convolution stride (1 = same size, 2 = halve).
        use_bn   : Whether to apply BatchNorm (disabled on first layer).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride,
                      padding=1, bias=not use_bn),
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# =============================================================================
# Discriminator — VGG-style (SRGAN)
# =============================================================================
class Discriminator(nn.Module):
    """
    VGG-style Discriminator for SRGAN.

    Classifies HR-sized patches (256×256) as real or super-resolved.
    Uses progressively deeper convolutional blocks with stride-2
    downsampling, followed by a dense classifier head.

    Architecture (for 256×256 input):
        ┌──────────────────────────────────────────────────────┐
        │  Conv blocks (VGG-style feature extraction)          │
        │    64  → 64(s2)  → 128 → 128(s2)                    │
        │    → 256 → 256(s2) → 512 → 512(s2)                  │
        │                                                      │
        │  Classifier head                                     │
        │    AdaptiveAvgPool(6×6) → Flatten                    │
        │    → Dense(512*6*6, 1024) → LeakyReLU(0.2)          │
        │    → Dense(1024, 1)  (raw logit)                     │
        └──────────────────────────────────────────────────────┘

    For 256×256 input the spatial progression is:
        256→256→128→128→64→64→32→32→16 → Pool(6×6) → Dense → 1

    Args:
        in_channels : Number of input channels (default 3, RGB).
        ndf         : Base feature count (default 64).
    """

    def __init__(
        self,
        in_channels: int = 3,
        ndf: int = 64,
    ) -> None:
        super().__init__()

        # ── Convolutional feature extractor ───────────────────────────────
        # Follows the SRGAN paper: 8 conv blocks doubling channels every
        # two layers, alternating stride-1 (same size) and stride-2 (halve).
        self.features = nn.Sequential(
            # Block 1: (B, 3, 256, 256) → (B, 64, 256, 256)
            # No BatchNorm on the first layer (DCGAN convention).
            _DiscConvBlock(in_channels, ndf, stride=1, use_bn=False),

            # Block 2: (B, 64, 256, 256) → (B, 64, 128, 128)
            _DiscConvBlock(ndf, ndf, stride=2),

            # Block 3: (B, 64, 128, 128) → (B, 128, 128, 128)
            _DiscConvBlock(ndf, ndf * 2, stride=1),

            # Block 4: (B, 128, 128, 128) → (B, 128, 64, 64)
            _DiscConvBlock(ndf * 2, ndf * 2, stride=2),

            # Block 5: (B, 128, 64, 64) → (B, 256, 64, 64)
            _DiscConvBlock(ndf * 2, ndf * 4, stride=1),

            # Block 6: (B, 256, 64, 64) → (B, 256, 32, 32)
            _DiscConvBlock(ndf * 4, ndf * 4, stride=2),

            # Block 7: (B, 256, 32, 32) → (B, 512, 32, 32)
            _DiscConvBlock(ndf * 4, ndf * 8, stride=1),

            # Block 8: (B, 512, 32, 32) → (B, 512, 16, 16)
            _DiscConvBlock(ndf * 8, ndf * 8, stride=2),
        )

        # ── Dense classifier head ────────────────────────────────────────
        # AdaptiveAvgPool makes the discriminator input-size agnostic.
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),             # (B, 512, 6, 6)
            nn.Flatten(),                              # (B, 512*6*6 = 18432)
            nn.Linear(ndf * 8 * 6 * 6, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),                        # (B, 1) — raw logit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x : HR-sized RGB patch (B, 3, 256, 256).

        Returns:
            Scalar logit (B, 1). Raw — apply sigmoid externally or
            use ``BCEWithLogitsLoss``.
        """
        features = self.features(x)
        return self.classifier(features)
