"""
models — PyTorch Model Architectures for Resolute
===================================================
Exports:
    Cloud Removal (Pix2Pix):
        - Generator         (U-Net encoder-decoder)
        - Discriminator      (70×70 PatchGAN)
        - init_weights       (normal distribution initializer)

    Super-Resolution (SRGAN):
        - SRGenerator        (residual blocks + PixelShuffle 4× upscale)
        - SRDiscriminator    (VGG-style classifier)
        - sr_init_weights    (normal distribution initializer)
"""

from .cloud_removal import Generator, Discriminator, init_weights
from .super_resolution import (
    Generator as SRGenerator,
    Discriminator as SRDiscriminator,
    init_weights as sr_init_weights,
)

__all__ = [
    "Generator",
    "Discriminator",
    "init_weights",
    "SRGenerator",
    "SRDiscriminator",
    "sr_init_weights",
]
