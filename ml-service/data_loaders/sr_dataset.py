"""
sr_dataset.py — Super-Resolution Dataset (SRGAN / SRResNet)
=============================================================
PyTorch Dataset that loads HR/LR image pairs using strict 1:1
filename mapping between ``hr/`` and ``lr/`` directories.

No CSV is required — pairing relies on identical filenames in
both subdirectories, following the convention used by EDSR,
RCAN, and Real-ESRGAN.

Directory layout expected:
    <root_dir>/
    ├── hr/
    │   ├── Urban001_20230409_RGB_0.png
    │   ├── Coast001_20230201_RGB_4.png
    │   └── ...
    └── lr/
        ├── Urban001_20230409_RGB_0.png
        ├── Coast001_20230201_RGB_4.png
        └── ...

Usage:
    >>> from data_loaders.sr_dataset import SuperResolutionDataset, get_dataloader
    >>> ds = SuperResolutionDataset(
    ...     root_dir="../dataset/super_resolution/train",
    ...     hr_size=256,
    ...     lr_size=64,
    ... )
    >>> sample = ds[0]
    >>> sample["hr"].shape   # torch.Size([3, 256, 256])
    >>> sample["lr"].shape   # torch.Size([3, 64, 64])
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# ── Module logger ────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)


# =============================================================================
# Dataset
# =============================================================================
class SuperResolutionDataset(Dataset):
    """
    Loads paired (LR, HR) RGB images for super-resolution training.

    Pairing logic:
        Globs all ``*.png`` files in ``<root_dir>/hr/``, then verifies
        that a matching filename exists under ``<root_dir>/lr/``.
        Only fully paired files are included; orphans are logged and
        excluded.

    Args:
        root_dir : Path to the split directory
                   (e.g. ``dataset/super_resolution/train``).
        hr_size  : Target spatial size for high-resolution images
                   (default 256 → 256×256).
        lr_size  : Target spatial size for low-resolution images
                   (default 64 → 64×64, i.e. 4× downscale).
    """

    def __init__(
        self,
        root_dir: str,
        hr_size: int = 256,
        lr_size: int = 64,
    ) -> None:
        super().__init__()

        self.hr_size = hr_size
        self.lr_size = lr_size

        hr_dir = Path(root_dir) / "hr"
        lr_dir = Path(root_dir) / "lr"

        # ── Validate directories ─────────────────────────────────────────
        if not hr_dir.is_dir():
            raise FileNotFoundError(f"HR directory not found: {hr_dir}")
        if not lr_dir.is_dir():
            raise FileNotFoundError(f"LR directory not found: {lr_dir}")

        # ── Discover paired filenames ────────────────────────────────────
        hr_files = {f.name for f in hr_dir.glob("*.png")}
        lr_files = {f.name for f in lr_dir.glob("*.png")}

        paired = sorted(hr_files & lr_files)       # intersection
        hr_only = hr_files - lr_files
        lr_only = lr_files - hr_files

        if hr_only:
            logger.warning(
                "[SR Dataset] %d HR images have no LR match — skipping: %s",
                len(hr_only),
                list(hr_only)[:5],
            )
        if lr_only:
            logger.warning(
                "[SR Dataset] %d LR images have no HR match — skipping: %s",
                len(lr_only),
                list(lr_only)[:5],
            )

        if len(paired) == 0:
            raise RuntimeError(
                f"No paired HR/LR images found under {root_dir}. "
                f"HR files: {len(hr_files)}, LR files: {len(lr_files)}."
            )

        # Store resolved absolute paths as tuples (hr_path, lr_path).
        self.pairs: List[tuple] = [
            (str(hr_dir / name), str(lr_dir / name))
            for name in paired
        ]

        logger.info(
            "[SuperResolutionDataset] root=%s | pairs=%d | "
            "hr_orphans=%d | lr_orphans=%d",
            root_dir, len(self.pairs), len(hr_only), len(lr_only),
        )

    # --------------------------------------------------------------------- #
    # Standard Dataset interface
    # --------------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        hr_path, lr_path = self.pairs[idx]

        # Load images with OpenCV (BGR → RGB).
        hr_bgr = cv2.imread(hr_path, cv2.IMREAD_COLOR)
        lr_bgr = cv2.imread(lr_path, cv2.IMREAD_COLOR)

        if hr_bgr is None:
            raise IOError(f"Failed to read HR image: {hr_path}")
        if lr_bgr is None:
            raise IOError(f"Failed to read LR image: {lr_path}")

        hr_rgb = cv2.cvtColor(hr_bgr, cv2.COLOR_BGR2RGB)
        lr_rgb = cv2.cvtColor(lr_bgr, cv2.COLOR_BGR2RGB)

        # Resize to the configured spatial sizes.
        hr_rgb = cv2.resize(
            hr_rgb,
            (self.hr_size, self.hr_size),
            interpolation=cv2.INTER_AREA,
        )
        lr_rgb = cv2.resize(
            lr_rgb,
            (self.lr_size, self.lr_size),
            interpolation=cv2.INTER_AREA,
        )

        # Normalize to [-1, 1]:  (pixel / 127.5) - 1.0
        hr_tensor = self._to_tensor(hr_rgb)
        lr_tensor = self._to_tensor(lr_rgb)

        return {"hr": hr_tensor, "lr": lr_tensor}

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #
    @staticmethod
    def _to_tensor(img_rgb: np.ndarray) -> torch.Tensor:
        """Convert a uint8 HWC numpy array to a float32 CHW tensor in [-1, 1]."""
        img = img_rgb.astype(np.float32)
        img = (img / 127.5) - 1.0              # [0, 255] → [-1, 1]
        img = np.transpose(img, (2, 0, 1))     # HWC → CHW
        return torch.from_numpy(img)


# =============================================================================
# Factory helper
# =============================================================================
def get_dataloader(
    root_dir: str,
    hr_size: int = 256,
    lr_size: int = 64,
    batch_size: int = 16,
    num_workers: int = 2,
    shuffle: Optional[bool] = None,
    split: str = "train",
) -> DataLoader:
    """
    Convenience wrapper that creates a ``SuperResolutionDataset`` and wraps
    it in a ``DataLoader``.

    Args:
        root_dir    : Path to the split directory (e.g. ``super_resolution/train``).
        hr_size     : Target HR spatial size (default 256).
        lr_size     : Target LR spatial size (default 64).
        batch_size  : Mini-batch size (default 16).
        num_workers : Number of data-loading workers (default 2).
        shuffle     : Whether to shuffle.  Defaults to ``True`` for train,
                      ``False`` for val.
        split       : ``"train"`` or ``"val"`` — only used for the
                      shuffle default.

    Returns:
        A ready-to-iterate ``DataLoader``.
    """
    if shuffle is None:
        shuffle = (split == "train")

    dataset = SuperResolutionDataset(
        root_dir=root_dir,
        hr_size=hr_size,
        lr_size=lr_size,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )
