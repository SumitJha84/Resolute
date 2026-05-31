"""
cloud_dataset.py — Cloud Removal Dataset (Pix2Pix)
====================================================
PyTorch Dataset that parses the Phase 2 metadata CSV to yield
temporally paired (cloudy → clear) Sentinel-2 image tensors.

CSV Schema (metadata.csv):
    id | tile_id | date | filename | path | source | cloud_pct |
    cloud_mask_path | paired_id | notes
    ──────────────────────────────────────────────────────────────
    • Cloudy rows have a `paired_id` that references the `id` of
      their clear ground-truth counterpart.
    • The `path` column stores split-relative paths, e.g.
      "train/cloudy/Urban001_20230715_RGB_35.png".

Usage:
    >>> from data_loaders.cloud_dataset import CloudRemovalDataset, get_dataloader
    >>> ds = CloudRemovalDataset(
    ...     metadata_csv="../dataset/cloud_removal/metadata.csv",
    ...     dataset_root="../dataset/cloud_removal",
    ...     split="train",
    ...     patch_size=256,
    ... )
    >>> sample = ds[0]
    >>> sample["cloudy"].shape   # torch.Size([3, 256, 256])
    >>> sample["clear"].shape    # torch.Size([3, 256, 256])
"""

import os
import logging
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# ── Module logger ────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)


# =============================================================================
# Dataset
# =============================================================================
class CloudRemovalDataset(Dataset):
    """
    Loads paired (cloudy, clear) RGB images for Pix2Pix training.

    Pairing logic:
        1. Filter the metadata CSV to rows whose ``path`` starts with the
           requested *split* (``"train"`` or ``"val"``).
        2. Identify **cloudy** rows (``notes`` contains ``"Cloudy"``).
        3. For each cloudy row, look up its clear partner by matching
           ``paired_id`` → ``id`` in the full dataframe.
        4. Resolve both paths against *dataset_root* and verify they exist.

    Args:
        metadata_csv : Absolute or relative path to ``metadata.csv``.
        dataset_root : Root directory of the cloud-removal dataset
                       (contains ``train/`` and ``val/`` sub-dirs).
        split        : ``"train"`` or ``"val"``.
        patch_size   : Target spatial size; images are resized to
                       (patch_size × patch_size).
    """

    def __init__(
        self,
        metadata_csv: str,
        dataset_root: str,
        split: str = "train",
        patch_size: int = 256,
    ) -> None:
        super().__init__()

        # ── Validate arguments ───────────────────────────────────────────
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got '{split}'")

        if not os.path.isfile(metadata_csv):
            raise FileNotFoundError(
                f"Metadata CSV not found: {metadata_csv}"
            )

        self.dataset_root = os.path.abspath(dataset_root)
        self.patch_size = patch_size

        # ── Read and filter metadata ─────────────────────────────────────
        df = pd.read_csv(metadata_csv)

        # Keep only rows belonging to the requested split.
        df_split = df[df["path"].str.startswith(f"{split}/")].copy()

        # Build an id → row lookup for the entire CSV so we can resolve
        # paired_id references that might point to any row.
        id_lookup: Dict[int, pd.Series] = {
            int(row["id"]): row for _, row in df.iterrows()
        }

        # ── Build (cloudy_path, clear_path) pairs ────────────────────────
        self.pairs = []
        skipped = 0

        for _, row in df_split.iterrows():
            # Only process cloudy inputs (not the clear ground-truth rows).
            notes = str(row.get("notes", ""))
            if "Cloudy" not in notes:
                continue

            # Resolve paired clear row via paired_id → id.
            paired_id = row.get("paired_id")
            if pd.isna(paired_id):
                skipped += 1
                continue

            clear_row = id_lookup.get(int(paired_id))
            if clear_row is None:
                skipped += 1
                logger.warning(
                    "Cloudy row id=%s references paired_id=%s which does "
                    "not exist in the CSV — skipping.",
                    row["id"], paired_id,
                )
                continue

            # Build absolute paths.
            cloudy_path = os.path.join(self.dataset_root, str(row["path"]))
            clear_path = os.path.join(self.dataset_root, str(clear_row["path"]))

            # Ensure both files actually exist on disk.
            if not os.path.isfile(cloudy_path):
                skipped += 1
                logger.warning("Cloudy image missing: %s", cloudy_path)
                continue
            if not os.path.isfile(clear_path):
                skipped += 1
                logger.warning("Clear image missing: %s", clear_path)
                continue

            self.pairs.append((cloudy_path, clear_path))

        logger.info(
            "[CloudRemovalDataset] split=%s | pairs=%d | skipped=%d",
            split, len(self.pairs), skipped,
        )

        if len(self.pairs) == 0:
            raise RuntimeError(
                f"No valid pairs found for split='{split}'. "
                f"Check that metadata_csv and dataset_root are correct."
            )

    # --------------------------------------------------------------------- #
    # Standard Dataset interface
    # --------------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cloudy_path, clear_path = self.pairs[idx]

        # Load images with OpenCV (BGR → RGB).
        cloudy_bgr = cv2.imread(cloudy_path, cv2.IMREAD_COLOR)
        clear_bgr = cv2.imread(clear_path, cv2.IMREAD_COLOR)

        if cloudy_bgr is None:
            raise IOError(f"Failed to read cloudy image: {cloudy_path}")
        if clear_bgr is None:
            raise IOError(f"Failed to read clear image: {clear_path}")

        cloudy_rgb = cv2.cvtColor(cloudy_bgr, cv2.COLOR_BGR2RGB)
        clear_rgb = cv2.cvtColor(clear_bgr, cv2.COLOR_BGR2RGB)

        # Resize to the configured patch size.
        cloudy_rgb = cv2.resize(
            cloudy_rgb,
            (self.patch_size, self.patch_size),
            interpolation=cv2.INTER_AREA,
        )
        clear_rgb = cv2.resize(
            clear_rgb,
            (self.patch_size, self.patch_size),
            interpolation=cv2.INTER_AREA,
        )

        # Normalize to [-1, 1]:  (pixel / 127.5) - 1.0
        cloudy_tensor = self._to_tensor(cloudy_rgb)
        clear_tensor = self._to_tensor(clear_rgb)

        return {"cloudy": cloudy_tensor, "clear": clear_tensor}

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
    metadata_csv: str,
    dataset_root: str,
    split: str = "train",
    patch_size: int = 256,
    batch_size: int = 16,
    num_workers: int = 2,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    """
    Convenience wrapper that creates a ``CloudRemovalDataset`` and wraps it
    in a ``DataLoader``.

    Args:
        metadata_csv : Path to ``metadata.csv``.
        dataset_root : Root directory of the cloud-removal dataset.
        split        : ``"train"`` or ``"val"``.
        patch_size   : Spatial size of each image (default 256).
        batch_size   : Mini-batch size (default 16).
        num_workers  : Number of data-loading workers (default 2).
        shuffle      : Whether to shuffle.  Defaults to ``True`` for train,
                       ``False`` for val.

    Returns:
        A ready-to-iterate ``DataLoader``.
    """
    if shuffle is None:
        shuffle = (split == "train")

    dataset = CloudRemovalDataset(
        metadata_csv=metadata_csv,
        dataset_root=dataset_root,
        split=split,
        patch_size=patch_size,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )
