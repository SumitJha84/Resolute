"""
utils.py — Shared Training Utilities
=======================================
Common helpers used by both ``train_cloudremoval.py`` and ``train_sr.py``:

    • YAML config loading
    • Tensor denormalization ([-1,1] → [0,1])
    • PSNR / SSIM / LPIPS metrics
    • Checkpoint save / cleanup with named-checkpoint support
    • TensorBoard & wandb image-grid helpers
    • Reproducibility seeding
"""

import os
import math
import random
import shutil
import logging
from typing import Any, Dict, Optional

import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid

logger = logging.getLogger(__name__)


# =============================================================================
# Config
# =============================================================================
def load_config(path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file and return it as a nested dict.

    Args:
        path : Absolute or relative path to the YAML file.

    Returns:
        Configuration dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    logger.info("Loaded config from: %s", path)
    return cfg


# =============================================================================
# Reproducibility
# =============================================================================
def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info("Random seed set to %d", seed)


# =============================================================================
# Tensor Helpers
# =============================================================================
def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """
    Convert a tensor from [-1, 1] → [0, 1] for metric computation and
    TensorBoard visualisation.

    Args:
        tensor : Float tensor in [-1, 1].

    Returns:
        Float tensor clamped to [0, 1].
    """
    return torch.clamp((tensor + 1.0) / 2.0, 0.0, 1.0)


# =============================================================================
# Metrics
# =============================================================================
def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) in dB.

    Both inputs must be in [0, 1] (use ``denormalize`` first).
    Returns average PSNR across the batch.

    Args:
        pred   : Predicted tensor (B, C, H, W) in [0, 1].
        target : Ground-truth tensor (B, C, H, W) in [0, 1].

    Returns:
        Scalar PSNR value (float, dB).
    """
    mse = F.mse_loss(pred, target, reduction="mean").item()
    if mse < 1e-10:
        return 100.0  # Effectively perfect reconstruction.
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_kernel_1d(size: int, sigma: float) -> torch.Tensor:
    """Create a 1D Gaussian kernel."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _create_ssim_window(window_size: int, channels: int) -> torch.Tensor:
    """Create a 2D Gaussian window for SSIM, expanded for ``channels``."""
    kernel_1d = _gaussian_kernel_1d(window_size, sigma=1.5)
    kernel_2d = kernel_1d.unsqueeze(1) * kernel_1d.unsqueeze(0)  # outer product
    window = kernel_2d.unsqueeze(0).unsqueeze(0)                 # (1, 1, W, W)
    return window.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
) -> float:
    """
    Compute Structural Similarity Index (SSIM).

    Both inputs must be in [0, 1] (use ``denormalize`` first).
    Returns average SSIM across the batch.

    Args:
        pred        : Predicted tensor (B, C, H, W) in [0, 1].
        target      : Ground-truth tensor (B, C, H, W) in [0, 1].
        window_size : Side-length of the Gaussian window (default 11).

    Returns:
        Scalar SSIM value (float, in [0, 1]).
    """
    C1 = 0.01 ** 2  # Stability constant (L=1 for [0,1] images).
    C2 = 0.03 ** 2

    channels = pred.size(1)
    window = _create_ssim_window(window_size, channels).to(pred.device, pred.dtype)
    pad = window_size // 2

    mu_pred = F.conv2d(pred, window, padding=pad, groups=channels)
    mu_target = F.conv2d(target, window, padding=pad, groups=channels)

    mu_pred_sq = mu_pred ** 2
    mu_target_sq = mu_target ** 2
    mu_cross = mu_pred * mu_target

    sigma_pred_sq = F.conv2d(pred ** 2, window, padding=pad, groups=channels) - mu_pred_sq
    sigma_target_sq = F.conv2d(target ** 2, window, padding=pad, groups=channels) - mu_target_sq
    sigma_cross = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu_cross

    numerator = (2 * mu_cross + C1) * (2 * sigma_cross + C2)
    denominator = (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)

    ssim_map = numerator / denominator
    return ssim_map.mean().item()


def compute_lpips(
    pred: torch.Tensor,
    target: torch.Tensor,
    lpips_fn,
) -> float:
    """
    Compute LPIPS (Learned Perceptual Image Patch Similarity).

    Both inputs must be in **[-1, 1]** (LPIPS expects this natively,
    so pass tensors directly — do NOT denormalize).

    Args:
        pred     : Predicted tensor (B, C, H, W) in [-1, 1].
        target   : Ground-truth tensor (B, C, H, W) in [-1, 1].
        lpips_fn : Pre-initialized ``lpips.LPIPS`` network.

    Returns:
        Scalar LPIPS distance (float, lower is better).
    """
    return lpips_fn(pred, target).mean().item()


# =============================================================================
# Scheduler Factory
# =============================================================================
def build_scheduler(
    optimizer: torch.optim.Optimizer,
    sched_cfg: Dict[str, Any],
    num_epochs: int,
) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Create an LR scheduler from config.

    Supports ``CosineAnnealingLR`` and ``StepLR``.

    Args:
        optimizer  : The optimizer to schedule.
        sched_cfg  : Dict with ``type`` key and type-specific params.
        num_epochs : Total training epochs (used as T_max for cosine).

    Returns:
        A PyTorch LR scheduler instance.
    """
    sched_type = sched_cfg.get("type", "CosineAnnealingLR")

    if sched_type == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=sched_cfg.get("T_max", num_epochs),
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )
    elif sched_type == "StepLR":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=sched_cfg["step_size"],
            gamma=sched_cfg["gamma"],
        )
    else:
        raise ValueError(f"Unsupported scheduler type: {sched_type}")


# =============================================================================
# Checkpointing
# =============================================================================
def save_checkpoint(
    state: Dict[str, Any],
    filepath: str,
) -> None:
    """
    Save a training checkpoint to disk. Creates parent directories if needed.

    Args:
        state    : Dictionary containing epoch, model/optim state_dicts, metrics.
        filepath : Target .pth file path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)
    logger.info("Checkpoint saved → %s", filepath)


def save_named_checkpoint(
    state: Dict[str, Any],
    save_dir: str,
    prefix: str,
    epoch: int,
    val_psnr: float,
) -> None:
    """
    Save a checkpoint with the naming convention:
        ``<prefix>_epoch_<NNN>_psnr_<XX.XX>.pth``

    Also copies the file to ``latest.pth`` in the same directory.

    Args:
        state    : Checkpoint dict.
        save_dir : Target directory.
        prefix   : e.g. "cloudremoval" or "sr".
        epoch    : Current epoch number.
        val_psnr : Validation PSNR for filename.
    """
    filename = f"{prefix}_epoch_{epoch:03d}_psnr_{val_psnr:.2f}.pth"
    filepath = os.path.join(save_dir, filename)
    save_checkpoint(state, filepath)

    # Also save as latest.pth (overwrite).
    latest = os.path.join(save_dir, "latest.pth")
    shutil.copy2(filepath, latest)
    logger.info("Copied → latest.pth")


def cleanup_checkpoints(save_dir: str, keep_last: int = 3) -> None:
    """
    Remove old periodic checkpoints, keeping only the *keep_last* most recent.
    Files named ``best_psnr.pth``, ``latest.pth`` are never deleted.

    Args:
        save_dir  : Directory containing checkpoint files.
        keep_last : Number of recent checkpoints to retain.
    """
    if not os.path.isdir(save_dir):
        return

    protected = {"best_psnr.pth", "latest.pth"}
    ckpts = sorted(
        [f for f in os.listdir(save_dir)
         if f.endswith(".pth") and f not in protected],
    )

    for old in ckpts[:-keep_last]:
        path = os.path.join(save_dir, old)
        os.remove(path)
        logger.info("Removed old checkpoint: %s", path)


# =============================================================================
# TensorBoard Helpers
# =============================================================================
def make_image_grid(
    tensors: torch.Tensor,
    nrow: int = 4,
) -> torch.Tensor:
    """
    Create a denormalized image grid suitable for ``SummaryWriter.add_image``.

    Args:
        tensors : Batch of tensors in [-1, 1], shape (B, C, H, W).
        nrow    : Number of images per row in the grid.

    Returns:
        Single (C, H_grid, W_grid) tensor in [0, 1].
    """
    return make_grid(denormalize(tensors), nrow=nrow, normalize=False)


def make_comparison_grid(
    *tensor_groups: torch.Tensor,
    nrow: int = 4,
) -> torch.Tensor:
    """
    Create a side-by-side comparison grid: Input | Prediction | Ground Truth.

    Interleaves images from each group so row order is:
        img1_input, img1_pred, img1_gt, img2_input, img2_pred, img2_gt, ...

    All tensors must be in [-1, 1] and have the same batch size.

    Args:
        *tensor_groups : Variable number of tensors (B, C, H, W) in [-1, 1].
        nrow           : Number of columns (should = len(tensor_groups)).

    Returns:
        Single (C, H_grid, W_grid) tensor in [0, 1].
    """
    n_groups = len(tensor_groups)
    batch_size = tensor_groups[0].size(0)

    # Interleave: [A0, B0, C0, A1, B1, C1, ...]
    interleaved = []
    for i in range(batch_size):
        for group in tensor_groups:
            interleaved.append(denormalize(group[i]))

    return make_grid(interleaved, nrow=n_groups, normalize=False)


# =============================================================================
# wandb Helpers
# =============================================================================
def init_wandb(
    cfg: Dict[str, Any],
    project_default: str,
    debug: bool = False,
) -> bool:
    """
    Initialize Weights & Biases if enabled in config.

    Returns True if wandb was successfully initialized, False otherwise.
    wandb is automatically disabled in debug mode.

    Args:
        cfg             : Full config dict (expects ``wandb`` section).
        project_default : Default project name if not set in config.
        debug           : If True, skip wandb initialization.

    Returns:
        bool — whether wandb is active.
    """
    wandb_cfg = cfg.get("wandb", {})
    enabled = wandb_cfg.get("enabled", False) and not debug

    if not enabled:
        logger.info("wandb disabled%s", " (debug mode)" if debug else "")
        return False

    try:
        import wandb
        wandb.init(
            project=wandb_cfg.get("project", project_default),
            entity=wandb_cfg.get("entity", None),
            config=cfg,
        )
        logger.info("wandb initialized: project=%s", wandb.run.project)
        return True
    except Exception as e:
        logger.warning("wandb init failed: %s — continuing without wandb", e)
        return False


def log_wandb_scalars(metrics: Dict[str, float], step: int) -> None:
    """Log scalar metrics to wandb if it's active."""
    try:
        import wandb
        if wandb.run is not None:
            wandb.log(metrics, step=step)
    except Exception:
        pass


def log_wandb_images(
    images_dict: Dict[str, torch.Tensor],
    step: int,
) -> None:
    """
    Log image grids to wandb.

    Args:
        images_dict : {caption: tensor_in_[0,1]} pairs.
        step        : Current step/epoch.
    """
    try:
        import wandb
        if wandb.run is not None:
            wandb_images = {}
            for caption, img_tensor in images_dict.items():
                # Convert (C, H, W) → (H, W, C) numpy for wandb.
                img_np = img_tensor.cpu().permute(1, 2, 0).numpy()
                wandb_images[caption] = wandb.Image(img_np, caption=caption)
            wandb.log(wandb_images, step=step)
    except Exception:
        pass


# =============================================================================
# VGG Perceptual Loss (for SRGAN)
# =============================================================================
class VGGPerceptualLoss(nn.Module):
    """
    Perceptual loss using a frozen pre-trained VGG19 network.

    Extracts feature maps from an intermediate VGG layer and computes
    MSE between the feature representations of predicted and target
    images.  This encourages perceptually realistic textures rather
    than pixel-perfect reconstruction.

    The default feature layer is ``relu5_4`` (index 36 in
    ``vgg19.features``), following the SRGAN paper.

    Input tensors should be in **[-1, 1]** (the project normalization).
    They are internally denormalized to [0, 1] and then re-normalized
    with ImageNet mean/std before being passed through VGG.

    Args:
        layer_idx : Index into ``vgg19.features`` to extract from
                    (default 36 = relu5_4).
    """

    # ImageNet normalisation (applied after denorm to [0, 1]).
    _MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    _STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __init__(self, layer_idx: int = 36) -> None:
        super().__init__()

        from torchvision.models import vgg19, VGG19_Weights

        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg.features.children())[:layer_idx])

        # Freeze all VGG parameters.
        for param in self.features.parameters():
            param.requires_grad = False

        self.criterion = nn.MSELoss()

    def _normalize_imagenet(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize a [0, 1] tensor with ImageNet mean/std."""
        mean = self._MEAN.to(x.device, x.dtype)
        std = self._STD.to(x.device, x.dtype)
        return (x - mean) / std

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute perceptual loss.

        Args:
            pred   : Generated image (B, 3, H, W) in [-1, 1].
            target : Ground-truth image (B, 3, H, W) in [-1, 1].

        Returns:
            Scalar MSE loss between VGG feature maps.
        """
        pred_vgg = self._normalize_imagenet(denormalize(pred))
        target_vgg = self._normalize_imagenet(denormalize(target))

        pred_features = self.features(pred_vgg)
        target_features = self.features(target_vgg)

        return self.criterion(pred_features, target_features)
