"""
train_cloudremoval.py — Pix2Pix Cloud Removal Training Loop
==============================================================
Trains a conditional GAN (Pix2Pix) to remove clouds from Sentinel-2
satellite imagery using paired (cloudy → clear) training data.

Usage:
    # Full training run
    python -m training.train_cloudremoval --config configs/cloudremoval.yaml

    # Quick sanity check (1 epoch, 4 samples, verbose)
    python -m training.train_cloudremoval --config configs/cloudremoval.yaml \\
        --debug --max_samples 4

Architecture:
    Generator     : U-Net encoder-decoder with skip connections
    Discriminator : 70×70 PatchGAN
    Loss_G        : λ_adv * BCE(D(fake), 1) + λ_L1 * L1(fake, target)
    Loss_D        : 0.5 * [BCE(D(real), 1) + BCE(D(fake), 0)]

Metrics:
    PSNR, SSIM, LPIPS (AlexNet backbone)

Logging:
    TensorBoard + wandb (if enabled in config)
"""

import argparse
import logging
import os
import sys
import time

import lpips
import torch
import torch.nn as nn
from torch.utils.data import Subset
from torch.utils.tensorboard import SummaryWriter

# ── Project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data_loaders.cloud_dataset import get_dataloader
from models.cloud_removal import Generator, Discriminator, init_weights
from training.utils import (
    load_config, set_seed, denormalize,
    compute_psnr, compute_ssim, compute_lpips,
    build_scheduler,
    save_checkpoint, save_named_checkpoint, cleanup_checkpoints,
    make_image_grid, make_comparison_grid,
    init_wandb, log_wandb_scalars, log_wandb_images,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Argument parser
# =============================================================================
def resolve_path(base_dir: str, path: str) -> str:
    """
    Resolve a path that may be relative to a base directory.
    Absolute paths are returned unchanged.
    """
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Pix2Pix Cloud Removal GAN",
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable debug mode: 1 epoch, verbose logging.",
    )
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Limit the dataset to N samples for quick sanity checks.",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to a checkpoint (.pth) to resume training from. "
             "If omitted, auto-resumes from latest.pth in the configured checkpoint dir.",
    )
    return parser.parse_args()


# =============================================================================
# Training step (one batch)
# =============================================================================
def train_step(
    cloudy: torch.Tensor,
    clear: torch.Tensor,
    gen: nn.Module,
    disc: nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    criterion_adv: nn.Module,
    criterion_l1: nn.Module,
    lambda_adv: float,
    lambda_l1: float,
    device: torch.device,
):
    """
    Execute one training step for both Generator and Discriminator.

    Returns:
        dict with loss_d, loss_g, loss_g_adv, loss_g_l1 (scalar floats).
    """
    cloudy = cloudy.to(device)   # (B, 3, 256, 256) — input condition
    clear = clear.to(device)     # (B, 3, 256, 256) — ground-truth target

    # ── Generate fake clear image ────────────────────────────────────────
    fake_clear = gen(cloudy)     # (B, 3, 256, 256) — generator output

    # =====================================================================
    # 1. Update Discriminator
    # =====================================================================
    opt_d.zero_grad()

    # Real pair: concat(cloudy, clear) → D should output ~1.
    real_pair = torch.cat([cloudy, clear], dim=1)    # (B, 6, 256, 256)
    pred_real = disc(real_pair)                       # (B, 1, 30, 30)
    label_real = torch.ones_like(pred_real)
    loss_d_real = criterion_adv(pred_real, label_real)

    # Fake pair: concat(cloudy, fake_clear.detach()) → D should output ~0.
    fake_pair = torch.cat([cloudy, fake_clear.detach()], dim=1)
    pred_fake = disc(fake_pair)
    label_fake = torch.zeros_like(pred_fake)
    loss_d_fake = criterion_adv(pred_fake, label_fake)

    loss_d = 0.5 * (loss_d_real + loss_d_fake)
    loss_d.backward()
    opt_d.step()

    # =====================================================================
    # 2. Update Generator
    # =====================================================================
    opt_g.zero_grad()

    # Adversarial loss — fool the discriminator.
    fake_pair_g = torch.cat([cloudy, fake_clear], dim=1)
    pred_fake_g = disc(fake_pair_g)
    loss_g_adv = criterion_adv(pred_fake_g, torch.ones_like(pred_fake_g))

    # L1 pixel-wise reconstruction loss.
    loss_g_l1 = criterion_l1(fake_clear, clear)

    # Combined generator loss.
    loss_g = lambda_adv * loss_g_adv + lambda_l1 * loss_g_l1
    loss_g.backward()
    opt_g.step()

    return {
        "loss_d": loss_d.item(),
        "loss_g": loss_g.item(),
        "loss_g_adv": loss_g_adv.item(),
        "loss_g_l1": loss_g_l1.item(),
    }


# =============================================================================
# Validation loop (one epoch)
# =============================================================================
@torch.no_grad()
def validate(
    gen: nn.Module,
    val_loader,
    device: torch.device,
    lpips_fn,
):
    """
    Run the generator on the validation set and compute PSNR / SSIM / LPIPS.

    Returns:
        (avg_psnr, avg_ssim, avg_lpips) — float averages.
    """
    gen.eval()
    psnr_sum, ssim_sum, lpips_sum, count = 0.0, 0.0, 0.0, 0

    for batch in val_loader:
        cloudy = batch["cloudy"].to(device)
        clear = batch["clear"].to(device)

        fake_clear = gen(cloudy)

        # Denormalize to [0, 1] for PSNR / SSIM.
        pred_01 = denormalize(fake_clear)
        target_01 = denormalize(clear)

        psnr_sum += compute_psnr(pred_01, target_01)
        ssim_sum += compute_ssim(pred_01, target_01)

        # LPIPS expects [-1, 1] — use raw tensors.
        lpips_sum += compute_lpips(fake_clear, clear, lpips_fn)
        count += 1

    gen.train()
    n = max(count, 1)
    return psnr_sum / n, ssim_sum / n, lpips_sum / n


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    args = parse_args()

    # ── Logging ──────────────────────────────────────────────────────────
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # ── Config ───────────────────────────────────────────────────────────
    # Config paths (e.g. ../dataset, ./logs) are written relative to the
    # ml-service/ directory — which is the PARENT of the configs/ folder.
    config_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.config)))
    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    ckpt_cfg = cfg["checkpointing"]
    log_cfg = cfg["logging"]

    # Resolve key paths relative to ml-service/ directory.
    ckpt_cfg["save_dir"]     = resolve_path(config_dir, ckpt_cfg["save_dir"])
    log_cfg["log_dir"]       = resolve_path(config_dir, log_cfg["log_dir"])
    data_cfg["dataset_root"] = resolve_path(config_dir, data_cfg["dataset_root"])
    data_cfg["metadata_csv"] = resolve_path(config_dir, data_cfg["metadata_csv"])
    logger.info("Checkpoint dir: %s", ckpt_cfg["save_dir"])
    logger.info("Log dir:        %s", log_cfg["log_dir"])

    # ── Reproducibility ──────────────────────────────────────────────────
    set_seed(cfg.get("seed", 42))

    # ── Device ───────────────────────────────────────────────────────────
    if cfg.get("device", "cuda") == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info("Device: %s", device)

    # ── Epochs ───────────────────────────────────────────────────────────
    num_epochs = 1 if args.debug else train_cfg["epochs"]

    # ── wandb ────────────────────────────────────────────────────────────
    use_wandb = init_wandb(cfg, "resolute-cloud-removal", debug=args.debug)

    # ── Data Loaders ─────────────────────────────────────────────────────
    train_loader = get_dataloader(
        metadata_csv=data_cfg["metadata_csv"],
        dataset_root=data_cfg["dataset_root"],
        split="train",
        patch_size=data_cfg["patch_size"],
        batch_size=train_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
    )
    val_loader = get_dataloader(
        metadata_csv=data_cfg["metadata_csv"],
        dataset_root=data_cfg["dataset_root"],
        split="val",
        patch_size=data_cfg["patch_size"],
        batch_size=train_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
    )

    # Optional: limit dataset size for sanity-checking.
    if args.max_samples is not None:
        n = min(args.max_samples, len(train_loader.dataset))
        train_loader = torch.utils.data.DataLoader(
            Subset(train_loader.dataset, range(n)),
            batch_size=train_cfg["batch_size"],
            shuffle=True, num_workers=0,
        )
        n_val = min(args.max_samples, len(val_loader.dataset))
        val_loader = torch.utils.data.DataLoader(
            Subset(val_loader.dataset, range(n_val)),
            batch_size=train_cfg["batch_size"],
            shuffle=False, num_workers=0,
        )
        logger.info("Dataset limited to %d train / %d val samples", n, n_val)

    # ── Models ───────────────────────────────────────────────────────────
    gen_cfg = model_cfg["generator"]
    disc_cfg = model_cfg["discriminator"]

    gen = Generator(
        in_channels=gen_cfg["in_channels"],
        out_channels=gen_cfg["out_channels"],
    ).to(device)
    init_weights(gen)

    disc = Discriminator(
        in_channels=disc_cfg["in_channels"],
    ).to(device)
    init_weights(disc)

    logger.info("Generator params:     %s", f"{sum(p.numel() for p in gen.parameters()):,}")
    logger.info("Discriminator params: %s", f"{sum(p.numel() for p in disc.parameters()):,}")

    # ── LPIPS metric ─────────────────────────────────────────────────────
    lpips_fn = lpips.LPIPS(net="alex").to(device)
    lpips_fn.eval()

    # ── Optimizers ───────────────────────────────────────────────────────
    opt_g = torch.optim.Adam(
        gen.parameters(),
        lr=train_cfg["lr_g"],
        betas=(train_cfg["beta1"], train_cfg["beta2"]),
    )
    opt_d = torch.optim.Adam(
        disc.parameters(),
        lr=train_cfg["lr_d"],
        betas=(train_cfg["beta1"], train_cfg["beta2"]),
    )

    # ── LR Schedulers ────────────────────────────────────────────────────
    sched_cfg = train_cfg["scheduler"]
    sched_g = build_scheduler(opt_g, sched_cfg, num_epochs)
    sched_d = build_scheduler(opt_d, sched_cfg, num_epochs)

    # ── Loss Functions ───────────────────────────────────────────────────
    criterion_adv = nn.BCEWithLogitsLoss().to(device)
    criterion_l1 = nn.L1Loss().to(device)

    lambda_adv = train_cfg["lambda_adv"]
    lambda_l1 = train_cfg["lambda_L1"]

    # ── TensorBoard ──────────────────────────────────────────────────────
    os.makedirs(log_cfg["log_dir"], exist_ok=True)
    writer = SummaryWriter(log_dir=log_cfg["log_dir"])

    # ── Checkpoint directory ─────────────────────────────────────────────
    os.makedirs(ckpt_cfg["save_dir"], exist_ok=True)

    # ── Resume from Checkpoint ───────────────────────────────────────────
    start_epoch = 1
    best_psnr = 0.0
    global_step = 0

    # Determine which checkpoint to load:
    #   1. Explicit --resume path (highest priority)
    #   2. Auto-detect: latest.pth inside the configured checkpoint directory
    #   3. No checkpoint found → start from scratch
    resume_path = args.resume
    if resume_path is None:
        auto_latest = os.path.join(ckpt_cfg["save_dir"], "latest.pth")
        if os.path.isfile(auto_latest):
            resume_path = auto_latest
            logger.info("Auto-detected checkpoint: %s", resume_path)
        else:
            logger.info("No checkpoint found in '%s' — starting from scratch.",
                        ckpt_cfg["save_dir"])

    if resume_path is not None:
        if os.path.isfile(resume_path):
            logger.info("Loading checkpoint '%s'", resume_path)
            checkpoint = torch.load(resume_path, map_location=device, weights_only=False)

            # Load states
            gen.load_state_dict(checkpoint["model_state"])
            disc.load_state_dict(checkpoint["discriminator_state"])
            opt_g.load_state_dict(checkpoint["optim_state"])
            opt_d.load_state_dict(checkpoint["optim_d_state"])

            # Resume tracking variables
            start_epoch = checkpoint["epoch"] + 1
            best_psnr = checkpoint.get("val_psnr", 0.0)
            logger.info(
                "Resumed from epoch %d | best_psnr=%.2f dB",
                start_epoch - 1, best_psnr,
            )
        else:
            logger.error(
                "Checkpoint not found at '%s' — starting from scratch.", resume_path
            )

    # ── Training Loop ────────────────────────────────────────────────────
    for epoch in range(start_epoch, num_epochs + 1):
        gen.train()
        disc.train()
        epoch_start = time.time()

        # Accumulators.
        epoch_metrics = {}
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader, 1):
            metrics = train_step(
                cloudy=batch["cloudy"],
                clear=batch["clear"],
                gen=gen, disc=disc,
                opt_g=opt_g, opt_d=opt_d,
                criterion_adv=criterion_adv,
                criterion_l1=criterion_l1,
                lambda_adv=lambda_adv,
                lambda_l1=lambda_l1,
                device=device,
            )

            for k, v in metrics.items():
                epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v
            num_batches += 1
            global_step += 1

            # Per-step TensorBoard scalars.
            if global_step % log_cfg["log_every"] == 0:
                for k, v in metrics.items():
                    writer.add_scalar(f"train/{k}", v, global_step)
                if use_wandb:
                    log_wandb_scalars(
                        {f"train/{k}": v for k, v in metrics.items()},
                        step=global_step,
                    )

            # Per-step console logging (debug).
            if args.debug:
                parts = " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
                logger.debug(
                    "Epoch %d | Batch %d/%d | %s",
                    epoch, batch_idx, len(train_loader), parts,
                )

        # ── Epoch averages ───────────────────────────────────────────────
        avg = {k: v / max(num_batches, 1) for k, v in epoch_metrics.items()}

        # ── Step LR schedulers ───────────────────────────────────────────
        sched_g.step()
        sched_d.step()

        # ── Validation ───────────────────────────────────────────────────
        val_psnr, val_ssim, val_lpips = validate(gen, val_loader, device, lpips_fn)

        elapsed = time.time() - epoch_start
        metrics_str = " | ".join(f"{k}={v:.4f}" for k, v in avg.items())
        logger.info(
            "Epoch %d/%d [%.1fs] | %s | "
            "Val PSNR=%.2f dB  SSIM=%.4f  LPIPS=%.4f | LR=%.2e",
            epoch, num_epochs, elapsed, metrics_str,
            val_psnr, val_ssim, val_lpips,
            sched_g.get_last_lr()[0],
        )

        # ── TensorBoard epoch scalars ────────────────────────────────────
        for k, v in avg.items():
            writer.add_scalar(f"epoch/{k}", v, epoch)
        writer.add_scalar("epoch/val_PSNR", val_psnr, epoch)
        writer.add_scalar("epoch/val_SSIM", val_ssim, epoch)
        writer.add_scalar("epoch/val_LPIPS", val_lpips, epoch)
        writer.add_scalar("epoch/lr_G", sched_g.get_last_lr()[0], epoch)

        if use_wandb:
            wandb_metrics = {f"epoch/{k}": v for k, v in avg.items()}
            wandb_metrics.update({
                "epoch/val_PSNR": val_psnr,
                "epoch/val_SSIM": val_ssim,
                "epoch/val_LPIPS": val_lpips,
                "epoch/lr_G": sched_g.get_last_lr()[0],
            })
            log_wandb_scalars(wandb_metrics, step=epoch)

        # ── Visual comparison grid (OOM-safe) ────────────────────────────
        if epoch % log_cfg["sample_every"] == 0 or epoch == 1:
            try:
                gen.eval()
                with torch.no_grad():
                    sample = next(iter(val_loader))
                    s_cloudy = sample["cloudy"].to(device)[:4]
                    s_clear = sample["clear"].to(device)[:4]
                    s_fake = gen(s_cloudy)[:4]

                    # Side-by-side: Input | Prediction | Ground Truth
                    comparison = make_comparison_grid(
                        s_cloudy, s_fake, s_clear, nrow=3,
                    )
                    writer.add_image("comparison/Input_Pred_GT", comparison, epoch)

                    if use_wandb:
                        log_wandb_images(
                            {"comparison": comparison},
                            step=epoch,
                        )
                gen.train()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.warning("OOM during image grid — skipping visual samples")
                    torch.cuda.empty_cache()
                else:
                    raise

        # ── Build checkpoint state ───────────────────────────────────────
        ckpt_state = {
            "epoch": epoch,
            "model_state": gen.state_dict(),
            "discriminator_state": disc.state_dict(),
            "optim_state": opt_g.state_dict(),
            "optim_d_state": opt_d.state_dict(),
            "val_psnr": val_psnr,
            "val_ssim": val_ssim,
            "val_lpips": val_lpips,
        }

        # ── Best PSNR checkpoint ─────────────────────────────────────────
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(
                ckpt_state,
                os.path.join(ckpt_cfg["save_dir"], "best_psnr.pth"),
            )

        # ── Periodic named checkpoint ────────────────────────────────────
        if epoch % ckpt_cfg["save_every"] == 0:
            save_named_checkpoint(
                ckpt_state,
                save_dir=ckpt_cfg["save_dir"],
                prefix="cloudremoval",
                epoch=epoch,
                val_psnr=val_psnr,
            )
            cleanup_checkpoints(ckpt_cfg["save_dir"], ckpt_cfg["keep_last"])

    # ── Cleanup ──────────────────────────────────────────────────────────
    writer.close()
    if use_wandb:
        import wandb
        wandb.finish()
    logger.info("Training complete. Best Val PSNR: %.2f dB", best_psnr)


if __name__ == "__main__":
    main()
