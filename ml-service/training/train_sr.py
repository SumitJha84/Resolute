"""
train_sr.py — SRGAN / SRResNet Super-Resolution Training Loop
================================================================
Supports two training modes (set via ``training.mode`` in the YAML config):

    **baseline** — Content-loss-only SRResNet (L1 or MSE).
    **gan**      — Full SRGAN (adversarial + content + perceptual).

Metrics:
    PSNR, SSIM, LPIPS (AlexNet backbone)

Logging:
    TensorBoard + wandb (if enabled in config)

Usage:
    # Full SRGAN training
    python -m training.train_sr --config configs/sr.yaml

    # Quick sanity check (1 epoch, 4 samples, verbose)
    python -m training.train_sr --config configs/sr.yaml \\
        --debug --max_samples 4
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

from data_loaders.sr_dataset import get_dataloader
from models.super_resolution import Generator, Discriminator, init_weights
from training.utils import (
    load_config, set_seed, denormalize,
    compute_psnr, compute_ssim, compute_lpips,
    build_scheduler,
    save_checkpoint, save_named_checkpoint, cleanup_checkpoints,
    make_image_grid, make_comparison_grid,
    init_wandb, log_wandb_scalars, log_wandb_images,
    VGGPerceptualLoss,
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
        description="Train SRGAN / SRResNet Super-Resolution",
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
# Baseline training step (content loss only)
# =============================================================================
def train_step_baseline(
    lr_img: torch.Tensor,
    hr_img: torch.Tensor,
    gen: nn.Module,
    opt_g: torch.optim.Optimizer,
    criterion_content: nn.Module,
    device: torch.device,
):
    """
    SRResNet baseline: single forward pass with pixel-wise content loss.

    Returns:
        dict with 'loss_g'.
    """
    lr_img = lr_img.to(device)
    hr_img = hr_img.to(device)

    sr_img = gen(lr_img)
    loss = criterion_content(sr_img, hr_img)

    opt_g.zero_grad()
    loss.backward()
    opt_g.step()

    return {"loss_g": loss.item()}


# =============================================================================
# GAN training step (adversarial + content + perceptual)
# =============================================================================
def train_step_gan(
    lr_img: torch.Tensor,
    hr_img: torch.Tensor,
    gen: nn.Module,
    disc: nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    criterion_content: nn.Module,
    criterion_adv: nn.Module,
    criterion_perceptual: nn.Module,
    lambda_content: float,
    lambda_adv: float,
    lambda_perceptual: float,
    device: torch.device,
):
    """
    Full SRGAN training step: update Discriminator, then Generator.

    Returns:
        dict with loss_d, loss_g, loss_g_content, loss_g_adv, loss_g_perceptual.
    """
    lr_img = lr_img.to(device)    # (B, 3, 64, 64)
    hr_img = hr_img.to(device)    # (B, 3, 256, 256)

    sr_img = gen(lr_img)          # (B, 3, 256, 256)

    # ── Discriminator update ─────────────────────────────────────────────
    opt_d.zero_grad()

    pred_real = disc(hr_img)
    loss_d_real = criterion_adv(pred_real, torch.ones_like(pred_real))

    pred_fake = disc(sr_img.detach())
    loss_d_fake = criterion_adv(pred_fake, torch.zeros_like(pred_fake))

    loss_d = 0.5 * (loss_d_real + loss_d_fake)
    loss_d.backward()
    opt_d.step()

    # ── Generator update ─────────────────────────────────────────────────
    opt_g.zero_grad()

    pred_fake_g = disc(sr_img)
    loss_g_adv = criterion_adv(pred_fake_g, torch.ones_like(pred_fake_g))
    loss_g_content = criterion_content(sr_img, hr_img)
    loss_g_perceptual = criterion_perceptual(sr_img, hr_img)

    loss_g = (
        lambda_content * loss_g_content
        + lambda_adv * loss_g_adv
        + lambda_perceptual * loss_g_perceptual
    )
    loss_g.backward()
    opt_g.step()

    return {
        "loss_d": loss_d.item(),
        "loss_g": loss_g.item(),
        "loss_g_content": loss_g_content.item(),
        "loss_g_adv": loss_g_adv.item(),
        "loss_g_perceptual": loss_g_perceptual.item(),
    }


# =============================================================================
# Validation loop (one epoch)
# =============================================================================
@torch.no_grad()
def validate(gen, val_loader, device, lpips_fn):
    """
    Compute PSNR / SSIM / LPIPS on the validation set.

    Returns:
        (avg_psnr, avg_ssim, avg_lpips)
    """
    gen.eval()
    psnr_sum, ssim_sum, lpips_sum, count = 0.0, 0.0, 0.0, 0

    for batch in val_loader:
        lr_img = batch["lr"].to(device)
        hr_img = batch["hr"].to(device)

        sr_img = gen(lr_img)

        pred_01 = denormalize(sr_img)
        target_01 = denormalize(hr_img)

        psnr_sum += compute_psnr(pred_01, target_01)
        ssim_sum += compute_ssim(pred_01, target_01)
        lpips_sum += compute_lpips(sr_img, hr_img, lpips_fn)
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
    ckpt_cfg["save_dir"]  = resolve_path(config_dir, ckpt_cfg["save_dir"])
    log_cfg["log_dir"]    = resolve_path(config_dir, log_cfg["log_dir"])
    data_cfg["train_dir"] = resolve_path(config_dir, data_cfg["train_dir"])
    data_cfg["val_dir"]   = resolve_path(config_dir, data_cfg["val_dir"])
    logger.info("Checkpoint dir: %s", ckpt_cfg["save_dir"])
    logger.info("Log dir:        %s", log_cfg["log_dir"])

    # ── Training mode ────────────────────────────────────────────────────
    mode = train_cfg.get("mode", "baseline").lower()
    is_gan = (mode == "gan")
    logger.info("Training mode: %s", "SRGAN (adversarial)" if is_gan else "SRResNet (baseline)")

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
    use_wandb = init_wandb(cfg, "resolute-super-resolution", debug=args.debug)

    # ── Data Loaders ─────────────────────────────────────────────────────
    train_loader = get_dataloader(
        root_dir=data_cfg["train_dir"],
        hr_size=data_cfg["hr_size"],
        lr_size=data_cfg["lr_size"],
        batch_size=train_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
        split="train",
    )
    val_loader = get_dataloader(
        root_dir=data_cfg["val_dir"],
        hr_size=data_cfg["hr_size"],
        lr_size=data_cfg["lr_size"],
        batch_size=train_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
        split="val",
    )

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

    # ── Generator ────────────────────────────────────────────────────────
    gen = Generator(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["out_channels"],
        num_residual_blocks=model_cfg["num_residual_blocks"],
        ngf=model_cfg["ngf"],
        upscale_factor=model_cfg["upscale_factor"],
    ).to(device)
    init_weights(gen)
    logger.info("Generator params: %s", f"{sum(p.numel() for p in gen.parameters()):,}")

    # ── LPIPS metric ─────────────────────────────────────────────────────
    lpips_fn = lpips.LPIPS(net="alex").to(device)
    lpips_fn.eval()

    # ── Generator optimizer ──────────────────────────────────────────────
    lr_g = train_cfg.get("lr_g", train_cfg.get("learning_rate", 1e-4))
    opt_g = torch.optim.Adam(
        gen.parameters(),
        lr=lr_g,
        betas=(train_cfg["beta1"], train_cfg["beta2"]),
    )

    # ── Generator LR scheduler ──────────────────────────────────────────
    sched_cfg = train_cfg["scheduler"]
    sched_g = build_scheduler(opt_g, sched_cfg, num_epochs)

    # ── Content loss ─────────────────────────────────────────────────────
    loss_type = train_cfg.get("loss", "L1").upper()
    if loss_type == "L1":
        criterion_content = nn.L1Loss().to(device)
    elif loss_type == "MSE":
        criterion_content = nn.MSELoss().to(device)
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")
    logger.info("Content loss: %s", loss_type)

    # ── GAN-specific setup ───────────────────────────────────────────────
    disc = None
    opt_d = None
    sched_d = None
    criterion_adv = None
    criterion_perceptual = None
    lambda_content = 1.0
    lambda_adv = 0.0
    lambda_perceptual = 0.0

    if is_gan:
        disc = Discriminator(
            in_channels=model_cfg.get("in_channels", 3),
            ndf=model_cfg.get("ndf", 64),
        ).to(device)
        init_weights(disc)
        logger.info("Discriminator params: %s",
                     f"{sum(p.numel() for p in disc.parameters()):,}")

        lr_d = train_cfg.get("lr_d", 1e-4)
        opt_d = torch.optim.Adam(
            disc.parameters(),
            lr=lr_d,
            betas=(train_cfg["beta1"], train_cfg["beta2"]),
        )
        sched_d = build_scheduler(opt_d, sched_cfg, num_epochs)

        criterion_adv = nn.BCEWithLogitsLoss().to(device)
        criterion_perceptual = VGGPerceptualLoss().to(device)
        criterion_perceptual.eval()

        lambda_content = train_cfg.get("lambda_content", 1.0)
        lambda_adv = train_cfg.get("lambda_adversarial", 0.001)
        lambda_perceptual = train_cfg.get("lambda_perceptual", 0.006)
        logger.info(
            "Loss weights: content=%.4f  adv=%.4f  perceptual=%.4f",
            lambda_content, lambda_adv, lambda_perceptual,
        )

    # ── TensorBoard ───────────────────────────────────────────────────
    os.makedirs(log_cfg["log_dir"], exist_ok=True)
    writer = SummaryWriter(log_dir=log_cfg["log_dir"])

    # ── Checkpoint directory ───────────────────────────────────────────
    os.makedirs(ckpt_cfg["save_dir"], exist_ok=True)

    # ── Resume from Checkpoint ───────────────────────────────────────────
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

    # ── Training Loop ────────────────────────────────────────────────
    best_psnr = 0.0
    global_step = 0
    start_epoch = 1

    if resume_path is not None:
        if os.path.isfile(resume_path):
            logger.info("Loading checkpoint '%s'", resume_path)
            checkpoint = torch.load(resume_path, map_location=device, weights_only=False)

            gen.load_state_dict(checkpoint["model_state"])
            opt_g.load_state_dict(checkpoint["optim_state"])

            if is_gan and disc is not None and "discriminator_state" in checkpoint:
                disc.load_state_dict(checkpoint["discriminator_state"])
                opt_d.load_state_dict(checkpoint["optim_d_state"])

            start_epoch = checkpoint["epoch"] + 1
            best_psnr   = checkpoint.get("val_psnr", 0.0)
            logger.info(
                "Resumed from epoch %d | best_psnr=%.2f dB",
                start_epoch - 1, best_psnr,
            )
        else:
            logger.error(
                "Checkpoint not found at '%s' — starting from scratch.", resume_path
            )

    for epoch in range(start_epoch, num_epochs + 1):
        gen.train()
        if disc is not None:
            disc.train()
        epoch_start = time.time()

        epoch_metrics = {}
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader, 1):
            if is_gan:
                metrics = train_step_gan(
                    lr_img=batch["lr"], hr_img=batch["hr"],
                    gen=gen, disc=disc,
                    opt_g=opt_g, opt_d=opt_d,
                    criterion_content=criterion_content,
                    criterion_adv=criterion_adv,
                    criterion_perceptual=criterion_perceptual,
                    lambda_content=lambda_content,
                    lambda_adv=lambda_adv,
                    lambda_perceptual=lambda_perceptual,
                    device=device,
                )
            else:
                metrics = train_step_baseline(
                    lr_img=batch["lr"], hr_img=batch["hr"],
                    gen=gen, opt_g=opt_g,
                    criterion_content=criterion_content,
                    device=device,
                )

            for k, v in metrics.items():
                epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v
            num_batches += 1
            global_step += 1

            if global_step % log_cfg["log_every"] == 0:
                for k, v in metrics.items():
                    writer.add_scalar(f"train/{k}", v, global_step)
                if use_wandb:
                    log_wandb_scalars(
                        {f"train/{k}": v for k, v in metrics.items()},
                        step=global_step,
                    )

            if args.debug:
                parts = " | ".join(f"{k}={v:.6f}" for k, v in metrics.items())
                logger.debug(
                    "Epoch %d | Batch %d/%d | %s",
                    epoch, batch_idx, len(train_loader), parts,
                )

        # ── Epoch averages ───────────────────────────────────────────────
        avg = {k: v / max(num_batches, 1) for k, v in epoch_metrics.items()}

        # ── Step schedulers ──────────────────────────────────────────────
        sched_g.step()
        if sched_d is not None:
            sched_d.step()

        # ── Validation ───────────────────────────────────────────────────
        val_psnr, val_ssim, val_lpips = validate(gen, val_loader, device, lpips_fn)

        elapsed = time.time() - epoch_start
        metrics_str = " | ".join(f"{k}={v:.4f}" for k, v in avg.items())
        logger.info(
            "Epoch %d/%d [%.1fs] | %s | "
            "Val PSNR=%.2f dB  SSIM=%.4f  LPIPS=%.4f | LR_G=%.2e",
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
            wandb_m = {f"epoch/{k}": v for k, v in avg.items()}
            wandb_m.update({
                "epoch/val_PSNR": val_psnr,
                "epoch/val_SSIM": val_ssim,
                "epoch/val_LPIPS": val_lpips,
                "epoch/lr_G": sched_g.get_last_lr()[0],
            })
            log_wandb_scalars(wandb_m, step=epoch)

        # ── Visual comparison grid (OOM-safe) ────────────────────────────
        if epoch % log_cfg["sample_every"] == 0 or epoch == 1:
            try:
                gen.eval()
                with torch.no_grad():
                    sample = next(iter(val_loader))
                    s_lr = sample["lr"].to(device)[:4]
                    s_hr = sample["hr"].to(device)[:4]
                    s_sr = gen(s_lr)[:4]

                    # Upsample LR for visual comparison.
                    s_lr_up = nn.functional.interpolate(
                        s_lr, size=(data_cfg["hr_size"], data_cfg["hr_size"]),
                        mode="bicubic", align_corners=False,
                    )

                    # Side-by-side: LR↑ | SR | HR
                    comparison = make_comparison_grid(
                        s_lr_up, s_sr, s_hr, nrow=3,
                    )
                    writer.add_image("comparison/LR_SR_HR", comparison, epoch)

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
            "optim_state": opt_g.state_dict(),
            "val_psnr": val_psnr,
            "val_ssim": val_ssim,
            "val_lpips": val_lpips,
            "mode": mode,
        }
        if is_gan and disc is not None:
            ckpt_state["discriminator_state"] = disc.state_dict()
            ckpt_state["optim_d_state"] = opt_d.state_dict()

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
                prefix="sr",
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
