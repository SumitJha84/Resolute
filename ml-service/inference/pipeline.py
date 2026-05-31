"""
inference/pipeline.py — Production Inference Pipeline
=======================================================
Chains two trained GAN generators into a single end-to-end pipeline:

    1. Cloud Removal  (U-Net Generator)   — Sentinel-2 256×256 RGB patch
       Input:  (1, 3, 256, 256) cloudy image   in [-1, 1]
       Output: (1, 3, 256, 256) cloud-free image in [-1, 1]

    2. Super-Resolution (SRResNet Generator) — 4× upscaling
       Input:  (1, 3, 64, 64)  (the cloud-free output downsampled to LR size)
       Output: (1, 3, 256, 256) super-resolved patch in [-1, 1]

Design Notes:
    - Both models are loaded from `best_psnr.pth` checkpoints stored under
      `models_checkpoints/cloud_removal/` and `models_checkpoints/super_resolution/`.
    - Both generators are kept in eval() mode with gradient computation disabled
      to minimise memory usage and maximise throughput.
    - The SR model expects a 64×64 LR input (4× → 256×256 output).  The cloud-
      removal output (256×256) is therefore bilinearly downsampled to 64×64
      before being fed into the SR generator.
    - CUDA OOM is caught explicitly and the caller receives a clear RuntimeError.
"""

import io
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------------------------
# Model imports — these come from the sibling ``models`` package.
# ---------------------------------------------------------------------------
from models.cloud_removal import Generator as CloudRemovalGenerator
from models.super_resolution import Generator as SRGenerator

# ---------------------------------------------------------------------------
# Absolute project root for locating checkpoints.
# ---------------------------------------------------------------------------
_ML_SERVICE_ROOT = Path(__file__).resolve().parent.parent          # …/ml-service/
_REPO_ROOT = _ML_SERVICE_ROOT.parent                               # …/Resolute/

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Checkpoint locations (relative to repo root)
# ---------------------------------------------------------------------------
_CR_CHECKPOINT = (
    _REPO_ROOT / "models_checkpoints" / "cloud_removal" / "best_psnr.pth"
)
_SR_CHECKPOINT = (
    _REPO_ROOT / "models_checkpoints" / "super_resolution" / "best_psnr.pth"
)

# ---------------------------------------------------------------------------
# Image preprocessing / postprocessing helpers
# ---------------------------------------------------------------------------
# The training pipeline normalised images to [-1, 1] using mean=0.5, std=0.5.
_NORMALISE = transforms.Compose([
    transforms.ToTensor(),                             # [0, 255] → [0.0, 1.0]
    transforms.Normalize(mean=[0.5, 0.5, 0.5],        # [0.0, 1.0] → [-1.0, 1.0]
                         std=[0.5, 0.5, 0.5]),
])

# Cloud-removal model: fixed 256×256 input.
_CR_INPUT_SIZE = 256

# Super-resolution model: expects 64×64 LR input (4× → 256×256).
_SR_LR_SIZE = 64


def _bytes_to_tensor(image_bytes: bytes, device: torch.device) -> torch.Tensor:
    """
    Decode raw image bytes into a normalised PyTorch tensor.

    Steps:
        1. Open with PIL (handles JPEG, PNG, TIFF, …).
        2. Convert to RGB (handles grayscale / RGBA inputs gracefully).
        3. Resize to 256×256 with bilinear antialiasing.
        4. Normalise to [-1, 1].
        5. Add batch dimension → (1, 3, 256, 256).
        6. Move to the target device.

    Args:
        image_bytes : Raw bytes of the uploaded image file.
        device      : The torch.device to place the tensor on.

    Returns:
        Tensor of shape (1, 3, 256, 256) in [-1, 1] on the given device.

    Raises:
        ValueError  : If the bytes cannot be decoded as a valid image.
    """
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(
            f"Could not decode image bytes as a valid RGB image: {exc}"
        ) from exc

    # Resize to cloud-removal input resolution if necessary.
    if pil_img.size != (_CR_INPUT_SIZE, _CR_INPUT_SIZE):
        pil_img = pil_img.resize(
            (_CR_INPUT_SIZE, _CR_INPUT_SIZE),
            resample=Image.Resampling.BICUBIC,
        )

    tensor = _NORMALISE(pil_img)          # (3, 256, 256)  in [-1, 1]
    return tensor.unsqueeze(0).to(device) # (1, 3, 256, 256)


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Convert a model-output tensor back to a PIL Image, handling all the
    post-processing steps that prevent the "black square" problem.

    Supports tensors in either [-1, 1] or [0, 1] range (auto-detected).

    Args:
        tensor : Shape (1, 3, H, W) or (3, H, W) on any device.

    Returns:
        PIL.Image.Image in RGB mode, uint8 [0, 255].
    """

    # ── Step 1: Detach from computation graph & move to CPU ──────────────
    # .detach() breaks the link to the autograd graph so .numpy() won't
    # fail or silently return a zeroed buffer.  .cpu() moves the data
    # from GPU → system RAM where NumPy/PIL can access it.
    tensor = tensor.detach().cpu()

    # ── Step 2: Squeeze out the batch dimension ──────────────────────────
    # Model output is (1, 3, H, W).  We need (3, H, W) for permutation.
    # squeeze(0) removes dim-0 only if its size is 1, safe for unbatched.
    tensor = tensor.squeeze(0)          # (3, H, W)

    # ── Step 3: Denormalise ──────────────────────────────────────────────
    # Both our generators end with nn.Tanh(), so output ∈ [-1, 1].
    # However, we make this robust: if the tensor's minimum value is
    # negative, we treat it as [-1, 1]; otherwise as [0, 1].
    #
    #   [-1, 1] → [0, 1]:  x_01 = (x + 1) / 2
    #   [0,  1] → [0, 1]:  no-op
    t_min = tensor.min().item()
    if t_min < 0.0:
        # Tensor is in [-1, 1]  (Tanh output)
        # Math:  -1 → (-1+1)/2 = 0.0   |   0 → (0+1)/2 = 0.5   |   1 → (1+1)/2 = 1.0
        tensor = (tensor + 1.0) / 2.0
    # else: tensor is already in [0, 1] — no rescaling needed.

    # ── Step 4: Scale from [0, 1] float → [0, 255] float ────────────────
    # Multiply by 255 to map the normalised range to the full 8-bit range.
    #   0.0 → 0.0   |   0.5 → 127.5   |   1.0 → 255.0
    tensor = tensor * 255.0

    # ── Step 5: Transpose from CHW → HWC ────────────────────────────────
    # PyTorch tensors are Channel-first: (3, H, W)
    # PIL / OpenCV / NumPy images are Channel-last: (H, W, 3)
    # .permute(1, 2, 0) swaps dims:  C,H,W → H,W,C
    np_img = tensor.permute(1, 2, 0).numpy()    # (H, W, 3), float32

    # ── Step 6: Clip & cast to uint8 ─────────────────────────────────────
    # np.clip guarantees [0, 255] — prevents overflow/underflow artefacts
    # that would wrap values >255 back to 0 (causing dark patches).
    # np.round before clip ensures 254.6 → 255, not 254.
    np_img = np.clip(np.round(np_img), 0.0, 255.0).astype(np.uint8)

    # ── Step 7: Wrap in PIL Image ────────────────────────────────────────
    return Image.fromarray(np_img, mode="RGB")


def _load_generator(model: torch.nn.Module,
                    checkpoint_path: Path,
                    device: torch.device) -> torch.nn.Module:
    """
    Load a checkpoint into a generator model, handling both raw state-dict
    saves and wrapped checkpoint dicts (e.g. {"generator": state_dict, …}).

    Args:
        model           : Instantiated (uninitialised) generator.
        checkpoint_path : Absolute path to the `.pth` file.
        device          : Device to map tensors to.

    Returns:
        The model with loaded weights, in eval() mode.

    Raises:
        FileNotFoundError : If the checkpoint file does not exist.
        RuntimeError      : If the state dict cannot be loaded into the model.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at: {checkpoint_path}\n"
            "Ensure training has completed and the file exists."
        )

    logger.info("Loading checkpoint: %s", checkpoint_path)
    # Use weights_only=True (safer, faster) when supported (PyTorch ≥ 2.0).
    try:
        raw = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        # Older PyTorch versions don't support weights_only.
        raw = torch.load(checkpoint_path, map_location=device)

    # The checkpoint may be a bare state dict or a dict with metadata.
    if isinstance(raw, dict):
        state_dict = (
            raw.get("model_state")         # training checkpoints use "model_state"
            or raw.get("generator")
            or raw.get("model_state_dict")
            or raw.get("state_dict")
            or raw                         # assume the whole dict IS the state dict
        )
    else:
        state_dict = raw

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    logger.info("Model loaded and set to eval() on %s.", device)
    return model


# ===========================================================================
# Main Pipeline Class
# ===========================================================================
class ImageEnhancementPipeline:
    """
    End-to-end Sentinel-2 image enhancement pipeline.

    Stage 1 — Cloud Removal
        A U-Net (Pix2Pix) Generator removes clouds from the input 256×256
        RGB patch, producing a cloud-free 256×256 image in [-1, 1].

    Stage 2 — Super-Resolution
        The cloud-free output is downsampled to 64×64 (the LR input size for
        the SR model) and then passed through an SRResNet Generator which
        upscales it 4× back to 256×256 with enhanced detail.

    Attributes:
        device (torch.device) : The device used for all inference.

    Usage::

        pipeline = ImageEnhancementPipeline()
        with open("cloudy.tif", "rb") as f:
            result_pil = pipeline.process(f.read())
        result_pil.save("enhanced.png")
    """

    def __init__(self) -> None:
        # ── Device selection ─────────────────────────────────────────────
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("ImageEnhancementPipeline initialising on device: %s", self.device)

        # ── Cloud Removal Generator (U-Net) ──────────────────────────────
        _cr_model = CloudRemovalGenerator(
            in_channels=3,
            out_channels=3,
            ngf=64,
        )
        self._cloud_removal = _load_generator(
            _cr_model, _CR_CHECKPOINT, self.device
        )

        # ── Super-Resolution Generator (SRResNet) ────────────────────────
        _sr_model = SRGenerator(
            in_channels=3,
            out_channels=3,
            num_residual_blocks=16,
            ngf=64,
            upscale_factor=4,
        )
        self._super_resolution = _load_generator(
            _sr_model, _SR_CHECKPOINT, self.device
        )

        logger.info("ImageEnhancementPipeline ready.")

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------
    def process(self, image_bytes: bytes) -> Image.Image:
        """
        Run the full cloud-removal → super-resolution pipeline on an image.
        """
        # ── Step 1: Decode & preprocess ──────────────────────────────────
        input_tensor = _bytes_to_tensor(image_bytes, self.device)

        try:
            with torch.no_grad():
                # --- DIAGNOSTIC 1: Check Input Tensor ---
                logger.info(f"INPUT TENSOR - Min: {input_tensor.min().item():.3f}, Max: {input_tensor.max().item():.3f}, Mean: {input_tensor.mean().item():.3f}")

                # ── Step 2: Cloud Removal ─────────────────────────────
                cloud_free = self._cloud_removal(input_tensor)

                # --- DIAGNOSTIC 2: Check Cloud Removal Output ---
                logger.info(f"CR OUTPUT TENSOR - Min: {cloud_free.min().item():.3f}, Max: {cloud_free.max().item():.3f}, Mean: {cloud_free.mean().item():.3f}")

                # ── Step 3: Downsample to LR for SR model ────────────
                lr_tensor = F.interpolate(
                    cloud_free,
                    size=(_SR_LR_SIZE, _SR_LR_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )

                # ── Step 4: Super-Resolution ──────────────────────────
                sr_output = self._super_resolution(lr_tensor)

                # --- DIAGNOSTIC 3: Check Super-Resolution Output ---
                logger.info(f"SR OUTPUT TENSOR - Min: {sr_output.min().item():.3f}, Max: {sr_output.max().item():.3f}, Mean: {sr_output.mean().item():.3f}")

        except torch.cuda.OutOfMemoryError as oom_exc:
            torch.cuda.empty_cache()
            raise RuntimeError(
                "CUDA out-of-memory error during inference.  "
                "Try reducing the input image size or freeing GPU resources."
            ) from oom_exc
        except Exception as exc:
            raise RuntimeError(
                f"Inference failed during pipeline execution: {exc}"
            ) from exc

        # ── Step 5: Denormalise & convert to PIL ─────────────────────────
        result_pil = _tensor_to_pil(sr_output)
        return result_pil