"""
main.py — FastAPI Application for Satellite Image Enhancement
==============================================================
Exposes the ImageEnhancementPipeline (cloud removal → super-resolution)
as a REST API so that the Node.js backend and other services can submit
satellite image files and receive enhanced outputs.

Endpoints
---------
GET  /health
    Lightweight liveness probe for load balancers / Kubernetes probes.
    Returns {"status": "ok", "device": "<cpu|cuda>"}.

POST /process-image
    Accepts a multipart file upload (field name: ``file``).
    Runs the full cloud-removal → super-resolution pipeline.
    Saves the result as a PNG in the ``outputs/`` directory.
    Returns {"status": "success", "output_path": "outputs/enhanced_<uuid>.png"}.

Running Locally
---------------
    # From the ml-service directory, with the .venv activated:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Environment Variables
---------------------
    OUTPUT_DIR   Override the default output directory (default: outputs/).
"""

import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

# Pipeline import — must be resolvable at runtime.
from inference.pipeline import ImageEnhancementPipeline  # type: ignore[import-untyped]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------
# Allow override via environment variable (useful for Docker / cloud deployments).
_OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(Path(__file__).parent / "outputs")))

# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------
# We store the pipeline instance on the app's ``state`` attribute so it is
# accessible from request handlers without using globals.
_pipeline: ImageEnhancementPipeline | None = None


# ---------------------------------------------------------------------------
# Lifespan handler — load models once at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.

    Runs *once* when the server starts (before accepting requests) and once
    when it shuts down.  This is the recommended way to handle startup /
    shutdown logic in modern FastAPI (replaces the deprecated @app.on_event).

    Startup:
        - Create the output directory.
        - Instantiate ImageEnhancementPipeline (loads model weights).

    Shutdown:
        - Log that the service is stopping (models are garbage-collected).
    """
    global _pipeline

    # ── Startup ──────────────────────────────────────────────────────────
    logger.info("Server starting up …")

    # Ensure the output directory exists.
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", _OUTPUT_DIR.resolve())

    # Load both GAN generators.  This may take several seconds on the first
    # request if the checkpoint files are large (≈ 650 MB for cloud removal).
    logger.info("Loading ImageEnhancementPipeline …")
    try:
        _pipeline = ImageEnhancementPipeline()
        logger.info("Pipeline ready on device: %s", _pipeline.device)
    except FileNotFoundError as exc:
        # Surface the missing-checkpoint error clearly so it doesn't silently
        # fail inside the first request.
        logger.critical("Could not load pipeline: %s", exc)
        raise RuntimeError(str(exc)) from exc

    yield  # ← Server is now live and accepting requests.

    # ── Shutdown ─────────────────────────────────────────────────────────
    logger.info("Server shutting down — releasing resources.")
    _pipeline = None


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Resolute Satellite ML API",
    description=(
        "Cloud removal and super-resolution pipeline for Sentinel-2 imagery. "
        "Built with PyTorch (Pix2Pix + SRGAN) and served via FastAPI."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ===========================================================================
# Endpoints
# ===========================================================================

# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------
@app.get(
    "/health",
    summary="Health check",
    description=(
        "Lightweight liveness probe.  Returns HTTP 200 when the service is "
        "running and the pipeline is loaded."
    ),
    tags=["Monitoring"],
)
def health_check() -> JSONResponse:
    """
    Return the service health status.

    Response body::

        {
            "status": "ok" | "degraded",
            "pipeline_loaded": true | false,
            "device": "cuda" | "cpu"
        }

    HTTP 503 is returned if the pipeline failed to load (e.g., missing
    checkpoint files), allowing orchestration systems to retry / alert.
    """
    if _pipeline is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "degraded",
                "pipeline_loaded": False,
                "device": "unknown",
                "detail": (
                    "The enhancement pipeline is not loaded.  "
                    "Check the server logs for startup errors."
                ),
            },
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ok",
            "pipeline_loaded": True,
            "device": str(_pipeline.device),
        },
    )


# ---------------------------------------------------------------------------
# POST /process-image
# ---------------------------------------------------------------------------
@app.post(
    "/process-image",
    summary="Enhance a satellite image",
    description=(
        "Upload a cloudy Sentinel-2 image (JPEG / PNG / TIFF).  "
        "The pipeline removes clouds and then up-scales the result 4× using "
        "the trained SRGAN.  The enhanced PNG is saved to the outputs/ folder "
        "and its path is returned in the JSON response."
    ),
    tags=["Inference"],
    responses={
        200: {"description": "Image processed successfully."},
        400: {"description": "Invalid or unreadable image file."},
        503: {"description": "Pipeline not loaded (server startup error)."},
        500: {"description": "Internal inference error (e.g. CUDA OOM)."},
    },
)
async def process_image(
    file: UploadFile = File(
        ...,
        description="Satellite image to enhance (JPEG, PNG, or TIFF).",
    ),
) -> JSONResponse:
    """
    End-to-end satellite image enhancement.

    Workflow:
        1. Read the uploaded file bytes.
        2. Validate the MIME type (must be an image/…).
        3. Pass the bytes to ``ImageEnhancementPipeline.process()``.
        4. Save the result as a UUID-named PNG inside ``outputs/``.
        5. Return the relative output path.

    Args:
        file : The multipart-uploaded image file (field name: ``file``).

    Returns:
        JSON body::

            {
                "status": "success",
                "output_path": "outputs/enhanced_<uuid>.png",
                "pipeline_device": "cuda" | "cpu"
            }

    Raises:
        HTTP 503 : If the pipeline was not initialised at startup.
        HTTP 400 : If the uploaded file is not a recognisable image.
        HTTP 500 : On unexpected inference errors (logged server-side).
    """
    # ── Guard: pipeline must be available ────────────────────────────────
    if _pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The image enhancement pipeline has not been loaded.  "
                "Please check server startup logs."
            ),
        )

    # ── Validate content type ────────────────────────────────────────────
    # The content_type may be None if the client omits the header, so we
    # fall back to an empty string and check liberally.
    content_type: str = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported content type '{content_type}'.  "
                "Please upload a JPEG, PNG, or TIFF image."
            ),
        )

    # ── Read file bytes ──────────────────────────────────────────────────
    try:
        image_bytes = await file.read()
    except Exception as exc:
        logger.exception("Failed to read uploaded file: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read the uploaded file: {exc}",
        ) from exc
    finally:
        await file.close()

    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    logger.info(
        "Received '%s' (%d bytes) for processing.",
        file.filename or "unknown",
        len(image_bytes),
    )

    # ── Run pipeline ─────────────────────────────────────────────────────
    try:
        result_pil = _pipeline.process(image_bytes)

    except ValueError as exc:
        # Raised by the pipeline when image decoding fails.
        logger.warning("Invalid image data from client: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        # Includes CUDA OOM (caught inside the pipeline) and other inference
        # errors.  Log the full traceback server-side; return a sanitised
        # message to the client.
        logger.exception("Inference failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "An error occurred during image processing.  "
                "Please check server logs for details.  "
                f"Hint: {exc}"
            ),
        ) from exc

    # ── Save result ───────────────────────────────────────────────────────
    output_filename = f"enhanced_{uuid.uuid4().hex}.png"
    output_path = _OUTPUT_DIR / output_filename

    try:
        result_pil.save(output_path, format="PNG", optimize=True)
    except Exception as exc:
        logger.exception("Failed to save output image: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not save the output image: {exc}",
        ) from exc

    # Return a *relative* path so the response is portable across deployments.
    relative_path = f"outputs/{output_filename}"
    logger.info("Saved enhanced image to: %s", output_path)

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "success",
            "output_path": relative_path,
            "pipeline_device": str(_pipeline.device),
        },
    )


# ---------------------------------------------------------------------------
# Legacy root — kept for quick browser checks
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root() -> JSONResponse:
    """Redirect hint for the API root."""
    return JSONResponse(
        content={
            "message": "Resolute Satellite ML API is running.",
            "docs": "/docs",
            "health": "/health",
        }
    )