/**
 * controllers/imageController.js
 * ===============================
 * Express controller for the `POST /api/enhance` route.
 *
 * Workflow:
 *   1. Read the file metadata multer attached to `req.file`.
 *   2. Forward the file to the Python ML service via `mlService.enhanceImage()`.
 *   3. Return the public URL to the enhanced output image.
 *   4. **Always** delete the temporary upload (success or failure) to prevent
 *      disk exhaustion.
 *
 * Exports:
 *   enhance(req, res)  — async Express request handler.
 */

const fs   = require("fs");
const path = require("path");
const mlService = require("../services/mlService");

// ── Configuration ───────────────────────────────────────────────────────────
const PORT     = process.env.PORT || 3000;
const HOST     = process.env.HOST || "localhost";
const PROTOCOL = process.env.PROTOCOL || "http";

/**
 * Delete a file from disk, logging but swallowing any error
 * (the file might already have been removed).
 *
 * @param {string} filePath  Absolute path to the file to remove.
 */
function _cleanupTempFile(filePath) {
  fs.unlink(filePath, (err) => {
    if (err && err.code !== "ENOENT") {
      console.error(`[cleanup] Failed to delete temp file ${filePath}:`, err.message);
    }
  });
}

/**
 * POST /api/enhance
 *
 * Accepts a satellite image upload (handled by the uploadValidator
 * middleware), forwards it to the Python GAN pipeline, and returns the
 * URL of the enhanced output image.
 *
 * Success response (200):
 *   {
 *     "status":     "success",
 *     "result_url": "http://localhost:3000/outputs/enhanced_<uuid>.png",
 *     "output_path": "outputs/enhanced_<uuid>.png",
 *     "device":     "cuda"
 *   }
 *
 * Error responses:
 *   400  — missing or invalid file (handled by uploadValidator)
 *   502  — ML service is unreachable or returned an error
 *   504  — ML service timed out
 *   500  — unexpected server-side error
 */
async function enhance(req, res) {
  const tempFilePath = req.file?.path;

  try {
    // ── Guard: file should have been attached by multer ────────────────
    if (!req.file) {
      return res.status(400).json({
        status:  "error",
        message: "No file received. Ensure the form field is named \"image\".",
      });
    }

    console.log(
      `[enhance] Processing "${req.file.originalname}" ` +
      `(${(req.file.size / 1024).toFixed(1)} KB) → ML service …`,
    );

    // ── Forward to Python ML service ──────────────────────────────────
    const mlResponse = await mlService.enhanceImage(tempFilePath);

    // The ML service returns: { status, output_path, pipeline_device }
    const outputPath = mlResponse.output_path;       // e.g. "outputs/enhanced_abc123.png"
    const device     = mlResponse.pipeline_device;   // e.g. "cuda" | "cpu"

    if (!outputPath) {
      return res.status(502).json({
        status:  "error",
        message: "ML service returned an unexpected response (missing output_path).",
        detail:  mlResponse,
      });
    }

    // Build the public URL the frontend can use to fetch the image.
    // The outputs/ directory is expected to be served as static files
    // by the ML service (or proxied through Node).
    const resultUrl = `${PROTOCOL}://${HOST}:${PORT}/${outputPath}`;

    console.log(`[enhance] Success → ${resultUrl}`);

    return res.status(200).json({
      status:      "success",
      result_url:  resultUrl,
      output_path: outputPath,
      device:      device || "unknown",
    });

  } catch (err) {
    console.error("[enhance] Pipeline error:", err.message);

    // ── Classify the error for the correct HTTP status ───────────────
    const message = err.message || "Unknown error during image enhancement.";

    // Timeout → 504 Gateway Timeout
    if (message.includes("timed out")) {
      return res.status(504).json({
        status:  "error",
        message: "ML service timed out. The model may be overloaded.",
      });
    }

    // Connection refused / unreachable → 502 Bad Gateway
    if (message.includes("unreachable") || message.includes("ECONNREFUSED")) {
      return res.status(502).json({
        status:  "error",
        message: "ML service is not available. Ensure the FastAPI server is running.",
      });
    }

    // ML service returned an HTTP error → 502 Bad Gateway
    if (message.includes("ML service returned HTTP")) {
      return res.status(502).json({
        status:  "error",
        message,
      });
    }

    // Catch-all → 500 Internal Server Error
    return res.status(500).json({
      status:  "error",
      message: "An unexpected error occurred during image processing.",
      detail:  message,
    });

  } finally {
    // ── Cleanup: always delete the temp upload ──────────────────────
    if (tempFilePath) {
      _cleanupTempFile(tempFilePath);
    }
  }
}

module.exports = { enhance };
