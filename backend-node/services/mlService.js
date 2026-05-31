/**
 * services/mlService.js
 * =====================
 * Forwards an uploaded satellite image to the Python FastAPI ML service
 * for GAN-based cloud removal and super-resolution inference.
 *
 * Exports:
 *   enhanceImage(filePath)  — streams the file to the ML service and
 *                             returns the parsed JSON response.
 */

const fs       = require("fs");
const path     = require("path");
const axios    = require("axios");
const FormData = require("form-data");

// ── Configuration ───────────────────────────────────────────────────────────
const ML_BASE_URL = process.env.ML_SERVICE_URL || "http://localhost:8000";
const ML_ENDPOINT = "/process-image";

// GAN inference on a single image can take 10-60 s depending on hardware.
// Set a generous timeout so slow GPUs don't get cut off prematurely.
const REQUEST_TIMEOUT_MS = 120_000; // 2 minutes

/**
 * Stream the uploaded image to the Python ML service for enhancement.
 *
 * @param {string} filePath  Absolute path to the temporary file saved by multer.
 * @returns {Promise<Object>} The JSON body returned by the ML service, e.g.:
 *   { status: "success", output_path: "outputs/enhanced_<uuid>.png", pipeline_device: "cuda" }
 *
 * @throws {Error} A descriptive error wrapping any Axios / network failure:
 *   - ECONNREFUSED  → ML service is not running
 *   - ETIMEDOUT     → inference exceeded the timeout
 *   - 4xx / 5xx     → the ML service rejected or failed the request
 */
async function enhanceImage(filePath) {
  // ── Build multipart/form-data payload ───────────────────────────────────
  const form = new FormData();
  const filename = path.basename(filePath);

  form.append("file", fs.createReadStream(filePath), {
    filename,
    contentType: _mimeFromExt(path.extname(filename)),
  });

  // ── Send to ML service ──────────────────────────────────────────────────
  try {
    const response = await axios.post(
      `${ML_BASE_URL}${ML_ENDPOINT}`,
      form,
      {
        headers:  form.getHeaders(),
        timeout:  REQUEST_TIMEOUT_MS,
        // Expect JSON back — axios will auto-parse.
        responseType: "json",
        // Follow up to 3 redirects (unlikely, but safe).
        maxRedirects: 3,
      },
    );

    return response.data;

  } catch (err) {
    // ── Classify the failure for the caller ──────────────────────────────
    if (err.code === "ECONNREFUSED") {
      throw new Error(
        `ML service is unreachable at ${ML_BASE_URL}.  ` +
        "Ensure the FastAPI server is running (uvicorn main:app)."
      );
    }

    if (err.code === "ECONNABORTED" || err.code === "ETIMEDOUT") {
      throw new Error(
        `ML service inference timed out after ${REQUEST_TIMEOUT_MS / 1000}s.  ` +
        "The model may be under heavy load or the GPU is too slow for this image."
      );
    }

    // Axios received a response but the status code was 4xx / 5xx.
    if (err.response) {
      const status = err.response.status;
      const detail = err.response.data?.detail || JSON.stringify(err.response.data);
      throw new Error(
        `ML service returned HTTP ${status}: ${detail}`
      );
    }

    // Catch-all for other network / parsing errors.
    throw new Error(`ML service request failed: ${err.message}`);
  }
}

// ── Helpers ─────────────────────────────────────────────────────────────────

/**
 * Map a file extension to the corresponding MIME type.
 * Falls back to "application/octet-stream" for unknown extensions.
 *
 * @param {string} ext  Extension including the dot, e.g. ".tif".
 * @returns {string}    MIME type string.
 */
function _mimeFromExt(ext) {
  const map = {
    ".png":  "image/png",
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif":  "image/tiff",
    ".tiff": "image/tiff",
  };
  return map[ext.toLowerCase()] || "application/octet-stream";
}

module.exports = { enhanceImage };
