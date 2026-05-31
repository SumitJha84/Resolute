/**
 * middlewares/uploadValidator.js
 * ==============================
 * Multer-based file upload middleware for satellite image ingestion.
 *
 * Responsibilities:
 *   1. Disk storage  — saves uploads to `UPLOAD_DIR` (default: ./uploads/)
 *      with collision-safe filenames: `<timestamp>-<uuid>-<originalname>`.
 *   2. File filter   — rejects anything that isn't a recognised image MIME
 *      type (JPEG, PNG, TIFF).
 *   3. Size limit    — caps uploads at 20 MB to protect memory and bandwidth.
 *
 * Exports:
 *   uploadSingle(fieldName)  — returns a middleware that accepts a single file
 *                              on the given form field (e.g. "image").
 */

const path   = require("path");
const crypto = require("crypto");
const multer = require("multer");

// ── Configuration ───────────────────────────────────────────────────────────
const UPLOAD_DIR   = process.env.UPLOAD_DIR || path.join(__dirname, "..", "uploads");
const MAX_FILE_MB  = 20;
const MAX_FILE_SIZE = MAX_FILE_MB * 1024 * 1024; // 20 MB in bytes

// Allowed extensions (lowercase, with leading dot).
const ALLOWED_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".tif", ".tiff"]);

// Allowed MIME types — kept in sync with extensions.
const ALLOWED_MIMES = new Set([
  "image/png",
  "image/jpeg",
  "image/tiff",
]);

// ── Storage engine ──────────────────────────────────────────────────────────
const storage = multer.diskStorage({
  /**
   * Place all uploads in the configured upload directory.
   * The directory is expected to exist (created by app.js at startup).
   */
  destination(_req, _file, cb) {
    cb(null, UPLOAD_DIR);
  },

  /**
   * Generate a unique, collision-safe filename:
   *   <unix-ms>-<8-hex-chars>-<sanitised-original-name>
   *
   * Example:  1710345600000-a3f7c1b2-sentinel2_delhi.tif
   */
  filename(_req, file, cb) {
    const timestamp = Date.now();
    const uniqueId  = crypto.randomBytes(4).toString("hex"); // 8 hex chars
    const safeName  = file.originalname.replace(/\s+/g, "_");
    cb(null, `${timestamp}-${uniqueId}-${safeName}`);
  },
});

// ── File filter ─────────────────────────────────────────────────────────────
/**
 * Reject files whose extension or MIME type is not in the allow-list.
 * We check BOTH to guard against spoofed Content-Type headers where the
 * extension doesn't match, and vice-versa.
 */
function fileFilter(_req, file, cb) {
  const ext  = path.extname(file.originalname).toLowerCase();
  const mime = (file.mimetype || "").toLowerCase();

  if (!ALLOWED_EXTENSIONS.has(ext)) {
    return cb(
      new multer.MulterError(
        "LIMIT_UNEXPECTED_FILE",
        `Unsupported file extension "${ext}".  Allowed: ${[...ALLOWED_EXTENSIONS].join(", ")}`
      )
    );
  }

  if (!ALLOWED_MIMES.has(mime)) {
    return cb(
      new multer.MulterError(
        "LIMIT_UNEXPECTED_FILE",
        `Unsupported MIME type "${mime}".  Allowed: ${[...ALLOWED_MIMES].join(", ")}`
      )
    );
  }

  // File is valid — accept it.
  cb(null, true);
}

// ── Multer instance ─────────────────────────────────────────────────────────
const upload = multer({
  storage,
  fileFilter,
  limits: {
    fileSize: MAX_FILE_SIZE,
  },
});

// ── Exported helper ─────────────────────────────────────────────────────────
/**
 * Returns an Express middleware that accepts a **single** file upload on the
 * specified form field.  Multer errors (size limit, wrong type) are caught
 * and forwarded as a structured JSON 400 response.
 *
 * Usage:
 *   const { uploadSingle } = require("../middlewares/uploadValidator");
 *   router.post("/enhance", uploadSingle("image"), controller.enhance);
 *
 * @param {string} fieldName  The multipart form-data field name (e.g. "image").
 */
function uploadSingle(fieldName) {
  return (req, res, next) => {
    const mw = upload.single(fieldName);

    mw(req, res, (err) => {
      if (err instanceof multer.MulterError) {
        // ── Multer-specific error (size, field, type) ────────────────
        const messages = {
          LIMIT_FILE_SIZE:      `File exceeds the ${MAX_FILE_MB} MB size limit.`,
          LIMIT_UNEXPECTED_FILE: err.field || "Unexpected or unsupported file.",
        };

        return res.status(400).json({
          status:  "error",
          message: messages[err.code] || err.message,
          code:    err.code,
        });
      }

      if (err) {
        // ── Generic / unknown upload error ───────────────────────────
        return res.status(500).json({
          status:  "error",
          message: "An unexpected error occurred during file upload.",
        });
      }

      // No file was attached at all.
      if (!req.file) {
        return res.status(400).json({
          status:  "error",
          message: `Missing required file field: "${fieldName}".`,
        });
      }

      // Upload accepted — continue to the controller.
      next();
    });
  };
}

module.exports = { uploadSingle };
