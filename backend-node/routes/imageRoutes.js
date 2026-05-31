/**
 * routes/imageRoutes.js
 * =====================
 * Express router for the image enhancement API.
 *
 * Routes:
 *   POST /api/enhance
 *     - Accepts a single satellite image via multipart/form-data (field: "image").
 *     - The uploadValidator middleware validates file type, extension, and size
 *       BEFORE the request reaches the controller.
 *     - On success the controller forwards the image to the Python ML service
 *       and returns the enhanced output path.
 */

const express = require("express");
const { uploadSingle }  = require("../middlewares/uploadValidator");
const imageController    = require("../controllers/imageController");

const router = express.Router();

// ── POST /api/enhance ───────────────────────────────────────────────────────
// 1. uploadSingle("image")  — multer intercepts the multipart request,
//    validates the file, and saves it to disk.  On failure a 400 JSON
//    error is returned before the controller is ever invoked.
// 2. imageController.enhance — reads req.file, calls the ML service,
//    and sends back the JSON response.
router.post(
  "/enhance",
  uploadSingle("image"),
  imageController.enhance,
);

module.exports = router;
