/**
 * app.js — Express Application Entry Point
 * ==========================================
 * Main entry point for the Resolute Node.js backend.
 *
 * Responsibilities:
 *   1. Load environment variables from .env via dotenv.
 *   2. Configure CORS for the React frontend.
 *   3. Serve the outputs/ directory as static files so result_url links work.
 *   4. Mount the /api routes (image enhancement pipeline).
 *   5. Provide a GET /health liveness probe.
 *   6. Start the Express server on PORT (default 3000).
 *
 * Usage:
 *   npm run dev    # Development (nodemon auto-restart)
 *   npm start      # Production
 */

// ── Load .env BEFORE anything else reads process.env ────────────────────────
require("dotenv").config();

const path    = require("path");
const fs      = require("fs");
const express = require("express");
const cors    = require("cors");

// ── Configuration ───────────────────────────────────────────────────────────
const PORT       = parseInt(process.env.PORT, 10) || 3000;
const UPLOAD_DIR = process.env.UPLOAD_DIR || "./uploads";
const OUTPUT_DIR = process.env.OUTPUT_DIR || path.join(__dirname, "..", "ml-service", "outputs");

// ── Ensure required directories exist ───────────────────────────────────────
[UPLOAD_DIR, OUTPUT_DIR].forEach((dir) => {
  const abs = path.resolve(dir);
  if (!fs.existsSync(abs)) {
    fs.mkdirSync(abs, { recursive: true });
    console.log(`[startup] Created directory: ${abs}`);
  }
});

// ── Express app ─────────────────────────────────────────────────────────────
const app = express();

// ── Middlewares ──────────────────────────────────────────────────────────────
// Allow cross-origin requests from the React frontend (localhost:5173, etc.)
app.use(cors());

// Parse JSON request bodies (for any future non-multipart endpoints).
app.use(express.json());

// Parse URL-encoded bodies (for form submissions).
app.use(express.urlencoded({ extended: true }));

// ── Static file serving ─────────────────────────────────────────────────────
// Serve the outputs/ directory so the client can fetch enhanced images via
// the result_url returned by POST /api/enhance.
//   e.g. GET http://localhost:3000/outputs/enhanced_abc123.png
app.use("/outputs", express.static(path.resolve(OUTPUT_DIR)));

// ── Routes ──────────────────────────────────────────────────────────────────
const imageRoutes = require("./routes/imageRoutes");
app.use("/api", imageRoutes);

// ── Health check ────────────────────────────────────────────────────────────
app.get("/health", (_req, res) => {
  res.status(200).json({
    status:  "ok",
    service: "resolute-backend-node",
    uptime:  Math.floor(process.uptime()),
    ml_service_url: process.env.ML_SERVICE_URL || "http://localhost:8000",
  });
});

// ── Root ────────────────────────────────────────────────────────────────────
app.get("/", (_req, res) => {
  res.json({
    message: "Resolute Backend API is running.",
    docs: {
      health:  "GET  /health",
      enhance: "POST /api/enhance  (multipart, field: 'image')",
      output:  "GET  /outputs/<filename>",
    },
  });
});

// ── Global error handler ────────────────────────────────────────────────────
// Catches any unhandled errors thrown by middlewares or route handlers.
// eslint-disable-next-line no-unused-vars
app.use((err, _req, res, _next) => {
  console.error("[error]", err.stack || err.message || err);
  res.status(err.status || 500).json({
    status:  "error",
    message: err.message || "Internal server error.",
  });
});

// ── Start server ────────────────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log("──────────────────────────────────────────────────");
  console.log(`  🚀  Resolute Backend running on http://localhost:${PORT}`);
  console.log(`  📂  Uploads  → ${path.resolve(UPLOAD_DIR)}`);
  console.log(`  📂  Outputs  → ${path.resolve(OUTPUT_DIR)}`);
  console.log(`  🤖  ML API   → ${process.env.ML_SERVICE_URL || "http://localhost:8000"}`);
  console.log("──────────────────────────────────────────────────");
});

module.exports = app;
