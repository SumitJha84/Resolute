import axios from "axios";

/* ═══════════════════════════════════════════════════════════════════════
   Resolute — API Service Layer
   ═══════════════════════════════════════════════════════════════════════
   Central HTTP client for all frontend ↔ Node backend communication.

   Architecture notes:
   ───────────────────
   • In development, Vite's proxy forwards /api/* to http://localhost:3000,
     so baseURL stays empty (relative paths). In production, set
     VITE_API_BASE_URL to point at the deployed Node backend.
   • The Node backend currently handles enhancement synchronously. The
     `pollResult` function is pre-built for the Phase 6 async migration
     where POST /api/enhance will return a job ID instead of blocking.
   • All public functions throw an `ApiError` with a user-friendly message
     so components can display it directly in a toast notification.
   ═════════════════════════════════════════════════════════════════════ */

// ── Constants ───────────────────────────────────────────────────────────
const REQUEST_TIMEOUT_MS = 5 * 60 * 1000; // 5 minutes — GAN inference is slow
const POLL_INTERVAL_MS   = 3000;           // 3 seconds between status polls
const MAX_POLL_ATTEMPTS  = 100;            // ~5 minutes of polling

// File constraints (must match backend/middlewares/uploadValidator.js)
export const ALLOWED_TYPES = ["image/png", "image/jpeg", "image/tiff"];
export const MAX_FILE_SIZE_MB = 20;
export const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;

// ── Custom Error Class ──────────────────────────────────────────────────
export class ApiError extends Error {
  /**
   * @param {string}  userMessage  — Clean, displayable message for toasts.
   * @param {number}  statusCode   — HTTP status (0 if network-level failure).
   * @param {object}  [raw]        — Original error / response for debugging.
   */
  constructor(userMessage, statusCode = 0, raw = null) {
    super(userMessage);
    this.name       = "ApiError";
    this.statusCode = statusCode;
    this.raw        = raw;
  }
}

// ── Axios Instance ──────────────────────────────────────────────────────
const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "",
  timeout: REQUEST_TIMEOUT_MS,
  headers: { Accept: "application/json" },
});

// ── Response Interceptor — centralised error formatting ─────────────────
api.interceptors.response.use(
  (response) => response,
  (error) => {
    throw _formatError(error);
  }
);

/**
 * Transform raw Axios errors into user-friendly ApiError instances.
 * Maps every failure scenario the backend can produce (400, 502, 504, 500)
 * plus network-level failures (timeout, offline, CORS) into clean messages.
 */
function _formatError(error) {
  // ── Request was cancelled by the caller ──
  if (axios.isCancel(error)) {
    return new ApiError("Request was cancelled.", 0, error);
  }

  // ── No response received (network / timeout / CORS) ──
  if (!error.response) {
    if (error.code === "ECONNABORTED") {
      return new ApiError(
        "The request timed out. The ML pipeline may be overloaded — please try again.",
        408,
        error
      );
    }
    return new ApiError(
      "Unable to reach the server. Check your network connection and ensure the backend is running.",
      0,
      error
    );
  }

  // ── Server responded with an error status ──
  const { status, data } = error.response;
  const serverMsg = data?.message || "";

  const STATUS_MESSAGES = {
    400: serverMsg || "Invalid request — please check your file and try again.",
    401: "Authentication required. Please log in.",
    403: "You do not have permission to perform this action.",
    404: "The requested resource was not found.",
    413: `File is too large. Maximum allowed size is ${MAX_FILE_SIZE_MB} MB.`,
    429: "Too many requests. Please wait a moment and try again.",
    502: serverMsg || "The ML service is unavailable. Ensure the FastAPI server is running.",
    504: "The ML service timed out. The model may be processing a complex image — try again shortly.",
    500: serverMsg || "An unexpected server error occurred. Please try again later.",
  };

  const message = STATUS_MESSAGES[status]
    || serverMsg
    || `Server error (HTTP ${status}). Please try again.`;

  return new ApiError(message, status, data);
}

/* ─────────────────────────────────────────────────────────────────────────
   PUBLIC API
   ───────────────────────────────────────────────────────────────────────── */

/**
 * Upload a satellite image for GAN enhancement.
 *
 * Sends the file to `POST /api/enhance` as multipart/form-data.
 * The backend currently processes the image synchronously and returns
 * a result URL directly.
 *
 * @param {File}     file               — The image File object from <input> or react-dropzone.
 * @param {Function} [onUploadProgress] — Callback receiving upload percentage (0-100).
 * @param {AbortSignal} [signal]        — Optional AbortController signal for cancellation.
 *
 * @returns {Promise<{status: string, result_url: string, output_path: string, device: string}>}
 * @throws  {ApiError} on validation, network, or server failure.
 *
 * @example
 *   const result = await uploadForEnhancement(file, (pct) => setProgress(pct));
 *   console.log(result.result_url); // "http://localhost:3000/outputs/enhanced_abc.png"
 */
export async function uploadForEnhancement(file, onUploadProgress, signal) {
  // ── Client-side validation (fail fast before burning bandwidth) ──
  if (!file) {
    throw new ApiError("No file selected. Please choose an image to upload.");
  }

  if (!ALLOWED_TYPES.includes(file.type)) {
    throw new ApiError(
      `Unsupported file type "${file.type}". Accepted formats: PNG, JPEG, TIFF.`
    );
  }

  if (file.size > MAX_FILE_SIZE_BYTES) {
    const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
    throw new ApiError(
      `File is ${sizeMB} MB, which exceeds the ${MAX_FILE_SIZE_MB} MB limit.`
    );
  }

  // ── Build multipart payload ──
  const formData = new FormData();
  formData.append("image", file); // field name must match backend's multer config

  const { data } = await api.post("/api/enhance", formData, {
    headers: { "Content-Type": "multipart/form-data" },
    signal,
    onUploadProgress: (progressEvent) => {
      if (onUploadProgress && progressEvent.total) {
        const percent = Math.round(
          (progressEvent.loaded * 100) / progressEvent.total
        );
        onUploadProgress(Math.min(percent, 100));
      }
    },
  });

  return data;
}

/**
 * Poll for an async enhancement result (Phase 6 preparation).
 *
 * Repeatedly calls `GET /api/result/:id` until the job completes,
 * fails, or the maximum number of attempts is exhausted.
 *
 * @param {string}   jobId              — Job identifier returned by POST /api/enhance (async mode).
 * @param {Function} [onStatusUpdate]   — Callback receiving status objects: { status, step, progress }.
 * @param {AbortSignal} [signal]        — Optional AbortController signal for cancellation.
 *
 * @returns {Promise<{status: string, result_url: string}>}
 * @throws  {ApiError} on failure, timeout, or max-poll exhaustion.
 *
 * @example
 *   const result = await pollResult("job_abc123", ({ step }) => setStep(step));
 */
export async function pollResult(jobId, onStatusUpdate, signal) {
  for (let attempt = 0; attempt < MAX_POLL_ATTEMPTS; attempt++) {
    // Check if the caller has cancelled
    if (signal?.aborted) {
      throw new ApiError("Polling cancelled by user.", 0);
    }

    const { data } = await api.get(`/api/result/${jobId}`, { signal });

    // Notify the UI about intermediate status
    if (onStatusUpdate) {
      onStatusUpdate(data);
    }

    // Terminal states
    if (data.status === "done" || data.status === "success") {
      return data;
    }

    if (data.status === "error" || data.status === "failed") {
      throw new ApiError(
        data.message || "Image processing failed on the server.",
        500,
        data
      );
    }

    // Still processing — wait before next poll
    await _sleep(POLL_INTERVAL_MS);
  }

  throw new ApiError(
    "Processing is taking longer than expected. Please try refreshing the page.",
    408
  );
}

/**
 * Backend health check.
 *
 * @returns {Promise<{status: string, service: string, uptime: number, ml_service_url: string}>}
 * @throws  {ApiError}
 */
export async function healthCheck() {
  const { data } = await api.get("/health");
  return data;
}

/* ─────────────────────────────────────────────────────────────────────────
   UTILITIES
   ───────────────────────────────────────────────────────────────────────── */

/** Promise-based sleep. */
function _sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Expose the raw axios instance for edge-case usage. */
export default api;
