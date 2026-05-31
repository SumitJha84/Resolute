import { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";
import toast from "react-hot-toast";

/* ═══════════════════════════════════════════════════════════════════════
   UploadArea — Drag-and-drop + file picker with validation & preview
   ═══════════════════════════════════════════════════════════════════════
   Props:
     onFileSelect(file: File)  — called when a valid file is accepted
     disabled (boolean)        — locks the dropzone during upload/processing
   ═════════════════════════════════════════════════════════════════════ */

const ACCEPTED_TYPES = {
  "image/png":  [".png"],
  "image/jpeg": [".jpg", ".jpeg"],
  "image/tiff": [".tif", ".tiff"],
};
const MAX_SIZE_MB    = 50;
const MAX_SIZE_BYTES = MAX_SIZE_MB * 1024 * 1024;

export default function UploadArea({ onFileSelect, disabled = false }) {
  const [preview, setPreview] = useState(null);   // { url, name, sizeMB }
  const [fileName, setFileName] = useState("");

  /* ── Accept handler ────────────────────────────────────────────────── */
  const onDrop = useCallback(
    (acceptedFiles) => {
      if (acceptedFiles.length === 0) return;

      const file = acceptedFiles[0];
      const sizeMB = (file.size / (1024 * 1024)).toFixed(1);

      // Generate local preview thumbnail
      const previewUrl = URL.createObjectURL(file);
      setPreview({ url: previewUrl, name: file.name, sizeMB });
      setFileName(file.name);

      toast.success(`"${file.name}" selected (${sizeMB} MB)`);
      onFileSelect?.(file);
    },
    [onFileSelect]
  );

  /* ── Reject handler ────────────────────────────────────────────────── */
  const onDropRejected = useCallback((rejections) => {
    rejections.forEach(({ file, errors }) => {
      errors.forEach((err) => {
        switch (err.code) {
          case "file-too-large":
            toast.error(
              `"${file.name}" is too large (${(file.size / (1024 * 1024)).toFixed(1)} MB). ` +
              `Maximum allowed: ${MAX_SIZE_MB} MB.`
            );
            break;
          case "file-invalid-type":
            toast.error(
              `"${file.name}" is not a supported format. ` +
              `Please upload a PNG, JPEG, or TIFF image.`
            );
            break;
          default:
            toast.error(`"${file.name}" was rejected: ${err.message}`);
        }
      });
    });
  }, []);

  /* ── Clear preview ─────────────────────────────────────────────────── */
  const clearPreview = () => {
    if (preview?.url) URL.revokeObjectURL(preview.url);
    setPreview(null);
    setFileName("");
  };

  /* ── Dropzone hook ─────────────────────────────────────────────────── */
  const { getRootProps, getInputProps, isDragActive, isDragReject } =
    useDropzone({
      onDrop,
      onDropRejected,
      accept: ACCEPTED_TYPES,
      maxSize: MAX_SIZE_BYTES,
      maxFiles: 1,
      multiple: false,
      disabled,
    });

  /* ── Zone border color logic ───────────────────────────────────────── */
  const borderColor = disabled
    ? "border-gray-700"
    : isDragReject
      ? "border-red-500 bg-red-500/5"
      : isDragActive
        ? "border-brand-400 bg-brand-400/5"
        : preview
          ? "border-brand-600/50"
          : "border-gray-700 hover:border-gray-500";

  return (
    <div className="w-full">
      <div
        {...getRootProps()}
        className={`
          relative flex min-h-[240px] cursor-pointer flex-col items-center justify-center
          rounded-2xl border-2 border-dashed p-8
          transition-all duration-300 ease-out
          focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-400 focus-visible:ring-offset-2 focus-visible:ring-offset-gray-950
          ${borderColor}
          ${disabled ? "cursor-not-allowed opacity-60" : ""}
        `}
        role="button"
        aria-label="Upload satellite image"
        tabIndex={0}
      >
        <input {...getInputProps()} aria-label="File input" />

        {/* ── Preview state ─────────────────────────────────────────── */}
        {preview ? (
          <div className="flex flex-col items-center gap-4">
            <div className="relative">
              <img
                src={preview.url}
                alt={`Preview of ${preview.name}`}
                className="h-32 w-32 rounded-xl border border-white/10 object-cover shadow-lg"
              />
              {!disabled && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    clearPreview();
                  }}
                  className="absolute -right-2 -top-2 flex h-6 w-6 items-center justify-center
                             rounded-full bg-gray-800 text-xs text-gray-400
                             transition-colors hover:bg-red-600 hover:text-white
                   focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-400"
                  aria-label="Remove selected file"
                >
                  ✕
                </button>
              )}
            </div>
            <div className="text-center">
              <p className="text-sm font-medium text-gray-200 truncate max-w-[260px]">
                {preview.name}
              </p>
              <p className="text-xs text-gray-500">{preview.sizeMB} MB</p>
            </div>
            {!disabled && (
              <p className="text-xs text-gray-500">
                Drop a different file or click to change
              </p>
            )}
          </div>
        ) : (
          /* ── Empty / drag state ───────────────────────────────────── */
          <div className="flex flex-col items-center gap-4 text-center">
            {/* Icon */}
            <div
              className={`
              flex h-16 w-16 items-center justify-center rounded-2xl
              transition-all duration-300
              ${isDragActive
                  ? "bg-brand-500/20 text-brand-400 scale-110"
                  : "bg-gray-800 text-gray-400"
                }
            `}
            >
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="h-8 w-8"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={1.5}
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"
                />
              </svg>
            </div>

            {/* Text */}
            <div>
              <p className="text-base font-semibold text-gray-200">
                {isDragActive
                  ? isDragReject
                    ? "This file type is not supported"
                    : "Drop your image here…"
                  : "Drag & drop your satellite image"}
              </p>
              <p className="mt-1 text-sm text-gray-500">
                or <span className="text-brand-400 underline underline-offset-2">browse files</span>
              </p>
            </div>

            {/* Constraints */}
            <div className="flex flex-wrap items-center justify-center gap-2">
              {["PNG", "JPEG", "TIFF"].map((fmt) => (
                <span
                  key={fmt}
                  className="rounded-full bg-gray-800 px-3 py-1 text-xs font-medium text-gray-400"
                >
                  {fmt}
                </span>
              ))}
              <span className="rounded-full bg-gray-800 px-3 py-1 text-xs font-medium text-gray-400">
                Max {MAX_SIZE_MB} MB
              </span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
