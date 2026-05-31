import { useState } from "react";
import { useNavigate } from "react-router-dom";
import UploadArea from "../components/UploadArea";

/* ═══════════════════════════════════════════════════════════════════════
   Home Page — Landing + Upload
   ═══════════════════════════════════════════════════════════════════════
   Flow:
     1. User drags/drops or picks a satellite image via UploadArea.
     2. UploadArea validates (type + size) and fires onFileSelect(file).
     3. File is stored in local state and a preview URL is generated.
     4. User clicks "Enhance Image" → navigates to /processing with {file}
        passed via react-router location state.
   ═════════════════════════════════════════════════════════════════════ */

export default function Home() {
  const navigate = useNavigate();
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);

  /* ── File selection handler ────────────────────────────────────────── */
  const handleFileSelect = (file) => {
    // Revoke previous preview URL to prevent memory leaks
    if (previewUrl) URL.revokeObjectURL(previewUrl);

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  /* ── Enhance button handler ────────────────────────────────────────── */
  const handleEnhance = () => {
    if (!selectedFile) return;
    // Pass the File object + preview URL via router state
    navigate("/processing", {
      state: {
        file: selectedFile,
        originalPreviewUrl: previewUrl,
      },
    });
  };

  return (
    <section className="mx-auto flex max-w-3xl flex-col items-center gap-10 px-6 py-16 sm:py-20">
      {/* ── Hero ─────────────────────────────────────────────────────── */}
      <div className="text-center">
        <h1 className="text-4xl font-extrabold leading-tight tracking-tight sm:text-5xl">
          Enhance Satellite Imagery{" "}
          <span className="bg-gradient-to-r from-brand-400 to-brand-600 bg-clip-text text-transparent">
            with AI
          </span>
        </h1>
        <p className="mx-auto mt-4 max-w-xl text-lg text-gray-400">
          Upload a cloudy or low-resolution Sentinel-2 image. Our GAN pipeline
          removes clouds and upscales the result to crystal-clear,
          super-resolved output.
        </p>
      </div>

      {/* ── Upload Card ──────────────────────────────────────────────── */}
      <div className="glass-card w-full">
        <UploadArea onFileSelect={handleFileSelect} />

        {/* ── Enhance Button (visible only when file is selected) ──── */}
        {selectedFile && (
          <div className="mt-6 flex flex-col items-center gap-3 border-t border-white/10 pt-6">
            <button
              onClick={handleEnhance}
              className="btn-primary w-full sm:w-auto"
              id="enhance-button"
            >
              <svg
                className="h-5 w-5"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={2}
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09zM18.259 8.715L18 9.75l-.259-1.035a3.375 3.375 0 00-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 002.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 002.455 2.456L21.75 6l-1.036.259a3.375 3.375 0 00-2.455 2.456z"
                />
              </svg>
              Enhance Image
            </button>
            <p className="text-xs text-gray-500">
              {selectedFile.name} •{" "}
              {(selectedFile.size / 1024 / 1024).toFixed(1)} MB
            </p>
          </div>
        )}
      </div>

      {/* ── How it works ─────────────────────────────────────────────── */}
      <div className="grid w-full grid-cols-1 gap-4 sm:grid-cols-3">
        {[
          {
            step: "1",
            title: "Upload",
            desc: "Drag & drop a cloudy or low-res satellite image",
            icon: "📤",
          },
          {
            step: "2",
            title: "Enhance",
            desc: "Our Pix2Pix & SRGAN models process your image",
            icon: "⚡",
          },
          {
            step: "3",
            title: "Compare",
            desc: "View before/after results with an interactive slider",
            icon: "🔍",
          },
        ].map(({ step, title, desc, icon }) => (
          <div
            key={step}
            className="glass-card flex flex-col items-center text-center"
          >
            <span className="mb-2 text-2xl">{icon}</span>
            <p className="text-xs font-bold uppercase tracking-wider text-brand-400">
              Step {step}
            </p>
            <p className="mt-1 text-sm font-semibold text-gray-200">{title}</p>
            <p className="mt-1 text-xs text-gray-500">{desc}</p>
          </div>
        ))}
      </div>
    </section>
  );
}
