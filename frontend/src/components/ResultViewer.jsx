import { useState } from "react";
import CompareSlider from "./CompareSlider";

/* ═══════════════════════════════════════════════════════════════════════
   ResultViewer — Full result display with comparison + download
   ═══════════════════════════════════════════════════════════════════════
   Props:
     originalUrl  (string) — URL of the original uploaded image
     enhancedUrl  (string) — URL of the enhanced output image
     onReset      (func)   — callback to return to the upload screen
   ═════════════════════════════════════════════════════════════════════ */

export default function ResultViewer({ originalUrl, enhancedUrl, onReset }) {
  const [viewMode, setViewMode] = useState("slider"); // "slider" | "side"

  /* ── Download handler ──────────────────────────────────────────────── */
  const handleDownload = async () => {
    if (!enhancedUrl) return;
    try {
      const response = await fetch(enhancedUrl);
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `resolute_enhanced_${Date.now()}.png`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch {
      // Fallback: open in new tab
      window.open(enhancedUrl, "_blank");
    }
  };

  return (
    <div className="flex w-full flex-col gap-6">
      {/* ── Header ─────────────────────────────────────────────────── */}
      <div className="flex flex-col items-center gap-4 sm:flex-row sm:justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">Enhancement Complete</h2>
          <p className="text-sm text-gray-400">
            Compare the original with the AI-enhanced result
          </p>
        </div>

        {/* View mode toggle */}
        <div className="flex items-center rounded-xl border border-white/10 bg-gray-900/50 p-1" role="group" aria-label="View mode">
          {[
            { id: "slider", label: "Slider", icon: "⇔" },
            { id: "side",   label: "Side by Side", icon: "◫" },
          ].map(({ id, label, icon }) => (
            <button
              key={id}
              onClick={() => setViewMode(id)}
              className={`
                flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold
                transition-all duration-200
                ${viewMode === id
                  ? "bg-brand-600 text-white shadow-md shadow-brand-600/25"
                  : "text-gray-400 hover:text-gray-200"
                }
              `}
              aria-pressed={viewMode === id}
            >
              <span>{icon}</span> {label}
            </button>
          ))}
        </div>
      </div>

      {/* ── Comparison Area ────────────────────────────────────────── */}
      <div className="glass-card !p-0 overflow-hidden">
        {viewMode === "slider" ? (
          <CompareSlider
            originalUrl={originalUrl}
            enhancedUrl={enhancedUrl}
          />
        ) : (
          /* Side-by-side view */
          <div className="grid grid-cols-1 gap-0.5 bg-white/5 md:grid-cols-2">
            <div className="relative bg-gray-950">
              <span className="absolute left-3 top-3 z-10 rounded-full bg-black/60 px-3 py-1 text-[10px] font-semibold uppercase tracking-wider text-gray-300 backdrop-blur-sm">
                Original
              </span>
              <img
                src={originalUrl}
                alt="Original satellite image"
                className="aspect-[16/10] w-full object-contain"
                loading="lazy"
              />
            </div>
            <div className="relative bg-gray-950">
              <span className="absolute left-3 top-3 z-10 rounded-full bg-black/60 px-3 py-1 text-[10px] font-semibold uppercase tracking-wider text-green-300 backdrop-blur-sm">
                Enhanced
              </span>
              <img
                src={enhancedUrl}
                alt="Enhanced satellite image"
                className="aspect-[16/10] w-full object-contain"
                loading="lazy"
              />
            </div>
          </div>
        )}
      </div>

      {/* ── Actions ────────────────────────────────────────────────── */}
      <div className="flex flex-col items-center gap-3 sm:flex-row sm:justify-center">
        <button onClick={handleDownload} className="btn-primary" id="download-result">
          <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2M7 10l5 5m0 0l5-5m-5 5V3" />
          </svg>
          Download Enhanced Image
        </button>
        {onReset && (
          <button onClick={onReset} className="btn-secondary" id="upload-another">
            <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 4v16m8-8H4" />
            </svg>
            Upload Another Image
          </button>
        )}
      </div>
    </div>
  );
}
