/* ═══════════════════════════════════════════════════════════════════════
   ProgressBar — Animated upload & processing progress indicator
   ═══════════════════════════════════════════════════════════════════════
   Props:
     progress (number 0-100) — current completion percentage
     stage    (string)       — human-readable label ("Uploading…", etc.)
     animated (boolean)      — whether to pulse the bar when < 100%
   ═════════════════════════════════════════════════════════════════════ */

export default function ProgressBar({
  progress = 0,
  stage = "",
  animated = true,
}) {
  const clamped = Math.min(100, Math.max(0, progress));
  const isComplete = clamped >= 100;

  // Color shifts from brand-500 → green-500 on completion
  const barColor = isComplete
    ? "bg-green-500 shadow-green-500/30"
    : "bg-brand-500 shadow-brand-500/30";

  return (
    <div className="w-full" role="progressbar" aria-valuenow={clamped} aria-valuemin={0} aria-valuemax={100} aria-label={stage || "Progress"}>
      {/* ── Header: stage label + percentage ────────────────────────── */}
      <div className="mb-2 flex items-center justify-between">
        <div className="flex items-center gap-2">
          {/* Animated dot */}
          {!isComplete && (
            <span className="relative flex h-2.5 w-2.5">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-brand-400 opacity-75" />
              <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-brand-500" />
            </span>
          )}
          {isComplete && (
            <svg className="h-4 w-4 text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
            </svg>
          )}
          <span className="text-sm font-medium text-gray-300">
            {stage || (isComplete ? "Complete" : "Processing…")}
          </span>
        </div>
        <span className={`text-sm font-bold tabular-nums ${isComplete ? "text-green-400" : "text-brand-400"}`}>
          {clamped}%
        </span>
      </div>

      {/* ── Track ───────────────────────────────────────────────────── */}
      <div className="h-2.5 w-full overflow-hidden rounded-full bg-gray-800">
        <div
          className={`
            h-full rounded-full shadow-lg transition-all duration-500 ease-out
            ${barColor}
            ${animated && !isComplete ? "animate-pulse" : ""}
          `}
          style={{ width: `${clamped}%` }}
        />
      </div>

      {/* ── Sub-steps (optional visual context) ─────────────────────── */}
      <div className="mt-3 flex justify-between text-[10px] font-medium uppercase tracking-wider text-gray-600">
        <span className={clamped >= 0 ? "text-gray-400" : ""}>Upload</span>
        <span className={clamped >= 40 ? "text-gray-400" : ""}>Cloud Removal</span>
        <span className={clamped >= 70 ? "text-gray-400" : ""}>Super-Res</span>
        <span className={clamped >= 100 ? "text-green-400" : ""}>Done</span>
      </div>
    </div>
  );
}
