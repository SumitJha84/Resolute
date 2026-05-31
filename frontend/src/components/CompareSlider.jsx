import {
  ReactCompareSlider,
  ReactCompareSliderImage,
  ReactCompareSliderHandle,
} from "react-compare-slider";

/* ═══════════════════════════════════════════════════════════════════════
   CompareSlider — Before/After interactive image comparison
   ═══════════════════════════════════════════════════════════════════════
   Props:
     originalUrl  (string) — URL of the original (input) image
     enhancedUrl  (string) — URL of the enhanced (output) image
     originalLabel (string) — label for the left side   (default: "Original")
     enhancedLabel (string) — label for the right side  (default: "Enhanced")
     aspectRatio   (string) — CSS aspect-ratio value    (default: "16/10")
   ═════════════════════════════════════════════════════════════════════ */

export default function CompareSlider({
  originalUrl,
  enhancedUrl,
  originalLabel = "Original",
  enhancedLabel = "Enhanced",
  aspectRatio = "16 / 10",
}) {
  if (!originalUrl || !enhancedUrl) {
    return (
      <div className="flex items-center justify-center rounded-2xl border border-white/10 bg-gray-900/50 p-12">
        <p className="text-sm text-gray-500">
          Provide both images to enable the comparison slider.
        </p>
      </div>
    );
  }

  return (
    <div
      className="w-full overflow-hidden rounded-2xl border border-white/10 shadow-2xl"
      role="group"
      aria-label={`Image comparison: ${originalLabel} vs ${enhancedLabel}. Use mouse drag or keyboard arrows to adjust.`}
    >
      <ReactCompareSlider
        itemOne={
          <ReactCompareSliderImage
            src={originalUrl}
            alt={originalLabel}
            style={{ objectFit: "contain", width: "100%", height: "100%" }}
          />
        }
        itemTwo={
          <ReactCompareSliderImage
            src={enhancedUrl}
            alt={enhancedLabel}
            style={{ objectFit: "contain", width: "100%", height: "100%" }}
          />
        }
        handle={
          <ReactCompareSliderHandle
            buttonStyle={{
              backdropFilter: "blur(4px)",
              background: "rgba(255,255,255,0.15)",
              border: "2px solid rgba(255,255,255,0.6)",
              color: "#fff",
              width: 36,
              height: 36,
              borderRadius: "50%",
              boxShadow: "0 4px 12px rgba(0,0,0,0.4)",
            }}
            linesStyle={{
              width: 2,
              background: "rgba(255,255,255,0.5)",
            }}
          />
        }
        position={50}
        style={{
          width: "100%",
          aspectRatio,
          background: "#0a0a0a",
        }}
      />

      {/* ── Labels ─────────────────────────────────────────────────── */}
      <div className="flex items-center justify-between border-t border-white/10 bg-gray-900/60 px-5 py-2.5 backdrop-blur-sm">
        <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-gray-400">
          <span className="inline-block h-2 w-2 rounded-full bg-red-400" />
          {originalLabel}
        </span>
        <span className="text-[10px] text-gray-600">← drag or arrow keys →</span>
        <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-gray-400">
          {enhancedLabel}
          <span className="inline-block h-2 w-2 rounded-full bg-green-400" />
        </span>
      </div>
    </div>
  );
}
