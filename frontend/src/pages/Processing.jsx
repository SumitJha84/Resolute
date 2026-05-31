import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import toast from "react-hot-toast";
import ProgressBar from "../components/ProgressBar";
import { uploadForEnhancement, ApiError } from "../services/api";

/* ═══════════════════════════════════════════════════════════════════════
   Processing Page — API orchestration + real-time progress
   ═══════════════════════════════════════════════════════════════════════
   Expects router state:  { file: File, originalPreviewUrl: string }

   Flow:
     1. Reads File from location.state (redirects Home if missing).
     2. Calls uploadForEnhancement() — Axios onUploadProgress feeds 0-100%.
     3. After upload bytes are sent, the backend blocks while the GAN
        pipeline runs. We show a simulated progress animation during
        this phase so the UI doesn't look frozen.
     4. On success → navigates to /results with { originalUrl, enhancedUrl }.
     5. On error → toast + "Try Again" button.

   Mock mode (dev-only):
     Set VITE_MOCK_API=true in .env to simulate a 4-second round trip
     without needing the Node/Python backends. Default is OFF.
   ═════════════════════════════════════════════════════════════════════ */

const IS_MOCK = import.meta.env.VITE_MOCK_API === "true";
const MOCK_ENHANCED_URL =
  "https://upload.wikimedia.org/wikipedia/commons/thumb/c/cb/The_Blue_Marble_%28remastered%29.jpg/1024px-The_Blue_Marble_%28remastered%29.jpg";

/* ── Stage label helper ──────────────────────────────────────────────── */
function getStageLabel(uploadPct, isProcessing, isDone) {
  if (isDone) return "Enhancement complete!";
  if (isProcessing) return "Running GAN pipeline — Cloud Removal → Super-Resolution…";
  if (uploadPct >= 100) return "Upload complete — handing off to ML service…";
  if (uploadPct > 0) return "Uploading your satellite image…";
  return "Preparing upload…";
}

export default function Processing() {
  const location = useLocation();
  const navigate = useNavigate();
  const abortRef = useRef(null);
  const hasStarted = useRef(false); // Prevent double-fire in StrictMode

  const [uploadPct, setUploadPct] = useState(0);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isDone, setIsDone] = useState(false);
  const [error, setError] = useState(null);
  const [processingProgress, setProcessingProgress] = useState(0);

  const file = location.state?.file;
  const originalPreviewUrl = location.state?.originalPreviewUrl;

  /* ── Guard: redirect Home if no file ───────────────────────────────── */
  useEffect(() => {
    if (!file) {
      toast.error("No image selected. Please upload a file first.");
      navigate("/", { replace: true });
    }
  }, [file, navigate]);

  /* ── Simulated processing progress (GAN inference has no progress) ── */
  useEffect(() => {
    if (!isProcessing || isDone || error) return;
    const timer = setInterval(() => {
      setProcessingProgress((prev) => {
        if (prev >= 92) { clearInterval(timer); return 92; }
        // Slow down exponentially to feel realistic
        const inc = prev < 40 ? 4 : prev < 70 ? 2 : 1;
        return Math.min(prev + inc, 92);
      });
    }, 350);
    return () => clearInterval(timer);
  }, [isProcessing, isDone, error]);

  /* ── Main API call ─────────────────────────────────────────────────── */
  useEffect(() => {
    if (!file || hasStarted.current) return;
    hasStarted.current = true;

    const controller = new AbortController();
    abortRef.current = controller;

    async function run() {
      try {
        let resultUrl;

        if (IS_MOCK) {
          /* ── Mock mode: fake upload + 3s processing ── */
          for (let i = 0; i <= 100; i += 10) {
            await new Promise((r) => setTimeout(r, 120));
            setUploadPct(i);
          }
          setIsProcessing(true);
          await new Promise((r) => setTimeout(r, 3000));
          resultUrl = MOCK_ENHANCED_URL;
        } else {
          /* ── Real mode: call backend ── */
          const result = await uploadForEnhancement(
            file,
            (pct) => {
              setUploadPct(pct);
              // Upload bytes are sent — backend is now processing
              if (pct >= 100) setIsProcessing(true);
            },
            controller.signal
          );
          resultUrl = result.result_url;
        }

        /* ── Success ── */
        setProcessingProgress(100);
        setIsDone(true);
        toast.success("Image enhanced successfully!");

        // Brief pause so the user sees the green "100%" state
        await new Promise((r) => setTimeout(r, 800));

        navigate("/results", {
          replace: true,
          state: {
            originalUrl: originalPreviewUrl || URL.createObjectURL(file),
            enhancedUrl: resultUrl,
          },
        });
      } catch (err) {
        if (controller.signal.aborted) return;
        const message = err instanceof ApiError
          ? err.message
          : "An unexpected error occurred. Please try again.";
        setError(message);
        toast.error(message);
      }
    }

    run();
    return () => {
      controller.abort();
      hasStarted.current = false; // Allow re-run on StrictMode remount
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* ── Compute display progress ──────────────────────────────────────── */
  // Upload phase = 0–40% of the bar, processing phase = 40–100%
  const displayProgress = isDone
    ? 100
    : isProcessing
      ? 40 + Math.round(processingProgress * 0.6)
      : Math.round(uploadPct * 0.4);

  const stageLabel = getStageLabel(uploadPct, isProcessing, isDone);

  /* ═══════════════════════════════════════════════════════════════════ */
  /*   RENDER                                                          */
  /* ═══════════════════════════════════════════════════════════════════ */

  /* ── Error state ───────────────────────────────────────────────────── */
  if (error) {
    return (
      <section className="mx-auto flex max-w-lg flex-col items-center gap-6 px-6 py-20 text-center">
        <div className="glass-card flex w-full flex-col items-center gap-5">
          <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-red-500/10">
            <svg className="h-8 w-8 text-red-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z" />
            </svg>
          </div>
          <h2 className="text-xl font-bold text-white">Processing Failed</h2>
          <p className="text-sm text-gray-400">{error}</p>

          {/* Troubleshooting hints */}
          <div className="w-full rounded-xl bg-gray-900/50 p-4 text-left text-xs text-gray-500">
            <p className="mb-1 font-semibold text-gray-400">Troubleshooting:</p>
            <ul className="list-inside list-disc space-y-0.5">
              <li>Is the Node backend running on port 3000?</li>
              <li>Is the Python ML service running on port 8000?</li>
              <li>Check browser DevTools → Network tab for details.</li>
            </ul>
          </div>

          <div className="flex gap-3">
            <button onClick={() => navigate("/", { replace: true })} className="btn-primary" id="try-again">
              ← Try Again
            </button>
          </div>
        </div>
      </section>
    );
  }

  /* ── Processing state ──────────────────────────────────────────────── */
  return (
    <section className="mx-auto flex max-w-lg flex-col items-center gap-8 px-6 py-20">
      <div className="glass-card flex w-full flex-col items-center gap-6">
        {/* Spinner / checkmark */}
        {!isDone ? (
          <div className="relative flex h-20 w-20 items-center justify-center" aria-hidden="true">
            <div className="absolute h-20 w-20 animate-spin rounded-full border-[3px] border-gray-800 border-t-brand-500" />
            <span className="text-2xl">🛰️</span>
          </div>
        ) : (
          <div className="flex h-20 w-20 items-center justify-center rounded-full bg-green-500/10" aria-hidden="true">
            <svg className="h-10 w-10 text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
            </svg>
          </div>
        )}

        <div className="text-center">
          <h2 className="text-2xl font-bold text-white">
            {isDone ? "Enhancement Complete!" : "Processing Your Image…"}
          </h2>
          <p className="mt-1 text-sm text-gray-400">
            {isDone
              ? "Redirecting to your results…"
              : "Your satellite image is being enhanced through our GAN pipeline. This may take a few minutes on a 4 GB GPU."}
          </p>
        </div>

        {/* Progress bar */}
        <div className="w-full">
          <ProgressBar progress={displayProgress} stage={stageLabel} />
        </div>

        {/* File metadata */}
        {file && (
          <p className="text-xs text-gray-600">
            {file.name} • {(file.size / 1024 / 1024).toFixed(1)} MB
            {IS_MOCK && <span className="ml-2 text-amber-500">(mock mode)</span>}
          </p>
        )}
      </div>

      {/* Cancel */}
      {!isDone && (
        <button
          onClick={() => { abortRef.current?.abort(); navigate("/", { replace: true }); }}
          className="btn-secondary text-sm"
          id="cancel-processing"
        >
          Cancel & Go Back
        </button>
      )}
    </section>
  );
}
