import { useEffect } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import toast from "react-hot-toast";
import ResultViewer from "../components/ResultViewer";

/* ═══════════════════════════════════════════════════════════════════════
   Results Page — Display enhanced output with comparison viewer
   ═══════════════════════════════════════════════════════════════════════
   Expects router state:
     { originalUrl: string, enhancedUrl: string }

   If state is missing (e.g. user refreshed the page or navigated
   directly), we redirect to Home with a toast notification rather
   than rendering a blank page.
   ═════════════════════════════════════════════════════════════════════ */

export default function Results() {
  const location = useLocation();
  const navigate = useNavigate();

  const originalUrl = location.state?.originalUrl;
  const enhancedUrl = location.state?.enhancedUrl;

  /* ── Guard: redirect Home if state is missing ──────────────────────── */
  useEffect(() => {
    if (!originalUrl || !enhancedUrl) {
      toast.error("No results to display. Please upload an image first.");
      navigate("/", { replace: true });
    }
  }, [originalUrl, enhancedUrl, navigate]);

  // Don't render until state is validated
  if (!originalUrl || !enhancedUrl) return null;

  return (
    <section className="mx-auto max-w-5xl px-6 py-12 sm:py-16">
      <ResultViewer
        originalUrl={originalUrl}
        enhancedUrl={enhancedUrl}
        onReset={() => navigate("/")}
      />
    </section>
  );
}
