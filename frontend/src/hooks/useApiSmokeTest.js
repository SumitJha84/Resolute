/**
 * useApiSmokeTest.js — Development-only verification hook
 * ========================================================
 * Drop this into any component to validate the api.js setup:
 *
 *   import { useApiSmokeTest } from "../hooks/useApiSmokeTest";
 *   function App() { useApiSmokeTest(); ... }
 *
 * Open DevTools → Console to see the results.
 * DELETE this file before shipping to production.
 */

import { useEffect } from "react";
import {
  healthCheck,
  uploadForEnhancement,
  ApiError,
  ALLOWED_TYPES,
  MAX_FILE_SIZE_MB,
} from "../services/api";

export function useApiSmokeTest() {
  useEffect(() => {
    async function runTests() {
      console.group("🧪 API Smoke Test");

      // ── Test 1: Health Check ──────────────────────────────────────────
      console.log("1️⃣  Health check...");
      try {
        const health = await healthCheck();
        console.log("   ✅ Backend reachable:", health);
      } catch (err) {
        console.error(
          "   ❌ Backend unreachable:",
          err instanceof ApiError ? err.message : err
        );
        console.warn(
          "   💡 Is the Node backend running? → cd backend-node && npm run dev"
        );
        console.groupEnd();
        return; // No point testing uploads if backend is down
      }

      // ── Test 2: Client-side validation — null file ────────────────────
      console.log("2️⃣  Client validation (null file)...");
      try {
        await uploadForEnhancement(null);
        console.error("   ❌ Should have thrown for null file!");
      } catch (err) {
        console.log("   ✅ Correctly rejected:", err.message);
      }

      // ── Test 3: Client-side validation — wrong MIME type ──────────────
      console.log("3️⃣  Client validation (wrong MIME)...");
      try {
        const fakeFile = new File(["x"], "test.pdf", { type: "application/pdf" });
        await uploadForEnhancement(fakeFile);
        console.error("   ❌ Should have thrown for PDF!");
      } catch (err) {
        console.log("   ✅ Correctly rejected:", err.message);
      }

      // ── Test 4: Client-side validation — oversized file ───────────────
      console.log("4️⃣  Client validation (oversized file)...");
      try {
        const bigBuffer = new ArrayBuffer(MAX_FILE_SIZE_MB * 1024 * 1024 + 1);
        const bigFile = new File([bigBuffer], "huge.png", { type: "image/png" });
        await uploadForEnhancement(bigFile);
        console.error("   ❌ Should have thrown for oversized file!");
      } catch (err) {
        console.log("   ✅ Correctly rejected:", err.message);
      }

      // ── Test 5: Real upload (tiny 1×1 PNG) ────────────────────────────
      console.log("5️⃣  Real upload (1×1 PNG to /api/enhance)...");
      try {
        // Generate a minimal valid PNG (1×1 transparent pixel)
        const canvas = document.createElement("canvas");
        canvas.width = 1;
        canvas.height = 1;
        const blob = await new Promise((r) => canvas.toBlob(r, "image/png"));
        const testFile = new File([blob], "smoke_test_1x1.png", {
          type: "image/png",
        });

        const result = await uploadForEnhancement(
          testFile,
          (pct) => console.log(`   📤 Upload progress: ${pct}%`)
        );
        console.log("   ✅ Enhancement result:", result);
      } catch (err) {
        console.warn(
          "   ⚠️  Upload failed (expected if ML service is offline):",
          err.message
        );
        if (err.statusCode === 502) {
          console.warn(
            "   💡 Start the ML service: cd ml-service && uvicorn main:app --port 8000"
          );
        }
      }

      // ── Test 6: Cancellation ──────────────────────────────────────────
      console.log("6️⃣  Upload cancellation...");
      try {
        const controller = new AbortController();
        const canvas = document.createElement("canvas");
        canvas.width = 1;
        canvas.height = 1;
        const blob = await new Promise((r) => canvas.toBlob(r, "image/png"));
        const testFile = new File([blob], "cancel_test.png", { type: "image/png" });

        // Cancel immediately
        controller.abort();
        await uploadForEnhancement(testFile, null, controller.signal);
        console.error("   ❌ Should have thrown for cancelled request!");
      } catch (err) {
        console.log("   ✅ Correctly cancelled:", err.message);
      }

      console.log("───────────────────────────────");
      console.log("Allowed types:", ALLOWED_TYPES);
      console.log("Max file size:", MAX_FILE_SIZE_MB, "MB");
      console.groupEnd();
    }

    runTests();
  }, []);
}
