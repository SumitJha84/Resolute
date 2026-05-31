import { Routes, Route, NavLink } from "react-router-dom";
import Home from "./pages/Home";
import Processing from "./pages/Processing";
import Results from "./pages/Results";

/* ═══════════════════════════════════════════════════════════════════════
   App.jsx — Root layout + route definitions
   ═══════════════════════════════════════════════════════════════════════
   Routes:
     /            → Home (upload area)
     /processing  → Processing (API call + progress)
     /results     → Results (compare slider + download)

   Mock mode:
     Set VITE_MOCK_API=true in .env to bypass the real backend.
     Processing.jsx will simulate a 4-second delay and use placeholder
     images so you can test the full routing flow offline.
   ═════════════════════════════════════════════════════════════════════ */

/* ── Navbar ──────────────────────────────────────────────────────────── */
function Navbar() {
  const isMock = import.meta.env.VITE_MOCK_API === "true";

  const linkClass = ({ isActive }) =>
    `text-sm font-medium transition-colors duration-200 ${
      isActive ? "text-brand-400" : "text-gray-400 hover:text-gray-200"
    }`;

  return (
    <nav className="sticky top-0 z-50 border-b border-white/10 bg-gray-950/80 backdrop-blur-lg">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-6">
        {/* Brand */}
        <NavLink to="/" className="flex items-center gap-2.5">
          <span className="text-xl font-extrabold tracking-tight text-white">
            🛰️ Resolute
          </span>
          {isMock && (
            <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-[10px] font-bold uppercase text-amber-400">
              Mock
            </span>
          )}
        </NavLink>

        {/* Links */}
        <div className="flex items-center gap-8">
          <NavLink to="/" end className={linkClass}>
            Home
          </NavLink>
          <NavLink to="/processing" className={linkClass}>
            Processing
          </NavLink>
          <NavLink to="/results" className={linkClass}>
            Results
          </NavLink>
        </div>
      </div>
    </nav>
  );
}

/* ── Root App ────────────────────────────────────────────────────────── */
export default function App() {
  return (
    <div className="flex min-h-screen flex-col">
      <Navbar />

      <main className="flex-1">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/processing" element={<Processing />} />
          <Route path="/results" element={<Results />} />
        </Routes>
      </main>

      <footer className="border-t border-white/10 py-6 text-center text-xs text-gray-500">
        © 2026 Resolute — GAN-Based Satellite Image Enhancement System
      </footer>
    </div>
  );
}
