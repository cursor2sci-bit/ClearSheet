import { useCallback, useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import AuthModal from "./components/AuthModal";
import Header from "./components/Header";
import { AuthProvider } from "./context/AuthContext";
import HomePage, { RequireAuth } from "./pages/HomePage";
import LibraryPage from "./pages/LibraryPage";
import { fetchHealth, type HealthResponse } from "./lib/api";

function AppShell() {
  const [apiReady, setApiReady] = useState<boolean | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [online, setOnline] = useState(
    typeof navigator !== "undefined" ? navigator.onLine : true
  );

  const refreshHealth = useCallback((opts?: { strict?: boolean }) => {
    fetchHealth()
      .then((h) => {
        setHealth(h);
        setApiReady(h.status === "ok");
      })
      .catch(() => {
        if (opts?.strict) {
          setHealth(null);
          setApiReady(null);
          return;
        }
        // Keep wizard mounted during transient failures (e.g. backend busy while clearing).
        setHealth((prev) => prev);
        setApiReady((ready) => (ready === true ? true : null));
      });
  }, []);

  useEffect(() => {
    const tick = () => {
      if ((window as Window & { __cleansheetBusy?: boolean }).__cleansheetBusy) return;
      refreshHealth();
    };
    tick();
    const interval = window.setInterval(tick, 15000);
    return () => window.clearInterval(interval);
  }, [refreshHealth]);

  useEffect(() => {
    const onOnline = () => setOnline(true);
    const onOffline = () => setOnline(false);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
    };
  }, []);

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 via-white to-indigo-50/30">
      {!online && (
        <div className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-center text-xs text-amber-900">
          You are offline. Cleaning and library require an internet connection — cached pages may
          not work until you reconnect.
        </div>
      )}
      <Header apiReady={apiReady} health={health} onSignIn={() => setAuthOpen(true)} />
      <AuthModal open={authOpen} onClose={() => setAuthOpen(false)} />

      <main className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
        <Routes>
          <Route
            path="/"
            element={
              <HomePage
                apiReady={apiReady}
                health={health}
                onSignIn={() => setAuthOpen(true)}
                onRetryConnection={() => refreshHealth({ strict: true })}
              />
            }
          />
          <Route
            path="/library"
            element={
              <RequireAuth>
                <LibraryPage />
              </RequireAuth>
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>

        <footer className="mt-16 border-t border-slate-200 pt-8 text-center text-xs leading-relaxed text-slate-400">
          ClearSheet · OpenCV cleaning with optional OpenRouter AI on Deep mode
          <br />
          Library and sign-in require a network connection (not available offline).
        </footer>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AppShell />
      </AuthProvider>
    </BrowserRouter>
  );
}
