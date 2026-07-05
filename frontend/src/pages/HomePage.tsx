import { Navigate } from "react-router-dom";
import CleanWizard from "../components/CleanWizard";
import OpenAppLink from "../components/OpenAppLink";
import { useAuth } from "../context/AuthContext";
import { appOrigin } from "../lib/api";
import type { HealthResponse } from "../lib/api";

type Props = {
  apiReady: boolean | null;
  health?: HealthResponse | null;
  onSignIn?: () => void;
  onRetryConnection?: () => void;
};

export default function HomePage({ apiReady, health, onSignIn, onRetryConnection }: Props) {
  const appUrl = appOrigin();
  if (apiReady === false) {
    return (
      <div className="mx-auto max-w-lg space-y-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-4 text-sm text-amber-900">
        <p>
          Backend health check failed. Make sure both terminal windows from{" "}
          <code className="rounded bg-amber-100 px-1.5 py-0.5">scripts\start.bat</code> stay open,
          then open{" "}
          <a href={appUrl} className="font-medium underline">
            {appUrl}
          </a>
          .
        </p>
        <div className="flex justify-center">
          <OpenAppLink />
        </div>
        {onRetryConnection && (
          <button
            type="button"
            onClick={onRetryConnection}
            className="rounded-lg bg-amber-700 px-4 py-2 text-sm font-medium text-white"
          >
            Retry connection
          </button>
        )}
      </div>
    );
  }

  if (apiReady === null) {
    return (
      <div className="mx-auto max-w-lg space-y-4 rounded-xl border border-red-200 bg-red-50 px-4 py-4 text-sm text-red-800">
        <p>
          <strong>Backend not reachable.</strong> Double-click{" "}
          <code className="rounded bg-red-100 px-1.5 py-0.5">scripts\start.bat</code> in the
          project folder. Keep the &quot;ClearSheet Backend&quot; window open — you should see{" "}
          <code className="rounded bg-red-100 px-1.5 py-0.5">
            Uvicorn running on {appUrl}
          </code>
          .
        </p>
        <p>
          Then open{" "}
          <a href={appUrl} className="font-medium underline">
            {appUrl}
          </a>{" "}
          and refresh this page.
        </p>
        <div className="flex justify-center">
          <OpenAppLink className="inline-flex items-center justify-center rounded-xl bg-red-700 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-red-800" />
        </div>
        {onRetryConnection && (
          <button
            type="button"
            onClick={onRetryConnection}
            className="rounded-lg bg-red-700 px-4 py-2 text-sm font-medium text-white"
          >
            Retry connection
          </button>
        )}
      </div>
    );
  }

  return <CleanWizard apiReady={apiReady === true} health={health} onSignIn={onSignIn} />;
}

export function RequireAuth({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  if (loading) {
    return <div className="py-20 text-center text-sm text-slate-500">Loading account…</div>;
  }
  if (!user) return <Navigate to="/" replace />;
  return <>{children}</>;
}
