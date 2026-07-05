import { Link } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import type { HealthResponse } from "../lib/api";
import { APP_VERSION } from "../version";
type Props = {
  apiReady: boolean | null;
  health: HealthResponse | null;
  onSignIn: () => void;
};

export default function Header({ apiReady, health, onSignIn }: Props) {
  const { user, logout } = useAuth();

  const aiReady = health?.api_key_configured && health?.ai_enabled;

  return (
    <header className="relative overflow-hidden border-b border-indigo-100 bg-white">
      <div className="pointer-events-none absolute inset-0 bg-gradient-to-br from-indigo-50 via-white to-violet-50" />
      <div className="relative mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-8">
        <div>
          <Link to="/" className="block">
            <div className="mb-2 inline-flex items-center gap-2 rounded-full bg-indigo-100 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-indigo-700">
              Worksheet cleaner
            </div>
            <h1 className="bg-gradient-to-r from-indigo-700 to-violet-600 bg-clip-text text-3xl font-bold tracking-tight text-transparent sm:text-4xl">
              ClearSheet
              <span className="ml-2 align-middle text-lg font-semibold text-indigo-500 sm:text-xl">
                v{APP_VERSION}
              </span>
            </h1>          </Link>
          <p className="mt-2 max-w-xl text-base text-slate-600">
            Turn finished worksheets into clean revision copies — single photos, batch images, or
            full PDF workbooks.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {user && (
            <>
              <span className="hidden text-xs text-slate-500 sm:inline">
                {user.pages_used}/{user.pages_limit} pages this month
              </span>
              <Link
                to="/library"
                className="rounded-full bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 ring-1 ring-indigo-200 hover:bg-indigo-100"
              >
                Library
              </Link>
              <span className="text-sm text-slate-600">{user.name || user.email}</span>
              <button
                type="button"
                onClick={logout}
                className="rounded-full px-3 py-1.5 text-xs font-medium text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
              >
                Sign out
              </button>
            </>
          )}
          {!user && (
            <button
              type="button"
              onClick={onSignIn}
              className="rounded-full bg-indigo-600 px-4 py-1.5 text-xs font-medium text-white hover:bg-indigo-700"
            >
              Sign in
            </button>
          )}
          {aiReady && (
            <span
              className="hidden items-center gap-2 rounded-full bg-violet-50 px-3 py-1 text-xs font-medium text-violet-700 ring-1 ring-violet-200 sm:inline-flex"
              title={`Deep clean AI: ${health?.model}`}
            >
              AI on
            </span>
          )}
          {health?.api_key_configured && !health?.ai_enabled && (
            <span className="hidden text-xs text-slate-400 sm:inline">AI off (OpenCV only)</span>
          )}
          {apiReady === true && (
            <span className="inline-flex items-center gap-2 rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200">
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              Ready
            </span>
          )}
          {apiReady === false && (
            <span className="inline-flex items-center gap-2 rounded-full bg-amber-50 px-3 py-1 text-xs font-medium text-amber-800 ring-1 ring-amber-200">
              Offline
            </span>
          )}
        </div>
      </div>
    </header>
  );
}
