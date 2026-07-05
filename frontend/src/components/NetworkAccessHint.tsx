import type { HealthResponse } from "../lib/api";

type Props = {
  health: HealthResponse | null | undefined;
};

/** Shows the LAN URL for opening ClearSheet on phones/tablets (same Wi‑Fi). */
export default function NetworkAccessHint({ health }: Props) {
  const lanUrl = health?.lan_app_url;
  if (!lanUrl) return null;

  const onLocalhost =
    typeof window !== "undefined" &&
    (window.location.hostname === "localhost" ||
      window.location.hostname === "127.0.0.1");

  if (!onLocalhost) return null;

  return (
    <div className="rounded-xl border border-indigo-100 bg-indigo-50 px-4 py-3 text-center text-sm text-indigo-900">
      <p className="font-medium">Use on your phone or tablet (same Wi‑Fi)</p>
      <p className="mt-1">
        Open{" "}
        <a
          href={lanUrl}
          className="break-all font-semibold text-indigo-700 underline hover:text-indigo-900"
        >
          {lanUrl}
        </a>{" "}
        in Safari or Chrome on your mobile device.
      </p>
      <p className="mt-2 text-xs text-indigo-700/80">
        PC and phone must be on the same network. If it does not load, run{" "}
        <code className="rounded bg-indigo-100 px-1">scripts\allow-lan-firewall.bat</code> once
        (Windows firewall).
      </p>
    </div>
  );
}
