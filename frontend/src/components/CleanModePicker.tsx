import type { CleanMode, HealthResponse } from "../lib/api";

type Props = {
  mode: CleanMode;
  onChange: (mode: CleanMode) => void;
  disabled?: boolean;
  health?: HealthResponse | null;
};

export default function CleanModePicker({ mode, onChange, disabled, health }: Props) {
  const aiOn = health?.api_key_configured && health?.ai_enabled;

  const modes: { id: CleanMode; label: string; hint: string }[] = [
    { id: "standard", label: "Standard", hint: "Recommended — removes handwriting, keeps print" },
    {
      id: "deep",
      label: "Deep clean",
      hint: aiOn
        ? "OpenCV plus optional AI pass on table cells (uses OpenRouter credits)"
        : "Extra OpenCV pass on table cells — no API credits needed",
    },
    { id: "light", label: "Light clean", hint: "Minimal changes only" },
  ];

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap justify-center gap-2">
        {modes.map((m) => (
          <button
            key={m.id}
            type="button"
            disabled={disabled}
            onClick={() => onChange(m.id)}
            title={m.hint}
            className={`rounded-full px-4 py-2 text-sm font-medium transition ${
              mode === m.id
                ? "bg-indigo-600 text-white shadow-md"
                : "bg-white text-slate-600 ring-1 ring-slate-200 hover:ring-indigo-300"
            } disabled:opacity-50`}
          >
            {m.label}
          </button>
        ))}
      </div>
      {mode === "deep" && aiOn && (
        <p className="text-center text-xs text-violet-600">
          Deep mode may use {health?.model} for stubborn table ink (~$0.04/image).
        </p>
      )}
    </div>
  );
}
