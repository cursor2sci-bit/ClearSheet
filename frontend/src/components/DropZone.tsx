import { useCallback, useRef, useState, type DragEvent } from "react";
import { BACKEND_URL, isAcceptedUpload } from "../lib/api";
type Props = {
  disabled: boolean;
  onFileSelected: (file: File) => void;
};

export default function DropZone({ disabled, onFileSelected }: Props) {
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const cameraRef = useRef<HTMLInputElement>(null);

  const handleFiles = useCallback(
    (list: FileList | null) => {
      setError(null);
      if (!list?.length) return;

      const files = Array.from(list).filter(isAcceptedUpload);
      if (!files.length) {
        setError("Please upload PNG, JPEG, or PDF.");
        return;
      }

      if (files.length > 1) {
        setError("Please upload one file at a time so you can review before cleaning.");
        return;
      }

      onFileSelected(files[0]);
    },
    [onFileSelected]
  );

  const onInputChange = (list: FileList | null, input: HTMLInputElement | null) => {
    handleFiles(list);
    if (input) input.value = "";
  };

  const onDragOver = (e: DragEvent) => {
    e.preventDefault();
    if (!disabled) setIsDragging(true);
  };

  const onDragLeave = (e: DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    handleFiles(e.dataTransfer.files);
  };

  return (
    <div className="w-full">
      <div className="grid gap-4">
        <div
          role="button"
          tabIndex={disabled ? -1 : 0}
          onClick={() => !disabled && inputRef.current?.click()}
          onKeyDown={(e) => e.key === "Enter" && !disabled && inputRef.current?.click()}
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onDrop={onDrop}
          className={`group relative flex min-h-[220px] flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition-all duration-200 ${
            disabled
              ? "cursor-not-allowed border-slate-200 bg-slate-50 opacity-60"
              : isDragging
                ? "scale-[1.01] border-indigo-500 bg-indigo-50/80 shadow-lg shadow-indigo-100"
                : "cursor-pointer border-slate-300 bg-white hover:border-indigo-400 hover:bg-indigo-50/40 hover:shadow-md"
          }`}
        >
          <div
            className={`mb-4 flex h-16 w-16 items-center justify-center rounded-2xl transition-colors ${
              isDragging
                ? "bg-indigo-600 text-white"
                : "bg-indigo-100 text-indigo-600 group-hover:bg-indigo-600 group-hover:text-white"
            }`}
          >
            <svg
              xmlns="http://www.w3.org/2000/svg"
              fill="none"
              viewBox="0 0 24 24"
              strokeWidth={1.5}
              stroke="currentColor"
              className="h-8 w-8"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M3 16.5v2.25A2.25 2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75V16.5m-13.5-9L12 3m0 0 4.5 4.5M12 3v13.5"
              />
            </svg>
          </div>

          <p className="text-lg font-semibold text-slate-800">
            {disabled
              ? BACKEND_URL
                ? `Waiting for backend at ${BACKEND_URL.replace(/^https?:\/\//, "")}…`
                : "Waiting for backend…"
              : isDragging                ? "Drop your worksheet here"
                : "Drag & drop worksheet or PDF"}
          </p>
          <p className="mt-1 text-sm text-slate-500">PNG, JPEG, or PDF</p>
          <p className="mt-4 rounded-full bg-slate-100 px-3 py-1 text-xs text-slate-500">
            PDFs go through the same review steps — one page at a time
          </p>
        </div>

        <div className="grid gap-3 sm:grid-cols-1">
          <button
            type="button"
            disabled={disabled}
            onClick={() => cameraRef.current?.click()}
            className="flex min-h-[100px] flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-300 bg-white px-4 py-4 transition hover:border-indigo-400 hover:bg-indigo-50/40 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <span className="text-sm font-semibold text-slate-800">Take a photo</span>
            <span className="mt-1 text-xs text-slate-500">Mobile camera</span>
          </button>
        </div>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/jpg,application/pdf,.pdf"
        className="hidden"
        disabled={disabled}
        onChange={(e) => onInputChange(e.target.files, e.target)}
      />
      <input
        ref={cameraRef}
        type="file"
        accept="image/*,.pdf,application/pdf"
        capture="environment"
        className="hidden"
        disabled={disabled}
        onChange={(e) => onInputChange(e.target.files, e.target)}
      />

      {error && (
        <p className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{error}</p>
      )}
    </div>
  );
}
