import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import CleanedResultView from "./CleanedResultView";
import DropZone from "./DropZone";
import LinkifiedText from "./LinkifiedText";
import LoadingScreen from "./LoadingScreen";
import MaskEditor, { type MaskEditorHandle } from "./MaskEditor";
import NetworkAccessHint from "./NetworkAccessHint";
import OpenAppLink from "./OpenAppLink";
import SaveToLibraryPanel from "./SaveToLibraryPanel";
import {
  analyzeWorksheetBatchProgress,
  BATCH_DETECT_WAVE_SIZE,
  applyWorksheetBatchClean,
  applyWorksheetClean,
  b64ToImageFile,
  CLEAN_ESTIMATE_SEC,
  compressImageFile,
  downloadBlobUrl,
  EXPECTED_DETECT_TUNE,
  extensionForMime,
  extractPdfPages,
  isAcceptedPdf,
  maskB64ToBlob,
  saveWorksheetToLibrary,
  type ClearSheetResult,
  type HealthResponse,
  type WorksheetAnalysis,
} from "../lib/api";
import { useAuth } from "../context/AuthContext";

type Step = 1 | 2 | 3 | 4 | 5;

const STEPS = [
  { n: 1, label: "Upload" },
  { n: 2, label: "Detect" },
  { n: 3, label: "Edit" },
  { n: 4, label: "Clear" },
  { n: 5, label: "Done" },
] as const;

type PageState = {
  index: number;
  file: File;
  imageUrl: string;
  analysis: WorksheetAnalysis | null;
  maskBlob: Blob | null;
};

type WizardResult = ClearSheetResult & {
  cleanedBlob: Blob;
  sourceFile: File;
  title: string;
};

type Props = {
  apiReady: boolean;
  health?: HealthResponse | null;
  onSignIn?: () => void;
};

export default function CleanWizard({ apiReady, health, onSignIn }: Props) {
  const { user } = useAuth();
  const [step, setStep] = useState<Step>(1);
  const [folderId, setFolderId] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingMessage, setLoadingMessage] = useState("Working…");
  const [loadingPercent, setLoadingPercent] = useState(0);
  const [detectProgress, setDetectProgress] = useState<{
    completed: number;
    total: number;
    activeFrom?: number;
    activeTo?: number;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pages, setPages] = useState<PageState[]>([]);
  const [currentPage, setCurrentPage] = useState(0);
  const [sourceFile, setSourceFile] = useState<File | null>(null);
  const [title, setTitle] = useState("worksheet");
  const [result, setResult] = useState<WizardResult | null>(null);
  const [savingLibrary, setSavingLibrary] = useState(false);
  const [librarySaved, setLibrarySaved] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const maskEditorRef = useRef<MaskEditorHandle>(null);

  useEffect(() => {
    (window as Window & { __cleansheetBusy?: boolean }).__cleansheetBusy = loading || cleaning;
  }, [loading, cleaning]);

  useEffect(() => {
    if (!loading && !cleaning) return;
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, [loading, cleaning]);

  const useAi = false;

  const revokePages = useCallback((list: PageState[]) => {
    list.forEach((p) => URL.revokeObjectURL(p.imageUrl));
  }, []);

  const reset = useCallback(() => {
    if (result?.cleanedUrl) URL.revokeObjectURL(result.cleanedUrl);
    revokePages(pages);
    setStep(1);
    setPages([]);
    setCurrentPage(0);
    setSourceFile(null);
    setResult(null);
    setError(null);
    setLoadingPercent(0);
    setDetectProgress(null);
    setLibrarySaved(false);
    setFolderId(null);
    setCleaning(false);
  }, [pages, result, revokePages]);

  const runDetection = useCallback(async (pageList: PageState[]) => {
    const updated = [...pageList];
    const total = updated.length;

    setDetectProgress({ completed: 0, total });
    setLoadingMessage(
      total > 1
        ? `Detecting handwriting on ${total} pages…`
        : "Detecting handwriting…"
    );
    setLoadingPercent(8);

    const analyses = await analyzeWorksheetBatchProgress(
      updated.map((p) => p.file),
      ({ completed, total: t, activeFrom, activeTo }) => {
        setDetectProgress({ completed, total: t, activeFrom, activeTo });
        if (activeFrom !== undefined && activeTo !== undefined && activeTo > completed) {
          setLoadingMessage(`Detecting pages ${activeFrom}–${activeTo} of ${t}…`);
        } else {
          setLoadingMessage(`Detecting handwriting… ${completed} of ${t} pages done`);
        }
        setLoadingPercent(Math.round(8 + (82 * completed) / t));
      }
    );

    for (let i = 0; i < total; i++) {
      updated[i] = {
        ...updated[i],
        analysis: analyses[i],
        maskBlob: maskB64ToBlob(analyses[i].remove_mask_b64),
      };
    }
    setDetectProgress(null);

    setPages(updated);
    setLoadingPercent(100);
    setStep(3);
  }, []);

  const onFile = useCallback(
    async (f: File) => {
      (window as Window & { __cleansheetBusy?: boolean }).__cleansheetBusy = true;
      setError(null);
      setLoading(true);
      setStep(2);
      setLoadingMessage("Preparing…");
      setLoadingPercent(5);
      setLibrarySaved(false);
      if (result?.cleanedUrl) {
        URL.revokeObjectURL(result.cleanedUrl);
        setResult(null);
      }
      revokePages(pages);

      const docTitle = f.name.replace(/\.[^.]+$/, "") || "worksheet";
      setTitle(docTitle);
      setSourceFile(f);

      let pageList: PageState[] = [];
      try {
        if (isAcceptedPdf(f)) {
          setLoadingMessage("Extracting PDF pages…");
          const extracted = await extractPdfPages(f);
          if (extracted.pages.length === 0) throw new Error("PDF has no pages.");
          pageList = await Promise.all(
            extracted.pages.map(async (pg) => {
              const pageFile = b64ToImageFile(
                pg.image_b64,
                extracted.filename,
                pg.index,
                pg.mime || "image/jpeg"
              );
              const compressed = await compressImageFile(pageFile);
              return {
                index: pg.index,
                file: compressed,
                imageUrl: URL.createObjectURL(compressed),
                analysis: null,
                maskBlob: null,
              };
            })
          );
        } else {
          const compressed = await compressImageFile(f);
          pageList = [
            {
              index: 0,
              file: compressed,
              imageUrl: URL.createObjectURL(compressed),
              analysis: null,
              maskBlob: null,
            },
          ];
        }

        setPages(pageList);
        setCurrentPage(0);
        await runDetection(pageList);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Detection failed.";
        setError(msg);
        setStep(pageList.length > 0 ? 3 : 1);
      } finally {
        setLoading(false);
      }
    },
    [pages, result, revokePages, runDetection]
  );

  const onMaskChange = useCallback((pageIndex: number, blob: Blob) => {
    setPages((prev) =>
      prev.map((p, i) => (i === pageIndex ? { ...p, maskBlob: blob } : p))
    );
  }, []);

  const runClean = useCallback(async () => {
    if (!sourceFile || pages.length === 0) return;

    (window as Window & { __cleansheetBusy?: boolean }).__cleansheetBusy = true;

    const maskForPage = async (pg: PageState, pageIndex: number): Promise<Blob> => {
      if (pageIndex === currentPage && maskEditorRef.current) {
        return maskEditorRef.current.getMaskBlob();
      }
      if (pg.maskBlob) return pg.maskBlob;
      if (pg.analysis) return maskB64ToBlob(pg.analysis.remove_mask_b64);
      throw new Error(`Page ${pageIndex + 1} mask not ready — wait for detection to finish.`);
    };

    setError(null);
    setCleaning(true);
    setLoading(true);
    setStep(4);
    setLoadingMessage("Clearing handwriting…");
    setLoadingPercent(8);

    try {
      const total = pages.length;

      if (total > 1) {
        setLoadingMessage(
          `Clearing ${total} pages on server — may take several minutes. Do not close or refresh.`
        );
        setLoadingPercent(20);
        const items = await Promise.all(
          pages.map(async (pg, i) => ({
            file: pg.file,
            maskBlob: await maskForPage(pg, i),
          }))
        );
        const cleanedPdf = await applyWorksheetBatchClean(items, { useAi });
        setResult({
          originalUrl: "",
          cleanedUrl: URL.createObjectURL(cleanedPdf),
          cleanedBlob: cleanedPdf,
          cleanedMime: "application/pdf",
          remaining: null,
          limit: null,
          qualityScore: null,
          confidencePercent: null,
          confidenceDetail: null,
          aiUsed: false,
          isPdf: true,
          sourceFile,
          title,
        });
      } else {
        const pg = pages[0];
        const maskBlob = await maskForPage(pg, 0);
        const res = await applyWorksheetClean(pg.file, maskBlob, { useAi, skipPreviewUrls: true });
        if (!res.cleanedBlob?.size) {
          throw new Error("Page failed to clean.");
        }
        const mime = res.cleanedMime || res.cleanedBlob.type || "";
        if (!mime.startsWith("image/")) {
          throw new Error(`Returned invalid image (${mime || "unknown type"}).`);
        }
        setResult({
          ...res,
          cleanedUrl: URL.createObjectURL(res.cleanedBlob),
          cleanedBlob: res.cleanedBlob,
          sourceFile,
          title,
        });
      }

      setLoadingPercent(100);
      setStep(5);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Cleaning failed.";
      setError(msg);
      setStep(3);
    } finally {
      setLoading(false);
      setCleaning(false);
    }
  }, [pages, sourceFile, title, useAi, currentPage]);

  const handleSaveToLibrary = async () => {
    if (!result || librarySaved) return;
    if (!user) {
      onSignIn?.();
      return;
    }
    setSavingLibrary(true);
    setError(null);
    try {
      await saveWorksheetToLibrary(result.sourceFile, result.cleanedBlob, {
        title: result.title,
        folderId,
        originalName: result.sourceFile.name,
      });
      setLibrarySaved(true);
      setResult((prev) => (prev ? { ...prev, savedToLibrary: true } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save to library.");
    } finally {
      setSavingLibrary(false);
    }
  };

  const activePage = pages[currentPage];
  const canUpload = apiReady && !loading && step === 1;

  return (
    <div className="space-y-8">
      <nav className="flex flex-wrap justify-center gap-2">
        {STEPS.map((s) => (
          <div
            key={s.n}
            className={`rounded-full px-4 py-1.5 text-xs font-semibold ${
              step === s.n
                ? "bg-indigo-600 text-white"
                : step > s.n
                  ? "bg-indigo-100 text-indigo-700"
                  : "bg-slate-100 text-slate-400"
            }`}
          >
            {s.n}. {s.label}
          </div>
        ))}
      </nav>

      {step === 1 && !loading && (
        <section className="mx-auto max-w-2xl space-y-4">
          {health?.detect_tune_version &&
            health.detect_tune_version !== EXPECTED_DETECT_TUNE &&
            apiReady && (
              <p className="rounded-lg bg-red-50 px-3 py-2 text-center text-sm text-red-900">
                Backend detection is outdated ({health.detect_tune_version}, need{" "}
                {EXPECTED_DETECT_TUNE}). Close all terminals, run{" "}
                <code className="rounded bg-red-100 px-1">scripts\start.bat</code>, then
                hard-refresh (Ctrl+Shift+R).
              </p>
            )}
          {health?.workflow !== "detect-edit-clear" && apiReady && (
            <p className="rounded-lg bg-amber-50 px-3 py-2 text-center text-sm text-amber-900">
              Backend is running an older version — restart with{" "}
              <code className="rounded bg-amber-100 px-1">scripts\start.bat</code>, then hard-refresh
              (Ctrl+Shift+R).
            </p>
          )}
          {health?.workflow === "detect-edit-clear" &&
            health?.version &&
            !health.version.startsWith("2.4") &&
            apiReady && (
              <p className="rounded-lg bg-amber-50 px-3 py-2 text-center text-sm text-amber-900">
                Detection fix requires backend v2.4 — restart with{" "}
                <code className="rounded bg-amber-100 px-1">scripts\start.bat</code> (you have v
                {health.version}).
              </p>
            )}
          <NetworkAccessHint health={health} />
          <p className="text-center text-sm text-slate-600">
            Upload a worksheet photo or PDF. We detect handwriting first, you review and
            edit the marks, then clear them in a separate step.
          </p>
          <DropZone disabled={!canUpload} onFileSelected={onFile} />
        </section>
      )}

      {loading && (
        <LoadingScreen
          message={loadingMessage}
          percent={loadingPercent}
          pageProgress={detectProgress}
          etaSeconds={
            step === 2
              ? detectProgress && detectProgress.total > 1
                ? Math.max(
                    30,
                    Math.ceil(
                      ((detectProgress.total - detectProgress.completed) /
                        BATCH_DETECT_WAVE_SIZE) *
                        CLEAN_ESTIMATE_SEC
                    )
                  )
                : CLEAN_ESTIMATE_SEC
              : step === 4
                ? CLEAN_ESTIMATE_SEC
                : null
          }
        />
      )}

      {step === 3 && !loading && activePage?.analysis && (
        <section className="mx-auto max-w-3xl space-y-6">
          {activePage.analysis.ai_debug?.tune_version &&
            activePage.analysis.ai_debug.tune_version !== EXPECTED_DETECT_TUNE && (
              <p className="rounded-lg bg-red-50 px-3 py-2 text-center text-sm text-red-900">
                Stale detection code ({activePage.analysis.ai_debug.tune_version}) — printed
                text may be wrongly highlighted. Restart with{" "}
                <code className="rounded bg-red-100 px-1">scripts\start.bat</code>.
              </p>
            )}
          {!activePage.analysis.ai_debug?.tune_version &&
            health?.detect_tune_version !== EXPECTED_DETECT_TUNE && (
              <p className="rounded-lg bg-red-50 px-3 py-2 text-center text-sm text-red-900">
                Backend missing detection fix — restart with{" "}
                <code className="rounded bg-red-100 px-1">scripts\start.bat</code> and detect
                again.
              </p>
            )}
          <div className="rounded-xl border border-indigo-100 bg-indigo-50 px-4 py-3 text-center text-sm text-indigo-900">
            <strong>Step 3 — Review.</strong> Bright red = will be cleared. Blue = protected
            diagrams. Paint over any handwriting we missed, then click{" "}
            <strong>Clear handwriting</strong>.
          </div>

          {pages.length > 1 && (
            <div className="flex flex-wrap justify-center gap-2">
              {pages.map((p, i) => (
                <button
                  key={p.index}
                  type="button"
                  onClick={() => setCurrentPage(i)}
                  className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
                    currentPage === i
                      ? "bg-indigo-600 text-white"
                      : "bg-white border border-slate-200 text-slate-700"
                  }`}
                >
                  Page {i + 1}
                </button>
              ))}
            </div>
          )}

          <MaskEditor
            ref={maskEditorRef}
            key={activePage.index}
            imageUrl={activePage.imageUrl}
            analysis={activePage.analysis}
            onMaskChange={(blob) => onMaskChange(currentPage, blob)}
          />

          <details className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-left text-sm">
            <summary className="cursor-pointer font-medium text-slate-700">
              Detection debug output
            </summary>
            <div className="mt-3 space-y-2 text-xs text-slate-600">
              <p>
                OpenCV: {(activePage.analysis.stats.opencv_remove_pct ?? activePage.analysis.stats.to_remove_pct).toFixed(2)}%
                {" · "}
                Final mask: {activePage.analysis.stats.to_remove_pct.toFixed(2)}%
                {activePage.analysis.stats.ai_segmentation_used ? " · AI used" : " · OpenCV only"}
                {activePage.analysis.ai_debug?.tune_version && (
                  <>{" · "}{String(activePage.analysis.ai_debug.tune_version)}</>
                )}
              </p>
              {activePage.analysis.ai_debug?.model_used && (
                <p>Model: {activePage.analysis.ai_debug.model_used}</p>
              )}
              {activePage.analysis.ai_debug?.error && (
                <p className="text-red-700">AI error: {activePage.analysis.ai_debug.error}</p>
              )}
            </div>
            <textarea
              readOnly
              className="mt-3 h-48 w-full resize-y rounded-lg border border-slate-200 bg-white p-3 font-mono text-xs text-slate-800"
              value={
                activePage.analysis.ai_debug?.raw_response ??
                JSON.stringify(activePage.analysis.ai_debug ?? activePage.analysis.stats, null, 2)
              }
              onFocus={(e) => e.target.select()}
            />
            <p className="mt-2 text-xs text-slate-500">
              Copy this text and send it when reporting detection issues.
            </p>
          </details>

          <div className="flex flex-wrap justify-center gap-3">
            <button
              type="button"
              onClick={runClean}
              disabled={cleaning}
              className="rounded-xl bg-indigo-600 px-8 py-3 font-semibold text-white disabled:opacity-50"
            >
              Clear handwriting
            </button>
            <button type="button" onClick={reset} className="rounded-xl border px-6 py-3 text-sm">
              Start over
            </button>
          </div>
        </section>
      )}

      {result && !loading && step === 5 && (
        <section className="space-y-6">
          <div className="rounded-xl border border-emerald-100 bg-emerald-50 px-4 py-3 text-center text-sm text-emerald-900">
            <strong>Done.</strong> Handwriting removed — printed questions preserved.
          </div>

          <CleanedResultView
            cleanedUrl={result.cleanedUrl}
            isPdf={result.isPdf}
            onLoadError={() =>
              setError("Cleaned image failed to load — try Download or run Clear again.")
            }
          />

          {user && !librarySaved && (
            <SaveToLibraryPanel
              enabled
              onEnabledChange={() => {}}
              folderId={folderId}
              onFolderIdChange={setFolderId}
              folderPickerOnly
            />
          )}

          {librarySaved && (
            <p className="text-center text-sm text-emerald-700">
              Saved to library.{" "}
              <Link to="/library" className="underline">
                View library
              </Link>
            </p>
          )}

          <div className="flex flex-wrap justify-center gap-3">
            <button
              type="button"
              onClick={() =>
                downloadBlobUrl(
                  result.cleanedUrl,
                  `${result.title || "cleansheet"}.${extensionForMime(result.cleanedMime)}`
                )
              }
              className="rounded-xl bg-indigo-600 px-8 py-3 font-semibold text-white"
            >
              Download
            </button>
            {!librarySaved && (
              <button
                type="button"
                onClick={handleSaveToLibrary}
                disabled={savingLibrary}
                className="rounded-xl border border-indigo-300 bg-white px-8 py-3 font-semibold text-indigo-700 disabled:opacity-50"
              >
                {savingLibrary
                  ? "Saving…"
                  : user
                    ? "Add to library"
                    : "Sign in to save to library"}
              </button>
            )}
            <button type="button" onClick={reset} className="rounded-xl border px-6 py-3 text-sm">
              Clean another
            </button>
          </div>
        </section>
      )}

      {error && (
        <div className="mx-auto max-w-xl space-y-3">
          <p className="rounded-xl bg-red-50 px-4 py-3 text-center text-sm text-red-700">
            <LinkifiedText text={error} linkClassName="font-semibold text-indigo-700 underline" />
          </p>
          {(error.includes("Could not reach") ||
            error.includes("not responding") ||
            error.includes("Backend")) && (
            <div className="flex justify-center">
              <OpenAppLink label="Open ClearSheet in browser" />
            </div>
          )}
          {step === 1 && !loading && (
            <p className="text-center text-sm text-slate-600">Upload again to retry.</p>
          )}
        </div>
      )}
    </div>
  );
}
