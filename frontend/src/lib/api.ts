/** Strip trailing slash from a backend base URL. */
function normalizeBackendUrl(raw: string | undefined): string {
  return raw?.replace(/\/$/, "") ?? "";
}

/** Default when no env var and no browser origin (docs / error messages). */
export const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";

/**
 * Backend base URL from `VITE_BACKEND_URL` (falls back to legacy `VITE_API_URL`).
 * Empty string = same-origin `/api` (Vite proxy in dev, or backend serving the built UI).
 */
export const BACKEND_URL = normalizeBackendUrl(
  import.meta.env.VITE_BACKEND_URL || import.meta.env.VITE_API_URL
);

/** @deprecated Prefer `BACKEND_URL` */
export const API_BASE = BACKEND_URL;

/** Primary app URL on this PC — use `appOrigin()` in the browser when possible. */
export const APP_URL = DEFAULT_BACKEND_URL;

/** Resolved backend origin for links and error messages. */
export function appOrigin(): string {
  if (BACKEND_URL) return BACKEND_URL;
  if (typeof window !== "undefined" && window.location?.origin) {
    return window.location.origin;
  }
  return DEFAULT_BACKEND_URL;
}

/** Build an absolute API path (upload, health, etc.). */
export function apiUrl(path: string): string {
  const p = path.startsWith("/") ? path : `/${path}`;
  return `${BACKEND_URL}${p}`;
}

/** Typical OpenCV clean per page — used for honest progress/ETA. */
export const CLEAN_ESTIMATE_SEC = 30;

const REQUEST_TIMEOUT_MS = 600_000;
const APPLY_TIMEOUT_MS = 600_000;
const ANALYZE_TIMEOUT_MS = 600_000;
/** Multi-page OpenCV batch — allow enough time for large PDFs. */
const BATCH_ANALYZE_MAX_MS = 1_800_000;
/** Pages per detect request (smaller uploads, fits within long timeout). */
export const BATCH_DETECT_WAVE_SIZE = 3;
/** Backend parallel workers (health pdf_parallel_workers). */
export const BATCH_PARALLEL_WORKERS = 6;

export type DetectProgress = {
  completed: number;
  total: number;
  percent: number;
  /** Pages currently being processed in this wave (inclusive). */
  activeFrom?: number;
  activeTo?: number;
};

function batchAnalyzeTimeoutMs(pageCount: number): number {
  if (pageCount <= 0) return 60_000;
  // Real exam pages can take several minutes each; never cap below 30 min.
  return BATCH_ANALYZE_MAX_MS;
}

// #region agent log
function debugDetectLog(
  message: string,
  data: Record<string, unknown>,
  hypothesisId: string
): void {
  fetch("http://127.0.0.1:7491/ingest/5749a8b2-d9f9-4521-81d7-257e59414572", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Debug-Session-Id": "d8083a",
    },
    body: JSON.stringify({
      sessionId: "d8083a",
      location: "api.ts:detect",
      message,
      data,
      hypothesisId,
      timestamp: Date.now(),
    }),
  }).catch(() => {});
}
// #endregion
const TOKEN_KEY = "clearsheet_token";

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string | null) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

export function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export type CleanMode = "light" | "standard" | "deep";

export type UserProfile = {
  id: number;
  email: string;
  name: string;
  tier: string;
  pages_used: number;
  pages_limit: number;
  org_id: number | null;
};

export type AuthResponse = {
  access_token: string;
  token_type: string;
  user: UserProfile;
};

export type Folder = {
  id: number;
  name: string;
  created_at: string;
};

export type WorksheetMeta = {
  id: number;
  title: string;
  folder_id: number | null;
  quality_score: number;
  created_at: string;
};

export type ClearSheetResult = {
  originalUrl: string;
  cleanedUrl: string;
  cleanedBlob?: Blob;
  cleanedMime: string;
  remaining: number | null;
  limit: number | null;
  qualityScore: number | null;
  confidencePercent: number | null;
  confidenceDetail: string | null;
  aiUsed?: boolean;
  isPdf?: boolean;
  savedToLibrary?: boolean;
};

export type ClearSheetOptions = {
  mode?: CleanMode;
  saveToLibrary?: boolean;
  folderId?: number | null;
};

export const EXPECTED_DETECT_TUNE = "tune-v33";

export type HealthResponse = {
  status: string;
  app: string;
  detect_tune_version?: string;
  opencv_ready?: boolean;
  api_key_configured: boolean;
  ai_provider?: string | null;
  ai_enabled?: boolean;
  model: string;
  image_fallback_model?: string;
  max_upload_mb?: number;
  max_pdf_pages?: number;
  daily_page_limit?: number;
  version?: string;
  app_version?: string;
  workflow?: string;
  lan_ip?: string | null;
  lan_app_url?: string | null;
};

export type JobStatus = {
  id: string;
  status: string;
  total_pages: number;
  completed_pages: number;
  error: string | null;
  download_ready: boolean;
};

const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/jpg"];
const PDF_TYPES = ["application/pdf", "application/x-pdf", "application/vnd.adobe.pdf"];
const MAX_DIMENSION = 1600;
const JPEG_QUALITY = 0.85;

export function isAcceptedImage(file: File): boolean {
  return ACCEPTED_TYPES.includes(file.type);
}

export function isAcceptedPdf(file: File): boolean {
  const name = file.name.toLowerCase();
  if (name.endsWith(".pdf")) return true;
  const type = (file.type || "").toLowerCase();
  if (!type || type === "application/octet-stream") return name.endsWith(".pdf");
  return PDF_TYPES.includes(type) || type.includes("pdf");
}

export function isAcceptedUpload(file: File): boolean {
  return isAcceptedImage(file) || isAcceptedPdf(file);
}

export async function compressImageFile(file: File): Promise<File> {
  if (!file.type.startsWith("image/") || file.type === "image/gif") {
    return file;
  }

  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(file);

    img.onload = () => {
      URL.revokeObjectURL(url);

      let { width, height } = img;
      if (width > MAX_DIMENSION || height > MAX_DIMENSION) {
        const ratio = Math.min(MAX_DIMENSION / width, MAX_DIMENSION / height);
        width = Math.round(width * ratio);
        height = Math.round(height * ratio);
      }

      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        resolve(file);
        return;
      }

      ctx.drawImage(img, 0, 0, width, height);
      canvas.toBlob(
        (blob) => {
          if (!blob) {
            resolve(file);
            return;
          }
          const compressed = new File(
            [blob],
            file.name.replace(/\.[^.]+$/, ".jpg"),
            { type: "image/jpeg", lastModified: Date.now() }
          );
          resolve(compressed.size < file.size ? compressed : file);
        },
        "image/jpeg",
        JPEG_QUALITY
      );
    };

    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Could not read image for compression."));
    };

    img.src = url;
  });
}

function abortAfterMs(controller: AbortController, ms: number, message: string): number {
  return window.setTimeout(() => {
    controller.abort(new DOMException(message, "TimeoutError"));
  }, ms);
}

function isAbortError(err: unknown): boolean {
  if (err instanceof DOMException) {
    return err.name === "AbortError" || err.name === "TimeoutError";
  }
  return err instanceof Error && err.name === "AbortError";
}

function rethrowFetchError(err: unknown, timeoutMessage: string): never {
  if (isAbortError(err)) {
    throw new Error(timeoutMessage);
  }
  if (err instanceof TypeError) {
    throw new Error(
      `Could not reach the server. Open ${appOrigin()} after running scripts\\start.bat (keep both terminal windows open).`
    );
  }
  throw err;
}

export function b64ToBlob(b64: string, mime = "image/png"): Blob {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

async function parseError(response: Response): Promise<string> {
  let detail = "Processing failed.";
  const text = await response.text();
  if (text) {
    try {
      const data = JSON.parse(text) as { detail?: string };
      if (typeof data.detail === "string") detail = data.detail;
      else detail = text.slice(0, 500);
    } catch {
      detail = text.slice(0, 500);
    }
  }
  if (
    detail.includes("402") ||
    detail.includes("insufficient_quota") ||
    detail.toLowerCase().includes("points")
  ) {
    return "Cleaning runs locally without AI quota. Use Standard mode, or restart the backend.";
  }
  return detail;
}

function parseResultHeaders(response: Response) {
  const confidencePercent = parseOptionalHeader(
    response.headers.get("X-Confidence-Percent") ?? response.headers.get("X-Quality-Score")
  );
  return {
    remaining: parseOptionalHeader(response.headers.get("X-Pages-Remaining")),
    limit: parseOptionalHeader(response.headers.get("X-Daily-Limit")),
    qualityScore: confidencePercent,
    confidencePercent,
    confidenceDetail: response.headers.get("X-Confidence-Detail"),
  };
}

export async function register(
  email: string,
  password: string,
  name: string
): Promise<AuthResponse> {
  const response = await fetch(apiUrl("/api/auth/register"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password, name }),
  });
  if (!response.ok) throw new Error(await parseError(response));
  const data = (await response.json()) as AuthResponse;
  setToken(data.access_token);
  return data;
}

export async function login(email: string, password: string): Promise<AuthResponse> {
  const response = await fetch(apiUrl("/api/auth/login"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!response.ok) throw new Error(await parseError(response));
  const data = (await response.json()) as AuthResponse;
  setToken(data.access_token);
  return data;
}

export async function getMe(): Promise<UserProfile> {
  const response = await fetch(apiUrl("/api/auth/me"), { headers: authHeaders() });
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<UserProfile>;
}

export function logout() {
  setToken(null);
}

export async function listFolders(): Promise<Folder[]> {
  const response = await fetch(apiUrl("/api/library/folders"), { headers: authHeaders() });
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<Folder[]>;
}

export async function createFolder(name: string): Promise<Folder> {
  const response = await fetch(apiUrl("/api/library/folders"), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ name }),
  });
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<Folder>;
}

export async function updateFolder(id: number, name: string): Promise<Folder> {
  const response = await fetch(apiUrl(`/api/library/folders/${id}`), {
    method: "PATCH",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ name }),
  });
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<Folder>;
}

export async function deleteFolder(id: number): Promise<void> {
  const response = await fetch(apiUrl(`/api/library/folders/${id}`), {
    method: "DELETE",
    headers: authHeaders(),
  });
  if (!response.ok) throw new Error(await parseError(response));
}

export async function listWorksheets(
  folderId?: number | null,
  q?: string
): Promise<WorksheetMeta[]> {
  const params = new URLSearchParams();
  if (folderId != null) params.set("folder_id", String(folderId));
  if (q?.trim()) params.set("q", q.trim());
  const qs = params.toString();
  const response = await fetch(
    apiUrl(`/api/library/worksheets${qs ? `?${qs}` : ""}`),
    { headers: authHeaders() }
  );
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<WorksheetMeta[]>;
}

export async function updateWorksheet(
  id: number,
  data: { title?: string; folder_id?: number | null }
): Promise<WorksheetMeta> {
  const body: Record<string, unknown> = {};
  if (data.title !== undefined) body.title = data.title;
  if (data.folder_id !== undefined) body.folder_id = data.folder_id ?? 0;
  const response = await fetch(apiUrl(`/api/library/worksheets/${id}`), {
    method: "PATCH",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<WorksheetMeta>;
}

export async function deleteWorksheet(id: number): Promise<void> {
  const response = await fetch(apiUrl(`/api/library/worksheets/${id}`), {
    method: "DELETE",
    headers: authHeaders(),
  });
  if (!response.ok) throw new Error(await parseError(response));
}

export async function saveWorksheetToLibrary(
  original: File | Blob,
  cleaned: Blob,
  options: { title?: string; folderId?: number | null; originalName?: string } = {}
): Promise<WorksheetMeta> {
  const { title = "worksheet", folderId = null, originalName = "original.jpg" } = options;
  const formData = new FormData();
  const origFile =
    original instanceof File
      ? original
      : new File([original], originalName, {
          type: originalName.endsWith(".pdf") ? "application/pdf" : "image/jpeg",
        });
  const cleanName = cleaned.type.includes("pdf") ? "cleaned.pdf" : "cleaned.jpg";
  formData.append("original", origFile);
  formData.append("cleaned", new File([cleaned], cleanName, { type: cleaned.type || "image/jpeg" }));
  formData.append("title", title);
  if (folderId != null) formData.append("folder_id", String(folderId));

  const response = await fetch(apiUrl("/api/library/worksheets"), {
    method: "POST",
    headers: authHeaders(),
    body: formData,
  });
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<WorksheetMeta>;
}

export async function fetchWorksheetAsset(
  id: number,
  kind: "original" | "cleaned" | "thumbnail"
): Promise<Blob> {
  const response = await fetch(apiUrl(`/api/library/worksheets/${id}/${kind}`), {
    headers: authHeaders(),
  });
  if (!response.ok) throw new Error(await parseError(response));
  return response.blob();
}

export async function exportWorksheetsPdf(ids: number[]): Promise<Blob> {
  const response = await fetch(apiUrl("/api/library/export/pdf"), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ worksheet_ids: ids }),
  });
  if (!response.ok) throw new Error(await parseError(response));
  return response.blob();
}

export type PdfPageExtract = {
  index: number;
  image_b64: string;
  mime: string;
};

export type PdfExtractResult = {
  page_count: number;
  filename: string;
  pages: PdfPageExtract[];
};

export async function extractPdfPages(file: File): Promise<PdfExtractResult> {
  const formData = new FormData();
  formData.append("file", file, file.name || "worksheet.pdf");
  const controller = new AbortController();
  const timeout = abortAfterMs(
    controller,
    REQUEST_TIMEOUT_MS,
    "PDF extraction timed out. Try a smaller PDF."
  );
  let response: Response;
  try {
    response = await fetch(apiUrl("/api/clear-sheet/pdf/extract"), {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
  } catch (err) {
    rethrowFetchError(err, "PDF extraction timed out. Try a smaller PDF.");
  } finally {
    window.clearTimeout(timeout);
  }
  if (response.status === 404 || response.status === 405) {
    throw new Error(
      "PDF extract is unavailable — restart the app with scripts\\start.bat so the backend loads the latest code."
    );
  }
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<PdfExtractResult>;
}

export async function assembleCleanedPdf(blobs: Blob[]): Promise<Blob> {
  const formData = new FormData();
  blobs.forEach((blob, i) => {
    formData.append("files", blob, `page-${i + 1}.jpg`);
  });
  const controller = new AbortController();
  const timeout = abortAfterMs(
    controller,
    REQUEST_TIMEOUT_MS,
    "PDF assembly timed out — try fewer pages or restart the app."
  );
  try {
    const response = await fetch(apiUrl("/api/clear-sheet/assemble-pdf"), {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(await parseError(response));
    const pdfBlob = await response.blob();
    if (pdfBlob.size < 256) {
      throw new Error("PDF assembly returned an empty file.");
    }
    const buf = await pdfBlob.arrayBuffer();
    const header = new TextDecoder().decode(new Uint8Array(buf.slice(0, 5)));
    if (!header.startsWith("%PDF")) {
      throw new Error("PDF assembly returned an invalid file.");
    }
    return pdfBlob.type === "application/pdf"
      ? pdfBlob
      : new Blob([buf], { type: "application/pdf" });
  } finally {
    window.clearTimeout(timeout);
  }
}

export function b64ToImageFile(
  b64: string,
  name: string,
  index: number,
  mime = "image/jpeg"
): File {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const ext = mime.includes("png") ? "png" : "jpg";
  const safeName = name.replace(/\.pdf$/i, "") || "worksheet";
  return new File([bytes], `${safeName}-page-${index + 1}.${ext}`, { type: mime });
}

export type AiDebugInfo = {
  model_used?: string;
  raw_response?: string;
  parsed?: unknown;
  protect_boxes?: number;
  remove_boxes?: number;
  merged_remove_pct?: number;
  error?: string;
  opencv_remove_pct?: number;
  final_remove_pct?: number;
  ai_ran?: boolean;
  tune_version?: string;
  print_scrub_success?: boolean;
  on_hard_px?: number;
};

export type WorksheetAnalysis = {
  width: number;
  height: number;
  remove_mask_b64: string;
  diagram_mask_b64: string;
  preview_b64: string;
  stats: {
    printed_pct: number;
    handwriting_pct: number;
    diagram_pct: number;
    to_remove_pct: number;
    has_diagrams: boolean;
    ai_segmentation_used?: boolean;
    opencv_remove_pct?: number;
  };
  ai_debug?: AiDebugInfo | null;
};

export function maskB64ToBlob(b64: string, mime = "image/png"): Blob {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

export async function analyzeWorksheet(file: File): Promise<WorksheetAnalysis> {
  const formData = new FormData();
  formData.append("file", file);
  const controller = new AbortController();
  const timeout = abortAfterMs(
    controller,
    ANALYZE_TIMEOUT_MS,
    "Handwriting detection timed out. Try a smaller image."
  );
  try {
    const response = await fetch(apiUrl("/api/clear-sheet/analyze"), {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(await parseError(response));
    const analysis = (await response.json()) as WorksheetAnalysis;
    return analysis;
  } catch (err) {
    rethrowFetchError(err, "Handwriting detection timed out. Try a smaller image.");
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function analyzeWorksheetBatch(files: File[]): Promise<WorksheetAnalysis[]> {
  const formData = new FormData();
  files.forEach((file, i) => {
    formData.append("files", file, file.name || `page-${i + 1}.jpg`);
  });
  const controller = new AbortController();
  const timeoutMs = batchAnalyzeTimeoutMs(files.length);
  debugDetectLog(
    "batch_start",
    { pageCount: files.length, timeoutMs },
    "H1"
  );
  const started = Date.now();
  const timeout = abortAfterMs(
    controller,
    timeoutMs,
    `Detection timed out for ${files.length} pages — try fewer pages or restart the app.`
  );
  try {
    const response = await fetch(apiUrl("/api/clear-sheet/analyze-batch"), {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(await parseError(response));
    const data = (await response.json()) as { pages: WorksheetAnalysis[]; page_count: number };
    debugDetectLog(
      "batch_done",
      { pageCount: files.length, elapsedMs: Date.now() - started },
      "H2"
    );
    return data.pages;
  } catch (err) {
    debugDetectLog(
      "batch_fail",
      {
        pageCount: files.length,
        elapsedMs: Date.now() - started,
        aborted: isAbortError(err),
      },
      "H3"
    );
    rethrowFetchError(
      err,
      `Detection timed out for ${files.length} pages — try fewer pages or restart the app.`
    );
  } finally {
    window.clearTimeout(timeout);
  }
}

/** Detect multiple pages in waves with live progress (parallel OpenCV, no vision API). */
export async function analyzeWorksheetBatchProgress(
  files: File[],
  onProgress?: (progress: DetectProgress) => void
): Promise<WorksheetAnalysis[]> {
  const total = files.length;
  if (total === 0) return [];

  const results: WorksheetAnalysis[] = new Array(total);
  let completed = 0;
  onProgress?.({ completed: 0, total, percent: 0 });

  for (let offset = 0; offset < total; offset += BATCH_DETECT_WAVE_SIZE) {
    const chunk = files.slice(offset, offset + BATCH_DETECT_WAVE_SIZE);
    const activeFrom = offset + 1;
    const activeTo = offset + chunk.length;
    onProgress?.({
      completed,
      total,
      percent: Math.round((completed / total) * 100),
      activeFrom,
      activeTo,
    });
    const chunkResults = await analyzeWorksheetBatch(chunk);
    for (let i = 0; i < chunkResults.length; i++) {
      results[offset + i] = chunkResults[i];
    }
    completed = offset + chunkResults.length;
    onProgress?.({
      completed,
      total,
      percent: Math.round((completed / total) * 100),
    });
  }
  return results;
}

export type CleanProgress = {
  percent: number;
  message?: string;
  etaSeconds?: number | null;
};

function estimateCleanMs(file: File, useAi: boolean): number {
  const mb = file.size / (1024 * 1024);
  const baseSec = useAi ? 60 : CLEAN_ESTIMATE_SEC;
  return (baseSec + mb * 3) * 1000;
}

function xhrPostProcess(
  url: string,
  formData: FormData,
  headers: Record<string, string>,
  options: {
    useAi: boolean;
    file: File;
    timeoutMs: number;
    onProgress?: (p: CleanProgress) => void;
  }
): Promise<{ blob: Blob; headers: Headers }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const estTotal = estimateCleanMs(options.file, options.useAi);
    const procCap = 82;
    let uploadFinished = false;
    let processStartedAt: number | null = null;

    const report = (
      percent: number,
      message?: string,
      etaSeconds?: number | null | undefined
    ) => {
      const clamped = Math.min(99, Math.max(0, Math.round(percent)));
      options.onProgress?.({ percent: clamped, message, etaSeconds });
    };

    const tick = window.setInterval(() => {
      if (!uploadFinished || processStartedAt == null) return;
      const procElapsed = Date.now() - processStartedAt;
      if (procElapsed < estTotal) {
        const ratio = procElapsed / estTotal;
        const pct = 12 + ratio * (procCap - 12);
        const eta = Math.max(1, Math.ceil((estTotal - procElapsed) / 1000));
        report(pct, "Removing handwriting…", eta);
        return;
      }
      const overtime = procElapsed - estTotal;
      const creep = Math.min(1, overtime / 120_000);
      const pct = procCap + creep * (95 - procCap);
      report(pct, "Still cleaning…", null);
    }, 500);

    const timeout = window.setTimeout(() => {
      xhr.abort();
    }, options.timeoutMs);

    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable && e.total > 0) {
        const uploadPct = (e.loaded / e.total) * 10;
        options.onProgress?.({
          percent: Math.round(2 + uploadPct),
          message: "Uploading…",
          etaSeconds: CLEAN_ESTIMATE_SEC,
        });
      }
    });
    xhr.upload.addEventListener("loadend", () => {
      uploadFinished = true;
      processStartedAt = Date.now();
      options.onProgress?.({
        percent: 12,
        message: "Detecting handwriting…",
        etaSeconds: CLEAN_ESTIMATE_SEC,
      });
    });

    xhr.addEventListener("load", async () => {
      window.clearInterval(tick);
      window.clearTimeout(timeout);
      if (xhr.status >= 200 && xhr.status < 300) {
        report(100, "Done", 0);
        const resHeaders = new Headers();
        const raw = xhr.getAllResponseHeaders().trim();
        if (raw) {
          raw.split(/[\r\n]+/).forEach((line) => {
            const idx = line.indexOf(":");
            if (idx > 0) {
              resHeaders.set(line.slice(0, idx).trim(), line.slice(idx + 1).trim());
            }
          });
        }
        resolve({ blob: xhr.response as Blob, headers: resHeaders });
        return;
      }
      const errBlob = xhr.response as Blob;
      let detail = `Server error (${xhr.status})`;
      try {
        const text = await errBlob.text();
        if (text) {
          const data = JSON.parse(text) as { detail?: string };
          if (typeof data.detail === "string") detail = data.detail;
          else detail = text.slice(0, 500);
        }
      } catch {
        /* keep default */
      }
      reject(new Error(detail));
    });

    xhr.addEventListener("error", () => {
      window.clearInterval(tick);
      window.clearTimeout(timeout);
      reject(new Error("Could not reach the server."));
    });

    xhr.addEventListener("abort", () => {
      window.clearInterval(tick);
      window.clearTimeout(timeout);
      reject(new DOMException("Cleaning timed out on the server.", "TimeoutError"));
    });

    xhr.open("POST", url);
    Object.entries(headers).forEach(([k, v]) => xhr.setRequestHeader(k, v));
    xhr.responseType = "blob";
    xhr.send(formData);
  });
}

export async function processWorksheet(
  file: File,
  options: { useAi?: boolean; onProgress?: (p: CleanProgress) => void } = {}
): Promise<ClearSheetResult> {
  const { useAi = false, onProgress } = options;
  const formData = new FormData();
  formData.append("file", file);
  formData.append("use_ai", String(useAi));

  try {
    const { blob, headers } = await xhrPostProcess(
      apiUrl("/api/clear-sheet/process"),
      formData,
      authHeaders(),
      {
        useAi,
        file,
        timeoutMs: useAi ? APPLY_TIMEOUT_MS : REQUEST_TIMEOUT_MS,
        onProgress,
      }
    );

    if (!blob.size) throw new Error("Server returned an empty image.");

    const confidencePercent = parseFloat(headers.get("X-Confidence-Percent") || "0");
    const confidenceDetail = headers.get("X-Confidence-Detail") || "";
    const aiUsed = headers.get("X-AI-Used") === "true";

    return {
      originalUrl: "",
      cleanedUrl: URL.createObjectURL(blob),
      cleanedBlob: blob,
      cleanedMime: blob.type || "image/jpeg",
      remaining: parseInt(headers.get("X-Pages-Remaining") || "0", 10) || null,
      limit: parseInt(headers.get("X-Daily-Limit") || "0", 10) || null,
      qualityScore: confidencePercent || null,
      confidencePercent: confidencePercent || null,
      confidenceDetail,
      aiUsed,
    };
  } catch (err) {
    rethrowFetchError(err, "Cleaning timed out — try a smaller image or restart the app.");
  }
}

export async function processWorksheetPdf(
  file: File,
  options: { useAi?: boolean } = {}
): Promise<ClearSheetResult> {
  const { useAi = true } = options;
  const formData = new FormData();
  formData.append("file", file, file.name || "worksheet.pdf");
  formData.append("use_ai", String(useAi));

  const controller = new AbortController();
  const timeout = abortAfterMs(
    controller,
    useAi ? APPLY_TIMEOUT_MS * 2 : REQUEST_TIMEOUT_MS * 2,
    "PDF cleaning timed out. Try a smaller file or fewer pages."
  );

  try {
    const response = await fetch(apiUrl("/api/clear-sheet/process-pdf"), {
      method: "POST",
      headers: authHeaders(),
      body: formData,
      signal: controller.signal,
    });
    if (response.status === 404 || response.status === 405) {
      throw new Error(
        "Fast PDF cleaning is unavailable — restart the app with scripts\\start.bat."
      );
    }
    if (!response.ok) throw new Error(await parseError(response));

    const cleanedBlob = await response.blob();
    const aiUsed = response.headers.get("X-AI-Used") === "true";

    return {
      originalUrl: "",
      cleanedUrl: URL.createObjectURL(cleanedBlob),
      cleanedBlob,
      cleanedMime: "application/pdf",
      remaining: parseInt(response.headers.get("X-Pages-Remaining") || "0", 10) || null,
      limit: parseInt(response.headers.get("X-Daily-Limit") || "0", 10) || null,
      qualityScore: null,
      confidencePercent: null,
      confidenceDetail: null,
      aiUsed,
      isPdf: true,
    };
  } catch (err) {
    rethrowFetchError(err, "PDF cleaning timed out.");
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function applyWorksheetClean(
  file: File,
  maskBlob?: Blob | null,
  options: {
    useAi?: boolean;
    saveToLibrary?: boolean;
    folderId?: number | null;
    skipPreviewUrls?: boolean;
  } = {}
): Promise<ClearSheetResult> {
  const { useAi = false, saveToLibrary = false, folderId = null, skipPreviewUrls = false } =
    options;
  const originalUrl = skipPreviewUrls ? "" : URL.createObjectURL(file);
  const formData = new FormData();
  formData.append("file", file);
  if (maskBlob) {
    formData.append("mask", maskBlob, "mask.png");
  }
  formData.append("use_ai", String(useAi));
  if (saveToLibrary) formData.append("save_to_library", "true");
  if (folderId != null) formData.append("folder_id", String(folderId));

  const controller = new AbortController();
  const timeout = abortAfterMs(
    controller,
    useAi ? APPLY_TIMEOUT_MS : REQUEST_TIMEOUT_MS,
    useAi
      ? "Cleaning timed out (AI can be slow). Try again with AI off or a smaller image."
      : "Clearing timed out — try a smaller image or restart the app."
  );

  try {
    const response = await fetch(apiUrl("/api/clear-sheet/apply"), {
      method: "POST",
      headers: authHeaders(),
      body: formData,
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(await parseError(response));

    const contentType = (response.headers.get("content-type") || "").split(";")[0].trim();
    if (contentType && !contentType.startsWith("image/")) {
      const errText = await response.text();
      throw new Error(errText.slice(0, 200) || "Server returned a non-image response.");
    }

    const cleanedBlob = await response.blob();
    if (cleanedBlob.size < 128) {
      throw new Error("Server returned an empty cleaned image.");
    }
    const cleanedUrl = skipPreviewUrls ? "" : URL.createObjectURL(cleanedBlob);
    const confidencePercent = parseFloat(response.headers.get("X-Confidence-Percent") || "0");
    const confidenceDetail = response.headers.get("X-Confidence-Detail") || "";
    const aiUsed = response.headers.get("X-AI-Used") === "true";

    return {
      originalUrl,
      cleanedUrl,
      cleanedBlob,
      cleanedMime: cleanedBlob.type || "image/jpeg",
      remaining: parseInt(response.headers.get("X-Pages-Remaining") || "0", 10) || null,
      limit: parseInt(response.headers.get("X-Daily-Limit") || "0", 10) || null,
      qualityScore: confidencePercent,
      confidencePercent,
      confidenceDetail,
      aiUsed,
      savedToLibrary: saveToLibrary && !!getToken(),
    };
  } catch (err) {
    if (originalUrl) URL.revokeObjectURL(originalUrl);
    rethrowFetchError(
      err,
      "Clearing timed out — try a smaller image or restart the app."
    );
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function applyWorksheetBatchClean(
  items: { file: File; maskBlob: Blob }[],
  options: { useAi?: boolean } = {}
): Promise<Blob> {
  const { useAi = false } = options;
  const formData = new FormData();
  for (const item of items) {
    formData.append("files", item.file);
  }
  for (const item of items) {
    formData.append("masks", item.maskBlob, "mask.png");
  }
  formData.append("use_ai", String(useAi));

  const controller = new AbortController();
  const timeout = abortAfterMs(
    controller,
    REQUEST_TIMEOUT_MS,
    "Batch cleaning timed out — try fewer pages or restart the app."
  );

  try {
    const response = await fetch(apiUrl("/api/clear-sheet/apply-batch"), {
      method: "POST",
      headers: authHeaders(),
      body: formData,
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(await parseError(response));

    const pdfBlob = await response.blob();
    const buf = await pdfBlob.arrayBuffer();
    const header = new TextDecoder().decode(new Uint8Array(buf.slice(0, 5)));
    if (pdfBlob.size < 256 || !header.startsWith("%PDF")) {
      throw new Error("Batch cleaning returned an invalid PDF.");
    }
    return pdfBlob.type === "application/pdf"
      ? pdfBlob
      : new Blob([buf], { type: "application/pdf" });
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function clearSheet(
  file: File,
  mode: CleanMode = "standard",
  options: Omit<ClearSheetOptions, "mode"> = {}
): Promise<ClearSheetResult> {
  const { saveToLibrary = false, folderId = null } = options;
  const originalUrl = URL.createObjectURL(file);
  const formData = new FormData();
  formData.append("file", file);
  formData.append("mode", mode);
  if (saveToLibrary) formData.append("save_to_library", "true");
  if (folderId != null) formData.append("folder_id", String(folderId));

  const controller = new AbortController();
  const timeout = abortAfterMs(
    controller,
    REQUEST_TIMEOUT_MS,
    "Request timed out. Try a smaller image or PDF."
  );

  try {
    const response = await fetch(apiUrl("/api/clear-sheet"), {
      method: "POST",
      body: formData,
      headers: authHeaders(),
      signal: controller.signal,
    });

    if (!response.ok) {
      URL.revokeObjectURL(originalUrl);
      throw new Error(await parseError(response));
    }

    const cleanedBlob = await response.blob();
    if (!cleanedBlob.size) {
      URL.revokeObjectURL(originalUrl);
      throw new Error("Server returned an empty image.");
    }

    const headers = parseResultHeaders(response);
    return {
      originalUrl,
      cleanedUrl: URL.createObjectURL(cleanedBlob),
      cleanedMime: response.headers.get("content-type") ?? "image/png",
      ...headers,
      savedToLibrary: saveToLibrary && !!getToken(),
    };
  } catch (err) {
    URL.revokeObjectURL(originalUrl);
    rethrowFetchError(err, "Request timed out. Try a smaller image or PDF.");
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function clearSheetPdf(
  file: File,
  mode: CleanMode = "standard",
  asyncJob = true,
  options: Omit<ClearSheetOptions, "mode"> = {}
): Promise<{ blob?: Blob; job?: JobStatus }> {
  const { saveToLibrary = false, folderId = null } = options;
  const formData = new FormData();
  formData.append("file", file);
  formData.append("mode", mode);
  formData.append("async_job", String(asyncJob));
  if (saveToLibrary) formData.append("save_to_library", "true");
  if (folderId != null) formData.append("folder_id", String(folderId));

  let response: Response;
  try {
    response = await fetch(apiUrl("/api/clear-sheet/pdf"), {
      method: "POST",
      body: formData,
      headers: authHeaders(),
    });
  } catch {
    throw new Error(
      "Could not reach the server. Check that the backend is running and try again."
    );
  }

  if (!response.ok) throw new Error(await parseError(response));

  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    const job = (await response.json()) as { job_id: string; total_pages: number; status: string };
    return {
      job: {
        id: job.job_id,
        status: job.status,
        total_pages: job.total_pages,
        completed_pages: 0,
        error: null,
        download_ready: false,
      },
    };
  }

  return { blob: await response.blob() };
}

export async function clearSheetBatch(
  files: File[],
  mode: CleanMode = "standard",
  options: Omit<ClearSheetOptions, "mode"> = {}
): Promise<Blob> {
  const { saveToLibrary = false, folderId = null } = options;
  const formData = new FormData();
  files.forEach((f) => formData.append("files", f));
  formData.append("mode", mode);
  if (saveToLibrary) formData.append("save_to_library", "true");
  if (folderId != null) formData.append("folder_id", String(folderId));

  const response = await fetch(apiUrl("/api/clear-sheet/batch"), {
    method: "POST",
    body: formData,
    headers: authHeaders(),
  });

  if (!response.ok) throw new Error(await parseError(response));
  return response.blob();
}

export async function fetchJobStatus(jobId: string): Promise<JobStatus> {
  const response = await fetch(apiUrl(`/api/jobs/${jobId}`));
  if (!response.ok) throw new Error("Could not fetch job status.");
  return response.json() as Promise<JobStatus>;
}

export async function downloadJobResult(jobId: string): Promise<Blob> {
  const response = await fetch(apiUrl(`/api/jobs/${jobId}/download`));
  if (!response.ok) throw new Error("Download not ready.");
  return response.blob();
}

export async function fetchHealth(): Promise<HealthResponse> {
  const controller = new AbortController();
  const timeout = abortAfterMs(
    controller,
    10000,
    "Backend is not responding. Run scripts\\start.bat and refresh."
  );

  const urls = [apiUrl("/api/health")];
  if (!BACKEND_URL) {
    urls.push(`${DEFAULT_BACKEND_URL}/api/health`);
  }

  let lastError: Error | null = null;

  try {
    for (const url of urls) {
      try {
        const response = await fetch(url, { signal: controller.signal });
        if (!response.ok) {
          throw new Error("Backend is not running.");
        }
        return response.json() as Promise<HealthResponse>;
      } catch (err) {
        lastError = err instanceof Error ? err : new Error("Backend is not running.");
      }
    }
    if (lastError?.name === "AbortError") {
      throw new Error(
        "Backend is not responding. Close old terminal windows, run scripts\\start.bat, then refresh."
      );
    }
    throw lastError ?? new Error("Backend is not running.");
  } finally {
    window.clearTimeout(timeout);
  }
}

export function downloadBlobUrl(url: string, filename: string) {
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  downloadBlobUrl(url, filename);
  URL.revokeObjectURL(url);
}

export function extensionForMime(mimeType: string): string {
  if (mimeType.includes("pdf")) return "pdf";
  if (mimeType.includes("zip")) return "zip";
  return mimeType.includes("jpeg") ? "jpg" : "png";
}

function parseOptionalHeader(value: string | null): number | null {
  if (!value) return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

export function revokeResultUrls(result: ClearSheetResult | null) {
  if (!result) return;
  URL.revokeObjectURL(result.originalUrl);
  URL.revokeObjectURL(result.cleanedUrl);
}
