import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import type { WorksheetAnalysis } from "../lib/api";

type BrushMode = "add" | "remove";

export type MaskEditorHandle = {
  getMaskBlob: () => Promise<Blob>;
};

type Props = {
  imageUrl: string;
  analysis: WorksheetAnalysis;
  onMaskChange: (blob: Blob) => void;
};

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error("Could not export mask."))),
      "image/png"
    );
  });
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load worksheet image."));
    img.src = src;
  });
}

function loadMaskImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load detection mask."));
    img.src = src;
  });
}

function paintMaskOverlay(
  ctx: CanvasRenderingContext2D,
  maskCanvas: HTMLCanvasElement,
  rgb: [number, number, number],
  alpha: number,
  w: number,
  h: number
) {
  const mctx = maskCanvas.getContext("2d", { willReadFrequently: true });
  if (!mctx) return;
  const mask = mctx.getImageData(0, 0, w, h).data;
  const image = ctx.getImageData(0, 0, w, h);
  const [r, g, b] = rgb;
  const inv = 1 - alpha;
  for (let p = 0; p < mask.length; p += 4) {
    if (mask[p]! <= 127) continue;
    image.data[p] = Math.round(image.data[p]! * inv + r * alpha);
    image.data[p + 1] = Math.round(image.data[p + 1]! * inv + g * alpha);
    image.data[p + 2] = Math.round(image.data[p + 2]! * inv + b * alpha);
  }
  ctx.putImageData(image, 0, 0);
}

export default forwardRef<MaskEditorHandle, Props>(function MaskEditor(
  { imageUrl, analysis, onMaskChange },
  ref
) {
  const displayRef = useRef<HTMLCanvasElement>(null);
  const maskRef = useRef<HTMLCanvasElement>(null);
  const diagramRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const onMaskChangeRef = useRef(onMaskChange);
  const [mode, setMode] = useState<BrushMode>("add");
  const [brushSize, setBrushSize] = useState(14);
  const [zoom, setZoom] = useState(100);
  const [showMarks, setShowMarks] = useState(true);
  const [ready, setReady] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    onMaskChangeRef.current = onMaskChange;
  }, [onMaskChange]);

  const exportMask = useCallback((maskCanvas: HTMLCanvasElement) => {
    void canvasToBlob(maskCanvas).then((blob) => {
      onMaskChangeRef.current(blob);
    });
  }, []);

  useImperativeHandle(ref, () => ({
    getMaskBlob: async () => {
      const maskCanvas = maskRef.current;
      if (!maskCanvas) throw new Error("Mask not ready.");
      const blob = await canvasToBlob(maskCanvas);
      onMaskChangeRef.current(blob);
      return blob;
    },
  }));

  const redraw = useCallback(() => {
    const img = imageRef.current;
    const display = displayRef.current;
    const maskCanvas = maskRef.current;
    const diagramCanvas = diagramRef.current;
    if (!img || !display || !maskCanvas || !diagramCanvas) return;

    const ctx = display.getContext("2d");
    if (!ctx) return;

    const w = display.width;
    const h = display.height;

    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);

    if (showMarks) {
      paintMaskOverlay(ctx, diagramCanvas, [40, 90, 255], 0.45, w, h);
      paintMaskOverlay(ctx, maskCanvas, [255, 20, 20], 0.5, w, h);
    }
  }, [showMarks]);

  useEffect(() => {
    redraw();
  }, [redraw, showMarks]);

  const paint = useCallback(
    (clientX: number, clientY: number, resetStroke = false) => {
      const maskCanvas = maskRef.current;
      const display = displayRef.current;
      if (!maskCanvas || !display) return;
      const rect = display.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const scaleX = maskCanvas.width / rect.width;
      const scaleY = maskCanvas.height / rect.height;
      const x = (clientX - rect.left) * scaleX;
      const y = (clientY - rect.top) * scaleY;
      const ctx = maskCanvas.getContext("2d");
      if (!ctx) return;

      const radius = brushSize * scaleX;
      const color = mode === "add" ? "#ffffff" : "#000000";
      ctx.fillStyle = color;
      ctx.strokeStyle = color;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.lineWidth = Math.max(radius * 2, 1);

      if (resetStroke || !lastPointRef.current) {
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fill();
      } else {
        const prev = lastPointRef.current;
        ctx.beginPath();
        ctx.moveTo(prev.x, prev.y);
        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fill();
      }
      lastPointRef.current = { x, y };

      redraw();
      exportMask(maskCanvas);
    },
    [brushSize, exportMask, mode, redraw]
  );

  useEffect(() => {
    let cancelled = false;
    setReady(false);
    setLoadError(null);

    const init = async () => {
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));

      const display = displayRef.current;
      const maskCanvas = maskRef.current;
      const diagramCanvas = diagramRef.current;
      if (!display || !maskCanvas || !diagramCanvas) {
        throw new Error("Preview canvas not ready.");
      }

      let img: HTMLImageElement;
      try {
        img = await loadImage(imageUrl);
      } catch {
        throw new Error(
          "Could not load worksheet image. Try Start over and upload again."
        );
      }
      if (cancelled) return;

      imageRef.current = img;
      const w = analysis.width;
      const h = analysis.height;
      if (w <= 0 || h <= 0) {
        throw new Error("Worksheet image has invalid dimensions.");
      }

      for (const c of [display, maskCanvas, diagramCanvas]) {
        c.width = w;
        c.height = h;
      }

      const displayCtx = display.getContext("2d");
      if (!displayCtx) {
        throw new Error("Could not initialize editor.");
      }
      displayCtx.drawImage(img, 0, 0, w, h);

      const removeMask = await loadMaskImage(
        `data:image/png;base64,${analysis.remove_mask_b64}`
      );
      const diagramMask = await loadMaskImage(
        `data:image/png;base64,${analysis.diagram_mask_b64}`
      );
      if (cancelled) return;

      const maskCtx = maskCanvas.getContext("2d");
      const diagramCtx = diagramCanvas.getContext("2d");
      if (!maskCtx || !diagramCtx) {
        throw new Error("Could not initialize editor.");
      }

      maskCtx.clearRect(0, 0, w, h);
      diagramCtx.clearRect(0, 0, w, h);
      maskCtx.drawImage(
        removeMask,
        0,
        0,
        removeMask.naturalWidth,
        removeMask.naturalHeight,
        0,
        0,
        w,
        h
      );
      diagramCtx.drawImage(
        diagramMask,
        0,
        0,
        diagramMask.naturalWidth,
        diagramMask.naturalHeight,
        0,
        0,
        w,
        h
      );

      setReady(true);
      redraw();
      exportMask(maskCanvas);
    };

    init().catch((err: unknown) => {
      if (!cancelled) {
        setReady(false);
        setLoadError(err instanceof Error ? err.message : "Could not load preview.");
      }
    });

    return () => {
      cancelled = true;
    };
  }, [analysis, exportMask, imageUrl, redraw]);

  const onPointerDown = (e: React.PointerEvent) => {
    if (!ready) return;
    drawingRef.current = true;
    lastPointRef.current = null;
    (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
    paint(e.clientX, e.clientY, true);
  };

  const onPointerMove = (e: React.PointerEvent) => {
    if (!drawingRef.current) return;
    paint(e.clientX, e.clientY);
  };

  const onPointerUp = () => {
    drawingRef.current = false;
    lastPointRef.current = null;
  };

  const displayWidth = `${zoom}%`;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setMode("add")}
            className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
              mode === "add"
                ? "bg-red-600 text-white"
                : "bg-slate-100 text-slate-700 hover:bg-slate-200"
            }`}
          >
            Mark to remove
          </button>
          <button
            type="button"
            onClick={() => setMode("remove")}
            className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
              mode === "remove"
                ? "bg-slate-700 text-white"
                : "bg-slate-100 text-slate-700 hover:bg-slate-200"
            }`}
          >
            Keep (erase mark)
          </button>
          <button
            type="button"
            onClick={() => setShowMarks((v) => !v)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            {showMarks ? "Hide marks" : "Show marks"}
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-4 text-sm text-slate-600">
          <label className="flex items-center gap-2">
            Brush
            <input
              type="range"
              min={2}
              max={64}
              step={1}
              value={brushSize}
              onChange={(e) => setBrushSize(Number(e.target.value))}
              className="w-28"
            />
            <span className="tabular-nums text-slate-500">{brushSize}px</span>
          </label>
          <label className="flex items-center gap-2">
            Zoom
            <input
              type="range"
              min={70}
              max={160}
              value={zoom}
              onChange={(e) => setZoom(Number(e.target.value))}
              className="w-24"
            />
          </label>
        </div>
      </div>

      <div className="flex flex-wrap gap-4 text-xs font-medium text-slate-600">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-3.5 w-3.5 rounded border border-red-300 bg-red-500/80" />
          Red = will be cleared (paint more if we missed any)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-3.5 w-3.5 rounded border border-blue-300 bg-blue-500/70" />
          Blue = protected diagrams
        </span>
      </div>

      <div className="overflow-auto rounded-xl border border-slate-200 bg-slate-100 p-3 shadow-inner">
        <div className="relative mx-auto w-fit">
          <canvas
            ref={displayRef}
            style={{ width: displayWidth, height: "auto" }}
            className={`touch-none rounded-lg bg-white shadow ${ready ? "cursor-crosshair" : "opacity-40"}`}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerLeave={onPointerUp}
          />
          <canvas ref={maskRef} className="hidden" aria-hidden />
          <canvas ref={diagramRef} className="hidden" aria-hidden />
          {!ready && !loadError && (
            <div className="absolute inset-0 flex items-center justify-center rounded-lg bg-white/70 text-sm text-slate-600">
              Loading preview…
            </div>
          )}
          {loadError && (
            <div className="absolute inset-0 flex items-center justify-center rounded-lg bg-white/90 px-4 text-center text-sm text-red-700">
              {loadError}
            </div>
          )}
        </div>
      </div>

      <p className="text-center text-sm text-slate-600">
        Detected <strong>{analysis.stats.to_remove_pct.toFixed(1)}%</strong> handwriting (red).
        {analysis.stats.to_remove_pct > 25 && (
          <> Too much highlighted? Use <strong>Keep (erase mark)</strong> on printed questions, then restart the app if it keeps happening.</>
        )}
        {analysis.stats.to_remove_pct < 1 && (
          <> Very little detected — paint over answers with <strong>Mark to remove</strong>.</>
        )}
        {analysis.stats.has_diagrams && " Blue = protected diagrams."}
        {" "}Paint over any missed answers, then Clear.
      </p>
    </div>
  );
});
