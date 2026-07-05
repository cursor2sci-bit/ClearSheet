import { useEffect, useState } from "react";

type Props = {
  cleanedUrl: string;
  isPdf?: boolean;
  onLoadError?: () => void;
};

export default function CleanedResultView({ cleanedUrl, isPdf, onLoadError }: Props) {
  const [previewFailed, setPreviewFailed] = useState(false);

  useEffect(() => {
    if (!isPdf || previewFailed) return;
    const timer = window.setTimeout(() => setPreviewFailed(true), 5000);
    return () => window.clearTimeout(timer);
  }, [isPdf, cleanedUrl, previewFailed]);

  const handlePreviewError = () => {
    setPreviewFailed(true);
    onLoadError?.();
  };

  return (
    <article className="mx-auto max-w-3xl overflow-hidden rounded-2xl border border-indigo-200 bg-white shadow-sm ring-1 ring-indigo-100">
      <div className="border-b border-indigo-100 bg-gradient-to-r from-indigo-50 to-violet-50 px-4 py-3">
        <h3 className="text-sm font-semibold text-indigo-800">Clean worksheet</h3>
        <p className="text-xs text-indigo-600">
          {isPdf
            ? "Handwriting removed — download the PDF or scroll the preview below"
            : "Handwriting removed — ready to download or save"}
        </p>
      </div>
      {isPdf && (
        <div className="border-b border-indigo-100 bg-white px-4 py-3 text-center">
          <a
            href={cleanedUrl}
            download="clean-worksheet.pdf"
            className="inline-block rounded-lg bg-indigo-600 px-6 py-2 text-sm font-semibold text-white"
          >
            Download clean PDF
          </a>
        </div>
      )}
      <div className="bg-slate-100 p-3">
        {isPdf ? (
          previewFailed ? (
            <div className="mx-auto max-w-lg rounded-lg border border-amber-200 bg-amber-50 px-4 py-6 text-center text-sm text-amber-900">
              <p className="font-medium">In-browser PDF preview is unavailable.</p>
              <p className="mt-2 text-xs">Use the Download button above — your PDF is ready.</p>
            </div>
          ) : (
            <object
              data={cleanedUrl}
              type="application/pdf"
              title="Clean worksheet"
              className="mx-auto h-[560px] w-full rounded-lg border border-slate-200 bg-white"
              onError={handlePreviewError}
            >
              <div className="flex h-full flex-col items-center justify-center gap-3 p-6 text-center text-sm text-slate-600">
                <p>PDF preview is not supported in this browser.</p>
                <a
                  href={cleanedUrl}
                  download="clean-worksheet.pdf"
                  className="rounded-lg bg-indigo-600 px-5 py-2 font-semibold text-white"
                >
                  Download PDF
                </a>
              </div>
            </object>
          )
        ) : (
          <img
            src={cleanedUrl}
            alt="Clean worksheet"
            className="mx-auto max-h-[560px] w-full rounded-lg object-contain"
            onError={handlePreviewError}
          />
        )}
      </div>
    </article>
  );
}
