type Props = {
  originalUrl: string;
  cleanedUrl: string;
  isPdf?: boolean;
};

function PreviewPanel({
  url,
  title,
  subtitle,
  variant,
  isPdf,
}: {
  url: string;
  title: string;
  subtitle: string;
  variant: "original" | "clean";
  isPdf?: boolean;
}) {
  const headerClass =
    variant === "original"
      ? "border-b border-slate-100 bg-slate-50"
      : "border-b border-indigo-100 bg-gradient-to-r from-indigo-50 to-violet-50";
  const titleClass = variant === "original" ? "text-slate-700" : "text-indigo-800";
  const subtitleClass = variant === "original" ? "text-slate-500" : "text-indigo-600";
  const borderClass =
    variant === "original"
      ? "border border-slate-200"
      : "border border-indigo-200 ring-1 ring-indigo-100";

  return (
    <article className={`overflow-hidden rounded-2xl bg-white shadow-sm ${borderClass}`}>
      <div className={`px-4 py-3 ${headerClass}`}>
        <h3 className={`text-sm font-semibold ${titleClass}`}>{title}</h3>
        <p className={`text-xs ${subtitleClass}`}>{subtitle}</p>
      </div>
      <div className="bg-slate-100 p-3">
        {isPdf ? (
          <iframe
            src={`${url}#toolbar=0&navpanes=0`}
            title={title}
            className="mx-auto h-[520px] w-full rounded-lg border border-slate-200 bg-white"
          />
        ) : (
          <img
            src={url}
            alt={title}
            className="mx-auto max-h-[520px] w-full rounded-lg object-contain"
          />
        )}
      </div>
    </article>
  );
}

export default function ComparisonView({ originalUrl, cleanedUrl, isPdf }: Props) {
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <PreviewPanel
        url={originalUrl}
        title="Original"
        subtitle={isPdf ? "Your uploaded PDF" : "Your uploaded worksheet"}
        variant="original"
        isPdf={isPdf}
      />
      <PreviewPanel
        url={cleanedUrl}
        title="Clean"
        subtitle={
          isPdf
            ? "Handwriting removed — scroll to review all pages"
            : "Handwriting removed — ready to reuse"
        }
        variant="clean"
        isPdf={isPdf}
      />
    </div>
  );
}
