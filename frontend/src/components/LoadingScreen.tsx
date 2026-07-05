type Props = {

  message?: string;

  percent?: number;

  etaSeconds?: number | null;

  /** Multi-page detection: pages finished / total */

  pageProgress?: {
    completed: number;
    total: number;
    activeFrom?: number;
    activeTo?: number;
  } | null;

};



function formatEta(seconds: number | null | undefined): string {

  if (seconds === undefined) return "Usually about 30 seconds";

  if (seconds === null) return "Still working — almost there…";

  if (seconds <= 0) return "Finishing up…";

  if (seconds < 60) return `About ${seconds}s left`;

  const m = Math.ceil(seconds / 60);

  return `About ${m} min left`;

}



export default function LoadingScreen({

  message = "Cleaning your worksheet…",

  percent = 0,

  etaSeconds = null,

  pageProgress = null,

}: Props) {

  const clamped = Math.min(100, Math.max(0, Math.round(percent)));

  const showPages =

    pageProgress && pageProgress.total > 1 && pageProgress.completed >= 0;

  const pagePct = showPages

    ? Math.min(

        100,

        Math.round((pageProgress.completed / pageProgress.total) * 100)

      )

    : clamped;

  const inFlight =

    showPages &&

    pageProgress.activeFrom !== undefined &&

    pageProgress.activeTo !== undefined &&

    pageProgress.activeTo > pageProgress.completed;



  return (

    <div className="flex min-h-[320px] flex-col items-center justify-center rounded-2xl border border-indigo-100 bg-white px-8 py-12 shadow-sm">

      <div className="clearsheet-spinner relative h-20 w-20">

        <div className="absolute inset-0 rounded-full border-4 border-indigo-100" />

        <div className="absolute inset-0 animate-spin rounded-full border-4 border-transparent border-t-indigo-600 border-r-violet-500" />

        <div className="absolute inset-3 animate-pulse rounded-full bg-gradient-to-br from-indigo-100 to-violet-100" />

        <div className="absolute inset-0 flex items-center justify-center">

          <span className="text-sm font-bold text-indigo-700">

            {showPages ? `${pageProgress.completed}/${pageProgress.total}` : `${clamped}%`}

          </span>

        </div>

      </div>



      <p className="mt-8 text-lg font-medium text-slate-800">{message}</p>



      {showPages && (

        <p className="mt-2 text-sm font-medium text-indigo-700">

          {inFlight

            ? `Sensing pages ${pageProgress.activeFrom}–${pageProgress.activeTo} of ${pageProgress.total}…`

            : `Sensing page ${pageProgress.completed} of ${pageProgress.total}`}

        </p>

      )}



      <p className="mt-2 text-sm text-slate-500">{formatEta(etaSeconds)}</p>



      <div className="mt-6 w-full max-w-xs space-y-2">

        {showPages && (

          <div>

            <div className="mb-1 flex justify-between text-xs text-slate-500">

              <span>Pages detected</span>

              <span>

                {pageProgress.completed} / {pageProgress.total}

              </span>

            </div>

            <div className="h-2.5 overflow-hidden rounded-full bg-indigo-100">

              <div

                className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-teal-500 transition-[width] duration-300 ease-out"

                style={{ width: `${pagePct}%` }}

              />

            </div>

          </div>

        )}

        <div className="h-2.5 overflow-hidden rounded-full bg-indigo-100">

          <div

            className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-violet-500 transition-[width] duration-300 ease-out"

            style={{ width: `${clamped}%` }}

          />

        </div>

      </div>

    </div>

  );

}

