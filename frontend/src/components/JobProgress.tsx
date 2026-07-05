import { useEffect, useState } from "react";
import type { JobStatus } from "../lib/api";
import { downloadJobResult, fetchJobStatus } from "../lib/api";

type Props = {
  job: JobStatus;
  onComplete: (blob: Blob) => void;
  onError: (message: string) => void;
};

export default function JobProgress({ job: initialJob, onComplete, onError }: Props) {
  const [job, setJob] = useState(initialJob);

  useEffect(() => {
    if (job.status === "completed" || job.status === "failed") return;

    const interval = window.setInterval(async () => {
      try {
        const status = await fetchJobStatus(job.id);
        setJob(status);
        if (status.status === "completed" && status.download_ready) {
          window.clearInterval(interval);
          const blob = await downloadJobResult(job.id);
          onComplete(blob);
        }
        if (status.status === "failed") {
          window.clearInterval(interval);
          onError(status.error || "Job failed.");
        }
      } catch {
        /* keep polling */
      }
    }, 1500);

    return () => window.clearInterval(interval);
  }, [job.id, job.status, onComplete, onError]);

  const pct =
    job.total_pages > 0 ? Math.round((job.completed_pages / job.total_pages) * 100) : 0;

  return (
    <div className="mx-auto max-w-md rounded-2xl border border-indigo-100 bg-white p-6 shadow-lg">
      <p className="text-center text-sm font-medium text-slate-700">
        Processing PDF — page {job.completed_pages} of {job.total_pages}
      </p>
      <div className="mt-4 h-2 overflow-hidden rounded-full bg-slate-100">
        <div
          className="h-full rounded-full bg-indigo-600 transition-all duration-500"
          style={{ width: `${pct}%` }}
        />
      </div>
      <p className="mt-2 text-center text-xs capitalize text-slate-400">{job.status}</p>
    </div>
  );
}
