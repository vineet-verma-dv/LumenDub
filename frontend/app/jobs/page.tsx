"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { deleteJob, listJobs, resumeJob } from "@/lib/api";
import { isLikelyStalled, jobStatusLine } from "@/lib/labels";
import type { JobSummary } from "@/types/job";
import { BrandLoader } from "@/components/BrandLoader";
import { RequireAuth } from "@/components/RequireAuth";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  History,
  Loader2,
  RotateCcw,
  Trash2,
  XCircle,
} from "lucide-react";

type Tab = "running" | "history";

const HISTORY = new Set(["completed", "failed", "cancelled"]);

function formatWhen(iso?: string | null): string {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

function statusTone(status: string): string {
  if (status === "completed") return "text-emerald-300";
  if (status === "failed") return "text-red-300";
  if (status === "cancelled") return "text-pearl-mute";
  if (status === "waiting_for_review") return "text-gold";
  return "text-pearl-dim";
}

function StatusIcon({
  status,
  stalled,
}: {
  status: string;
  stalled: boolean;
}) {
  if (status === "completed") return <CheckCircle2 className="h-4 w-4 text-emerald-400" />;
  if (status === "failed") return <XCircle className="h-4 w-4 text-red-400" />;
  if (status === "cancelled") return <AlertTriangle className="h-4 w-4 text-pearl-mute" />;
  if (HISTORY.has(status)) return <History className="h-4 w-4 text-pearl-mute" />;
  if (stalled) return <Clock className="h-4 w-4 text-pearl-mute" />;
  return <Loader2 className="h-4 w-4 animate-spin text-gold" />;
}

export default function JobsPage() {
  return (
    <RequireAuth>
      <JobsList />
    </RequireAuth>
  );
}

function JobsList() {
  const [tab, setTab] = useState<Tab>("history");
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [runningCount, setRunningCount] = useState(0);
  const [historyCount, setHistoryCount] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [busyId, setBusyId] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const data = await listJobs(tab, 150);
      setJobs(data.jobs);
      setRunningCount(data.running_count);
      setHistoryCount(data.history_count);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [tab]);

  useEffect(() => {
    setLoading(true);
    refresh();
    const t = setInterval(refresh, tab === "running" ? 2000 : 8000);
    return () => clearInterval(t);
  }, [refresh, tab]);

  const emptyLabel = useMemo(() => {
    if (tab === "running") return "No jobs running right now.";
    return "No finished jobs yet.";
  }, [tab]);

  async function onResume(id: string) {
    if (busyId) return;
    setBusyId(id);
    try {
      await resumeJob(id);
      setTab("running");
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyId(null);
    }
  }

  async function onDelete(id: string) {
    if (busyId) return;
    if (!window.confirm("Delete this job and its files? This cannot be undone.")) return;
    setBusyId(id);
    try {
      await deleteJob(id);
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div className="animate-fade-up space-y-6">
      <div>
        <p className="label">Pipeline</p>
        <h1 className="font-display text-3xl fg sm:text-4xl">My jobs</h1>
        <p className="mt-2 fg-muted">
          Your dubs only — track the active one and reopen finished runs from history.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setTab("running")}
          className={`rounded-lg px-4 py-2 text-xs font-medium tracking-wide uppercase transition ${
            tab === "running"
              ? "border border-gold/50 bg-gold/10 text-pearl"
              : "border border-pearl/10 text-pearl-mute hover:bg-pearl/5 hover:text-pearl"
          }`}
        >
          Running
          <span className="ml-2 text-[11px] text-gold">{runningCount}</span>
        </button>
        <button
          type="button"
          onClick={() => setTab("history")}
          className={`rounded-lg px-4 py-2 text-xs font-medium tracking-wide uppercase transition ${
            tab === "history"
              ? "border border-gold/50 bg-gold/10 text-pearl"
              : "border border-pearl/10 text-pearl-mute hover:bg-pearl/5 hover:text-pearl"
          }`}
        >
          History
          <span className="ml-2 text-[11px] text-pearl-dim">{historyCount}</span>
        </button>
        <Link href="/studio" className="btn-ghost ml-auto text-xs">
          New dub
        </Link>
      </div>

      {error && (
        <div className="rounded-2xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-100">
          {error}
        </div>
      )}

      {loading && jobs.length === 0 ? (
        <div className="panel flex justify-center py-16">
          <BrandLoader label="Loading jobs" size={48} />
        </div>
      ) : jobs.length === 0 ? (
        <div className="panel px-6 py-14 text-center">
          <Clock className="mx-auto h-8 w-8 text-pearl-mute" />
          <p className="mt-3 text-sm fg-muted">{emptyLabel}</p>
          <Link href="/studio" className="btn-primary mt-6 inline-flex">
            Open studio
          </Link>
        </div>
      ) : (
        <ul className="space-y-3">
          {jobs.map((j) => {
            const resumable =
              j.status === "failed" ||
              j.status === "cancelled" ||
              j.status === "waiting_for_resources";
            const stalled = isLikelyStalled(j.status, j.progress, j.updated_at);
            const line = jobStatusLine(j.status, j.current_stage, j.progress);
            return (
              <li
                key={j.job_id}
                className="panel group flex flex-col gap-3 px-4 py-4 sm:flex-row sm:items-center sm:justify-between"
              >
                <Link href={`/jobs/${j.job_id}`} className="min-w-0 flex-1">
                  <div className="flex items-start gap-3">
                    <span className="mt-0.5">
                      <StatusIcon status={j.status} stalled={stalled} />
                    </span>
                    <div className="min-w-0">
                      <p className="truncate font-medium text-pearl group-hover:text-gold">
                        {j.original_filename || "Untitled clip"}
                      </p>
                      <p className={`mt-1 text-xs ${statusTone(j.status)}`}>
                        {line}
                        {stalled ? " · stalled" : ""}
                      </p>
                      {j.error && (
                        <p className="mt-1 line-clamp-2 text-xs text-red-300/90">{j.error}</p>
                      )}
                      <p className="mt-1 text-[11px] text-pearl-mute">
                        Updated {formatWhen(j.updated_at)}
                      </p>
                    </div>
                  </div>
                </Link>

                <div className="flex shrink-0 items-center gap-2 sm:pl-4">
                  {j.result_available && (
                    <span className="rounded border border-emerald-500/30 px-2 py-0.5 text-[10px] uppercase tracking-wide text-emerald-300">
                      Ready
                    </span>
                  )}
                  {resumable && (
                    <button
                      type="button"
                      className="btn-ghost !px-2.5 !py-2"
                      disabled={busyId === j.job_id}
                      onClick={() => onResume(j.job_id)}
                      title="Resume from checkpoint"
                    >
                      <RotateCcw className="h-4 w-4" />
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn-ghost !px-2.5 !py-2 text-red-300/80 opacity-0 transition group-hover:opacity-100 focus-visible:opacity-100 hover:text-red-200"
                    disabled={busyId === j.job_id}
                    onClick={() => onDelete(j.job_id)}
                    title="Delete job"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
