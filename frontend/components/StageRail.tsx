import type { StageProgress } from "@/types/job";

const LABELS: Record<string, string> = {
  validating: "Uploading & validating",
  extracting_audio: "Extracting audio",
  transcribing: "Transcribing speech",
  translating: "Translating dialogue",
  generating_audio: "Generating dubbed audio",
  aligning_audio: "Aligning to timeline",
  lip_syncing: "Synchronizing lips",
  rendering: "Rendering final video",
  validating_output: "Preparing download",
};

export function StageRail({
  stages,
  current,
  overallProgress,
}: {
  stages: StageProgress[];
  current?: string | null;
  overallProgress?: number;
}) {
  const active = stages.find((s) => s.stage === current || s.status === "running");
  const failed = stages.find((s) => s.status === "failed");
  const pct = typeof overallProgress === "number" ? Math.max(0, Math.min(100, overallProgress)) : null;
  const showIndeterminate = Boolean(active) && (active?.progress ?? 0) < 0.02;

  return (
    <div className="panel space-y-5 p-5 sm:p-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="label !mb-1">Pipeline</p>
          <p className="text-sm fg">
            {failed
              ? failed.message || "A stage failed"
              : active
                ? active.message || LABELS[active.stage] || active.stage
                : "Waiting"}
          </p>
        </div>
        {pct != null && (
          <p className="font-display text-2xl tabular-nums fg">{pct.toFixed(0)}%</p>
        )}
      </div>

      <div
        className="progress-track"
        role="progressbar"
        aria-valuenow={pct ?? undefined}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        {showIndeterminate ? (
          <div className="progress-indeterminate" />
        ) : (
          <div className="progress-fill" style={{ width: `${pct ?? 0}%` }} />
        )}
      </div>

      <ol className="space-y-2">
        {stages.map((s) => {
          const isActive = s.stage === current || s.status === "running";
          const done = s.status === "completed" || s.status === "skipped";
          const isFailed = s.status === "failed";
          const label = LABELS[s.stage] || s.stage;
          return (
            <li
              key={s.stage}
              className={`flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition ${
                isFailed
                  ? "bg-red-500/10 text-red-100"
                  : done
                    ? "bg-gold/10 fg"
                    : isActive
                      ? "bg-pearl/10 fg"
                      : "bg-void/50 fg-muted"
              }`}
            >
              <span
                className={`flex h-2.5 w-2.5 shrink-0 rounded-full ${
                  isFailed
                    ? "bg-red-400"
                    : done
                      ? "bg-gold"
                      : isActive
                        ? "bg-pearl animate-pulse"
                        : "bg-pearl/25"
                }`}
                aria-hidden
              />
              <span className="min-w-0 flex-1 truncate font-medium">{label}</span>
              <span className="shrink-0 text-xs opacity-80">
                {isFailed
                  ? "failed"
                  : done
                    ? s.duration_ms
                      ? `${(s.duration_ms / 1000).toFixed(1)}s`
                      : "done"
                    : isActive
                      ? s.progress > 0.02
                        ? `${Math.round(s.progress * 100)}%`
                        : "…"
                      : "—"}
              </span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
