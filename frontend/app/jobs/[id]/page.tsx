"use client";

import { useCallback, useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import {
  ApiError,
  cancelJob,
  continueJob,
  deleteJob,
  dubbedAudioUrl,
  getJob,
  originalUrl,
  resultUrl,
  resumeJob,
  segmentAudioUrl,
  updateTranscript,
} from "@/lib/api";
import type { Job, Segment } from "@/types/job";
import { StageRail } from "@/components/StageRail";
import { BrandLoader } from "@/components/BrandLoader";
import { FunFactBox } from "@/components/FunFactBox";
import { signInHref } from "@/components/AuthProvider";
import { jobStatusLine } from "@/lib/labels";
import { AlertTriangle, Download, Headphones, Play, RotateCcw, SkipForward, Trash2 } from "lucide-react";

export default function JobPage() {
  const params = useParams<{ id: string }>();
  const jobId = params.id;
  const router = useRouter();
  const [job, setJob] = useState<Job | null>(null);
  const [segments, setSegments] = useState<Segment[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const j = await getJob(jobId);
      setJob(j);
      if (j.transcript?.segments) setSegments(j.transcript.segments);
      setError(null);
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) {
        router.replace(signInHref(`/jobs/${jobId}`));
        return;
      }
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [jobId, router]);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 1500);
    return () => clearInterval(t);
  }, [refresh]);

  async function saveEdits() {
    if (!job) return;
    setSaving(true);
    try {
      const updated = await updateTranscript(jobId, {
        language: job.transcript?.language,
        target_language: job.transcript?.target_language,
        segments,
      });
      setJob(updated);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  }

  async function onContinue() {
    if (busy) return;
    setBusy(true);
    try {
      await saveEdits();
      const updated = await continueJob(jobId);
      setJob(updated);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  if (!job) {
    return (
      <div className="panel flex flex-col items-center justify-center gap-4 py-20">
        {error ? (
          <p className="text-sm text-red-200">{error}</p>
        ) : (
          <BrandLoader label="Loading job" size={56} />
        )}
      </div>
    );
  }

  const owner = Boolean(job.is_owner);
  const reviewing = owner && job.status === "waiting_for_review";
  const done = job.status === "completed";
  const failed = job.status === "failed" || job.status === "cancelled";
  const running = !done && !failed && !reviewing;
  const showDubbedPreview =
    Boolean(job.dubbed_audio_available) &&
    (running || failed || job.status === "aligning_audio" || job.status === "lip_syncing");
  const anySegmentAudio = segments.some((s) => s.has_audio);

  return (
    <div className="animate-fade-up space-y-6">
      {busy && (
        <BrandLoader
          fullscreen
          label={failed ? "Resuming from checkpoint" : "Starting dub generation"}
          size={64}
        />
      )}

      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="label">Project</p>
          <h1 className="font-display text-3xl fg">Dub result</h1>
          <p className="mt-2 text-sm fg">
            {jobStatusLine(job.status, job.current_stage, job.progress)}
          </p>
        </div>
        {owner ? (
          <div className="flex flex-wrap gap-2">
            {!done && !failed && (
              <button
                className="btn-ghost"
                onClick={() => cancelJob(jobId).then(setJob).catch((e) => setError(e.message))}
              >
                Cancel
              </button>
            )}
            {failed && (
              <>
                <button
                  className="btn-primary"
                  disabled={busy}
                  onClick={async () => {
                    if (busy) return;
                    setBusy(true);
                    try {
                      const updated = await resumeJob(jobId);
                      setJob(updated);
                      setError(null);
                    } catch (e) {
                      setError(e instanceof Error ? e.message : String(e));
                    } finally {
                      setBusy(false);
                    }
                  }}
                >
                  <SkipForward className="h-4 w-4" /> Resume from checkpoint
                </button>
                <button className="btn-ghost" onClick={() => refresh()}>
                  <RotateCcw className="h-4 w-4" /> Refresh status
                </button>
              </>
            )}
            <button
              className="btn-ghost text-red-200"
              onClick={async () => {
                if (!window.confirm("Delete this job and its files? This cannot be undone.")) {
                  return;
                }
                await deleteJob(jobId);
                window.location.href = "/jobs";
              }}
            >
              <Trash2 className="h-4 w-4" /> Delete
            </button>
          </div>
        ) : (
          <span className="rounded-md border border-gold/35 bg-gold/10 px-2.5 py-1 text-xs font-medium text-gold">
            Demo — view only
          </span>
        )}
      </div>

      {running && <FunFactBox />}

      <StageRail
        stages={job.stages}
        current={job.current_stage}
        overallProgress={job.progress}
      />

      {(showDubbedPreview || (anySegmentAudio && !done)) && (
        <section className="panel p-5">
          <div className="mb-3 flex items-start gap-3">
            <Headphones className="mt-0.5 h-5 w-5 shrink-0 text-gold" />
            <div>
              <h2 className="font-display text-xl fg">Dubbed TTS preview</h2>
              <p className="mt-1 text-sm fg-muted">
                Listen while the pipeline continues. This is the dubbed voice track (VoxCPM / Qwen)
                before / during lip-sync — it does not pause the job.
              </p>
            </div>
          </div>
          {job.dubbed_audio_available ? (
            <div className="grid gap-4 md:grid-cols-2">
              <div className="overflow-hidden rounded-xl border border-pearl/10 bg-void">
                <p className="border-b border-pearl/10 px-3 py-2 text-xs fg-muted">
                  Original picture (muted) — play audio beside it
                </p>
                <video
                  src={originalUrl(jobId)}
                  muted
                  controls
                  className="aspect-video w-full bg-void"
                />
              </div>
              <div className="flex flex-col justify-center gap-3 rounded-xl border border-pearl/10 bg-void/50 p-4">
                <p className="text-xs fg-muted">
                  Full dubbed track
                  {job.models_used?.tts ? ` (${job.models_used.tts})` : ""}
                </p>
                <audio
                  key={`dubbed-${job.updated_at || "ready"}`}
                  src={`${dubbedAudioUrl(jobId)}?t=${encodeURIComponent(job.updated_at || String(job.progress))}`}
                  controls
                  className="w-full"
                  preload="metadata"
                />
              </div>
            </div>
          ) : (
            <p className="text-sm fg-muted">
              Segment clips are ready — full timeline appears after audio alignment.
            </p>
          )}
        </section>
      )}

      {job.error && (
        <div className="flex gap-3 rounded-2xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-50">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <div>
            <p className="font-medium">Processing stopped</p>
            <p className="mt-1 opacity-90">{job.error}</p>
            <p className="mt-2 text-xs opacity-70">
              Use <span className="fg">Resume from checkpoint</span> to continue without redoing
              finished steps (e.g. keep TTS, rebuild master audio, retry lip-sync). Refresh only
              reloads status.
            </p>
          </div>
        </div>
      )}

      {job.warnings?.length > 0 && (
        <div className="rounded-2xl border border-gold/25 bg-gold/10 px-4 py-3 text-sm fg">
          {job.warnings.map((w) => (
            <p key={w}>{w}</p>
          ))}
        </div>
      )}

      {(reviewing || segments.length > 0) && (
        <section className="panel p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-2xl fg">Transcript review</h2>
              <p className="text-sm fg-muted">
                Detected: {job.transcript?.language || "—"} →{" "}
                {job.transcript?.target_language || "en"}
              </p>
            </div>
            {reviewing && (
              <div className="flex gap-2">
                <button className="btn-ghost" disabled={saving} onClick={saveEdits}>
                  {saving ? "Saving…" : "Save edits"}
                </button>
                <button className="btn-primary" disabled={busy} onClick={onContinue}>
                  <Play className="h-4 w-4" /> Generate dub
                </button>
              </div>
            )}
          </div>
          <div className="space-y-3">
            {segments.map((seg, idx) => (
              <div
                key={seg.id}
                className="grid gap-3 rounded-xl border border-pearl/10 bg-void/50 p-4 md:grid-cols-2"
              >
                <div>
                  <p className="mb-1 text-xs fg-muted">
                    {seg.start.toFixed(2)}s – {seg.end.toFixed(2)}s · source
                  </p>
                  <textarea
                    className="input min-h-[72px]"
                    value={seg.text}
                    onChange={(e) => {
                      const next = [...segments];
                      next[idx] = { ...seg, text: e.target.value };
                      setSegments(next);
                    }}
                    disabled={!reviewing}
                    aria-label={`Source segment ${idx + 1}`}
                  />
                </div>
                <div>
                  <p className="mb-1 text-xs fg-muted">translated</p>
                  <textarea
                    className="input min-h-[72px]"
                    value={seg.translated_text || ""}
                    onChange={(e) => {
                      const next = [...segments];
                      next[idx] = { ...seg, translated_text: e.target.value };
                      setSegments(next);
                    }}
                    disabled={!reviewing}
                    aria-label={`Translated segment ${idx + 1}`}
                  />
                  {seg.has_audio && (
                    <audio
                      className="mt-2 w-full"
                      controls
                      preload="none"
                      src={segmentAudioUrl(jobId, seg.id)}
                      aria-label={`Qwen TTS segment ${idx + 1}`}
                    />
                  )}
                </div>
              </div>
            ))}
            {segments.length === 0 && (
              <div className="flex justify-center py-8">
                <BrandLoader label="Waiting for transcription" size={40} />
              </div>
            )}
          </div>
        </section>
      )}

      {done && (
        <section className="grid gap-4 md:grid-cols-2">
          <div className="panel overflow-hidden">
            <div className="border-b border-pearl/10 px-4 py-3 text-sm fg-muted">
              Original
            </div>
            <video src={originalUrl(jobId)} controls className="aspect-video w-full bg-void" />
          </div>
          <div className="panel overflow-hidden">
            <div className="flex items-center justify-between border-b border-pearl/10 px-4 py-3 text-sm fg-muted">
              <span>Dubbed result</span>
              <a className="btn-primary !px-3 !py-1.5" href={resultUrl(jobId)}>
                <Download className="h-4 w-4" /> Download
              </a>
            </div>
            <video src={resultUrl(jobId)} controls className="aspect-video w-full bg-void" />
          </div>
          <div className="panel col-span-full p-5 text-sm fg-muted">
            <p>
              Models:{" "}
              {Object.entries(job.models_used || {})
                .map(([k, v]) => `${k}=${v}`)
                .join(" · ") || "—"}
            </p>
          </div>
        </section>
      )}
    </div>
  );
}
