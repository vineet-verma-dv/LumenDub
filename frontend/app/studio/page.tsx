"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { Upload, Film, AlertCircle, RefreshCw, Replace, ArrowRight } from "lucide-react";
import { createJob, getCapabilities } from "@/lib/api";
import { languageLabel } from "@/lib/labels";
import type { Capabilities } from "@/types/job";
import { BrandLoader } from "@/components/BrandLoader";

export default function StudioPage() {
  const router = useRouter();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [capsError, setCapsError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [sourceLanguage, setSourceLanguage] = useState("hi");
  const [targetLanguage, setTargetLanguage] = useState("en");
  const [voiceMode, setVoiceMode] = useState("preserve");
  const [voiceConsent, setVoiceConsent] = useState(false);
  const [ttsModel, setTtsModel] = useState("voxcpm-2b");
  const [lipsyncModel, setLipsyncModel] = useState("latentsync-1.5");
  const [subtitleMode, setSubtitleMode] = useState("soft");
  const [busy, setBusy] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  function loadCapabilities() {
    setCapsError(null);
    getCapabilities()
      .then((c) => {
        setCaps(c);
        setCapsError(null);
      })
      .catch((e) => {
        setCaps(null);
        setCapsError(
          e instanceof Error && e.message === "Failed to fetch"
            ? "Cannot reach the API. Start the backend, then retry."
            : e instanceof Error
              ? e.message
              : String(e),
        );
      });
  }

  useEffect(() => {
    loadCapabilities();
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview(null);
      setPreviewError(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    setPreviewError(null);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    const el = videoRef.current;
    if (!el || !preview) return;
    const onMeta = () => {
      try {
        if (el.duration && Number.isFinite(el.duration)) {
          el.currentTime = Math.min(0.1, el.duration * 0.05);
        }
      } catch {
        /* ignore */
      }
    };
    el.addEventListener("loadedmetadata", onMeta);
    return () => el.removeEventListener("loadedmetadata", onMeta);
  }, [preview]);

  const blocked = useMemo(() => {
    if (capsError) return capsError;
    if (!caps) return "Connecting to backend…";
    if (!caps.ffmpeg.available) return "FFmpeg is not available.";
    if (!caps.ffprobe.available) return "FFprobe is not available.";
    return null;
  }, [caps, capsError]);

  function pickFile(next: File | null | undefined) {
    if (!next) return;
    const name = next.name.toLowerCase();
    if (!name.endsWith(".mp4") && !name.endsWith(".mov")) {
      setSubmitError("Choose an MP4 or MOV file.");
      return;
    }
    setSubmitError(null);
    setFile(next);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  function openFilePicker() {
    fileInputRef.current?.click();
  }

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    setSubmitError(null);
    if (!file) {
      setSubmitError("Choose an MP4 or MOV file.");
      return;
    }
    if (voiceMode === "preserve" && !voiceConsent) {
      setSubmitError("Confirm you have permission to clone this voice.");
      return;
    }
    if (busy || blocked) return;
    const form = new FormData();
    form.append("file", file);
    form.append("source_language", sourceLanguage);
    form.append("target_language", targetLanguage);
    form.append("voice_mode", voiceMode);
    form.append("voice_consent", String(voiceConsent));
    form.append("tts_model", ttsModel);
    form.append("lipsync_model", lipsyncModel);
    form.append("subtitle_mode", subtitleMode);
    form.append("pause_for_review", "true");
    form.append("auto_start", "true");
    setBusy(true);
    try {
      const res = await createJob(form);
      router.push(`/jobs/${res.job_id}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setSubmitError(
        msg === "Failed to fetch"
          ? "Upload failed — API is unreachable. Start the backend and try again."
          : msg,
      );
      setBusy(false);
      loadCapabilities();
    }
  }

  if (busy) {
    return <BrandLoader fullscreen label="Uploading & starting job" size={64} />;
  }

  const sourceOpts = caps?.languages.supported_source || ["hi", "en", "auto"];
  const targetOpts = caps?.languages.supported_target || ["en", "hi"];
  const canSubmit = Boolean(file) && !busy && !blocked;

  return (
    <div className="animate-fade-up space-y-8">
      <div>
        <p className="label">Workflow</p>
        <h1 className="font-display text-3xl fg sm:text-4xl">Studio</h1>
        <p className="mt-2 max-w-2xl fg-muted">
          Upload a short talking-head clip, review the transcript, then generate the dub.
        </p>
      </div>

      {blocked && (
        <div className="flex flex-wrap items-start justify-between gap-3 rounded-2xl border border-gold/30 bg-gold/10 px-4 py-3 text-sm fg">
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-gold" />
            <span>{blocked}</span>
          </div>
          {capsError && (
            <button type="button" className="btn-ghost !py-1.5 !text-xs" onClick={loadCapabilities}>
              <RefreshCw className="h-3.5 w-3.5" /> Retry
            </button>
          )}
        </div>
      )}

      {!caps && !capsError && (
        <div className="panel flex justify-center py-10">
          <BrandLoader label="Loading capabilities" size={48} />
        </div>
      )}

      <form onSubmit={onSubmit} className="grid gap-6 lg:grid-cols-[1.25fr_0.75fr]">
        <div className="panel p-6">
          <input
            ref={fileInputRef}
            type="file"
            accept=".mp4,.mov,video/mp4,video/quicktime"
            className="hidden"
            onChange={(e) => pickFile(e.target.files?.[0])}
          />

          {!file && (
            <div className="space-y-6">
              <button
                type="button"
                className="flex w-full cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-pearl/25 bg-void/40 px-6 py-12 text-center transition hover:border-gold/45 hover:bg-gold/[0.04]"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  pickFile(e.dataTransfer.files?.[0]);
                }}
                onClick={openFilePicker}
              >
                <Upload className="mb-3 h-8 w-8 text-gold" />
                <span className="text-sm font-medium fg">Drop video or click to browse</span>
                <span className="mt-1 text-xs fg-muted">
                  MP4 / MOV · max {caps?.limits.max_upload_mb ?? 500} MB · max{" "}
                  {caps?.limits.max_duration_seconds ?? 300}s
                </span>
              </button>
              <div className="rounded-2xl border border-pearl/10 bg-void/30 px-5 py-4">
                <p className="text-xs font-medium uppercase tracking-wide text-pearl-mute">
                  How it works
                </p>
                <ol className="mt-3 space-y-2 text-sm text-pearl-dim">
                  <li className="flex items-center gap-2">
                    <span className="text-gold">1.</span> Upload a talking-head clip
                    <ArrowRight className="h-3.5 w-3.5 text-pearl-faint" />
                  </li>
                  <li className="flex items-center gap-2">
                    <span className="text-gold">2.</span> Review the transcript
                    <ArrowRight className="h-3.5 w-3.5 text-pearl-faint" />
                  </li>
                  <li className="flex items-center gap-2">
                    <span className="text-gold">3.</span> Dub with LatentSync lip-sync
                  </li>
                </ol>
              </div>
            </div>
          )}

          {file && preview && (
            <div className="overflow-hidden rounded-2xl border border-pearl/10">
              <div className="flex items-center justify-between gap-3 border-b border-pearl/10 px-4 py-3">
                <div className="flex min-w-0 items-center gap-2 text-sm fg">
                  <Film className="h-4 w-4 shrink-0 text-gold" />
                  <span className="truncate font-medium" title={file.name}>
                    {file.name}
                  </span>
                  <span className="shrink-0 fg-muted">
                    · {(file.size / (1024 * 1024)).toFixed(1)} MB
                  </span>
                </div>
                <button
                  type="button"
                  className="btn-ghost !px-3 !py-1.5 !text-xs shrink-0"
                  onClick={openFilePicker}
                >
                  <Replace className="h-3.5 w-3.5" /> Choose another
                </button>
              </div>
              <video
                ref={videoRef}
                key={preview}
                src={preview}
                controls
                playsInline
                preload="auto"
                className="aspect-video w-full bg-void"
                onError={() =>
                  setPreviewError(
                    "Browser could not decode a preview. You can still start the dub if the file is MP4/MOV.",
                  )
                }
              />
              {previewError && (
                <p className="border-t border-pearl/10 px-4 py-2 text-xs text-amber-100/90">
                  {previewError}
                </p>
              )}
            </div>
          )}
        </div>

        <div className="panel space-y-4 p-6">
          <div>
            <label className="label" htmlFor="source-lang">
              Source language
            </label>
            <select
              id="source-lang"
              className="input"
              value={sourceLanguage}
              onChange={(e) => setSourceLanguage(e.target.value)}
            >
              {sourceOpts.map((l) => (
                <option key={l} value={l}>
                  {languageLabel(l)}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="label" htmlFor="target-lang">
              Target language
            </label>
            <select
              id="target-lang"
              className="input"
              value={targetLanguage}
              onChange={(e) => setTargetLanguage(e.target.value)}
            >
              {targetOpts.map((l) => (
                <option key={l} value={l}>
                  {languageLabel(l)}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="label" htmlFor="voice-mode">
              Voice
            </label>
            <select
              id="voice-mode"
              className="input"
              value={voiceMode}
              onChange={(e) => setVoiceMode(e.target.value)}
            >
              <option value="preserve">Clone speaker from source</option>
              <option value="default">Default model voice</option>
            </select>
          </div>
          <div>
            <label className="label" htmlFor="tts-model">
              Voice model
            </label>
            <select
              id="tts-model"
              className="input"
              value={ttsModel}
              onChange={(e) => setTtsModel(e.target.value)}
            >
              <option value="voxcpm-2b">VoxCPM2 (recommended)</option>
              <option value="voxcpm-0.6b">VoxCPM1.5</option>
              <option value="qwen3-tts-0.6b">Qwen3-TTS 0.6B</option>
              <option value="qwen3-tts-1.7b">Qwen3-TTS 1.7B</option>
            </select>
          </div>
          {voiceMode === "preserve" && (
            <label className="flex items-start gap-2 text-sm fg">
              <input
                type="checkbox"
                className="mt-1 accent-gold"
                checked={voiceConsent}
                onChange={(e) => setVoiceConsent(e.target.checked)}
              />
              I have permission to clone this voice
            </label>
          )}
          <div>
            <label className="label" htmlFor="lipsync">
              Lip-sync
            </label>
            <select
              id="lipsync"
              className="input"
              value={lipsyncModel}
              onChange={(e) => setLipsyncModel(e.target.value)}
            >
              <option value="latentsync-1.5">LatentSync 1.5 (recommended)</option>
              <option value="musetalk">MuseTalk 1.5</option>
              <option value="wav2lip-gan">Wav2Lip</option>
              <option value="audio-replace">Audio only (no lip-sync)</option>
            </select>
          </div>
          <div>
            <label className="label" htmlFor="subs">
              Subtitles
            </label>
            <select
              id="subs"
              className="input"
              value={subtitleMode}
              onChange={(e) => setSubtitleMode(e.target.value)}
            >
              <option value="soft">Soft track</option>
              <option value="burned">Burned-in</option>
              <option value="none">None</option>
            </select>
          </div>

          {submitError && (
            <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-100">
              {submitError}
            </div>
          )}

          <button type="submit" className="btn-primary w-full" disabled={!canSubmit}>
            Initialize dub
          </button>
        </div>
      </form>
    </div>
  );
}
