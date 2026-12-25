"use client";

import { useEffect, useMemo, useState } from "react";
import { getCapabilities, getModels, health } from "@/lib/api";
import type { Capabilities, ModelRegistry } from "@/types/job";
import { BrandLoader } from "@/components/BrandLoader";
import { ChevronDown, ChevronRight } from "lucide-react";

/** Models we actually use in the demo path — hide optional / partial entries. */
const DEMO_MODEL_IDS = new Set([
  "faster-whisper-large-v3-turbo",
  "gemini",
  "voxcpm-2b",
  "voxcpm-0.6b",
  "latentsync-1.5",
  "musetalk",
  "wav2lip-gan",
]);

function friendlyStatus(raw: unknown): "Ready" | "Not installed" {
  const s = String(raw || "").toLowerCase();
  if (
    s.includes("installed") ||
    s.includes("ready") ||
    s.includes("configured") ||
    s === "ok" ||
    s === "available"
  ) {
    return "Ready";
  }
  return "Not installed";
}

function gpuSummary(caps: Capabilities | null): string {
  const gpus = caps?.nvidia?.gpus as Array<Record<string, unknown>> | undefined;
  const g0 = gpus?.[0];
  if (g0?.name) {
    const mb = Number(g0.memory_total_mb);
    const gb = Number.isFinite(mb) ? Math.round(mb / 1024) : null;
    return gb ? `${g0.name}, ${gb} GB` : String(g0.name);
  }
  const torchDev = (caps?.torch as { devices?: Array<{ name?: string }> } | undefined)?.devices?.[0];
  if (torchDev?.name) return torchDev.name;
  return caps?.device === "cuda" ? "GPU available" : "CPU";
}

export default function SettingsPage() {
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [models, setModels] = useState<ModelRegistry | null>(null);
  const [healthStatus, setHealthStatus] = useState<string>("…");
  const [error, setError] = useState<string | null>(null);
  const [showTech, setShowTech] = useState(false);

  useEffect(() => {
    Promise.all([health(), getCapabilities(), getModels()])
      .then(([h, c, m]) => {
        setHealthStatus(h.status);
        setCaps(c);
        setModels(m);
      })
      .catch((e) => setError(e.message));
  }, []);

  const loading = !caps && !error;

  const visibleModels = useMemo(() => {
    return (models?.models || []).filter((m) => {
      const id = String(m.id || "");
      const status = String(m.install_status || "").toLowerCase();
      if (status.includes("optional") || status.includes("partial")) return false;
      return DEMO_MODEL_IDS.has(id);
    });
  }, [models]);

  const cudaOn = Boolean(
    (caps?.torch as { cuda_available?: boolean } | undefined)?.cuda_available ??
      caps?.device === "cuda",
  );

  return (
    <div className="animate-fade-up space-y-6">
      <div>
        <p className="label">System</p>
        <h1 className="font-display text-3xl fg sm:text-4xl">Diagnostics</h1>
        <p className="mt-2 fg-muted">Quick check that this machine is ready to dub.</p>
      </div>

      {error && (
        <div className="rounded-2xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-100">
          {error}
        </div>
      )}

      {loading && (
        <div className="panel flex justify-center py-16">
          <BrandLoader label="Reading system" size={48} />
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-3">
        <div className="panel p-5">
          <p className="label">API</p>
          <p className="font-display text-2xl fg capitalize">{healthStatus}</p>
        </div>
        <div className="panel p-5">
          <p className="label">GPU</p>
          <p className="font-display text-xl fg leading-snug">{gpuSummary(caps)}</p>
          <p className="mt-1 text-sm text-pearl-mute">
            CUDA {cudaOn ? "on" : "off"}
            {caps?.ffmpeg.available ? " · FFmpeg ready" : " · FFmpeg missing"}
          </p>
        </div>
        <div className="panel p-5">
          <p className="label">Memory</p>
          <p className="font-display text-2xl fg">
            {caps ? `${caps.memory.available_gb} / ${caps.memory.total_gb} GB free` : "—"}
          </p>
        </div>
      </div>

      <section className="panel p-6">
        <h2 className="font-display text-xl fg">Models in use</h2>
        <div className="mt-4 space-y-2">
          {visibleModels.map((m) => {
            const status = friendlyStatus(m.install_status);
            return (
              <div
                key={String(m.id)}
                className="flex items-center justify-between gap-3 rounded-xl border border-pearl/10 bg-void/40 px-4 py-3 text-sm"
              >
                <div className="min-w-0">
                  <p className="font-medium fg truncate">{String(m.name)}</p>
                  <p className="mt-0.5 text-xs text-pearl-mute capitalize">
                    {String(m.role || "")}
                  </p>
                </div>
                <span
                  className={`shrink-0 rounded-md border px-2 py-0.5 text-[11px] font-medium ${
                    status === "Ready"
                      ? "border-emerald-500/35 text-emerald-300"
                      : "border-pearl/20 text-pearl-mute"
                  }`}
                >
                  {status}
                </span>
              </div>
            );
          })}
          {visibleModels.length === 0 && !loading && (
            <p className="text-sm fg-muted">No model registry entries to show.</p>
          )}
        </div>
      </section>

      <button
        type="button"
        className="btn-ghost text-xs"
        onClick={() => setShowTech((v) => !v)}
      >
        {showTech ? (
          <ChevronDown className="h-3.5 w-3.5" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5" />
        )}
        {showTech ? "Hide technical details" : "Show technical details"}
      </button>

      {showTech && caps && (
        <div className="grid gap-4 md:grid-cols-3">
          <div className="panel p-4 text-sm">
            <p className="label">PyTorch</p>
            <p className="fg">
              {String((caps.torch as { version?: string }).version || "—")}
            </p>
            <p className="mt-1 text-pearl-mute">
              CUDA{" "}
              {String((caps.torch as { cuda_version?: string }).cuda_version || "—")}
            </p>
          </div>
          <div className="panel p-4 text-sm">
            <p className="label">FFmpeg</p>
            <p className="fg">{caps.ffmpeg.available ? "Ready" : "Not installed"}</p>
            <p className="mt-1 text-pearl-mute">
              FFprobe {caps.ffprobe.available ? "ready" : "missing"}
            </p>
          </div>
          <div className="panel p-4 text-sm">
            <p className="label">Defaults</p>
            <p className="fg">ASR · TTS · Lip-sync</p>
            <p className="mt-1 text-pearl-mute">
              {[caps.models?.asr, caps.models?.tts, caps.models?.lipsync]
                .filter(Boolean)
                .join(" · ") || "—"}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
