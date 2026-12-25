"use client";

import { useEffect, useState } from "react";
import { Sparkles } from "lucide-react";

const FACTS = [
  "Your ears can tell when lip-sync is off by as little as 40 milliseconds — that’s why Lumen Dub spends so long on mouth motion.",
  "Hindi and English stress words differently, so good dubbing stretches or shortens phrases to keep the speaker looking natural.",
  "Whisper-style ASR models were trained on hundreds of thousands of hours of speech — then we run them entirely on your GPU.",
  "LatentSync doesn’t redraw the whole face every time; it focuses on the mouth region so the rest of the shot stays stable.",
  "Film dubbing once meant actors watching a loop of film and re-recording lines in real time — the original “looping” session.",
  "A talking-head clip is easier to dub than a wide shot: more pixels on the mouth means cleaner lip-sync.",
  "Voice cloning works from a short reference clip because modern TTS models learn timbre separately from the words being spoken.",
  "Crossfades between dubbed lines hide tiny timing gaps your brain would otherwise hear as clicks or jumps.",
  "On-device means your video never leaves this machine — only optional translation text may use a cloud API.",
  "Humans can follow a conversation even when audio and video are slightly out of sync — but once it’s obvious, it’s hard to un-see.",
  "Many “AI dubbing” demos cheat with still-image avatars. Lumen Dub keeps your original video and rewrites the mouth.",
  "GPU VRAM is the real bottleneck: we load one model at a time, then free it before the next stage starts.",
];

export function FunFactBox() {
  const [index, setIndex] = useState(() => Math.floor(Math.random() * FACTS.length));
  const [fade, setFade] = useState(true);

  useEffect(() => {
    const t = setInterval(() => {
      setFade(false);
      window.setTimeout(() => {
        setIndex((i) => (i + 1) % FACTS.length);
        setFade(true);
      }, 220);
    }, 8000);
    return () => clearInterval(t);
  }, []);

  return (
    <div className="panel flex gap-4 p-5">
      <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full border border-gold/35 bg-gold/10 text-gold">
        <Sparkles className="h-4 w-4" />
      </span>
      <div className="min-w-0">
        <p className="text-[11px] font-medium uppercase tracking-[0.16em] text-gold">Fun fact</p>
        <p
          className={`mt-1.5 text-sm leading-relaxed text-pearl-dim transition-opacity duration-200 ${
            fade ? "opacity-100" : "opacity-0"
          }`}
        >
          {FACTS[index]}
        </p>
      </div>
    </div>
  );
}
