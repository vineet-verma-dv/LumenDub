import Link from "next/link";
import { ArrowRight, PlayCircle } from "lucide-react";
import { LogoMark } from "@/components/LogoMark";

const SHOWCASE_JOB_ID =
  process.env.NEXT_PUBLIC_SHOWCASE_JOB_ID || "20bceb7f-d194-420f-a7ac-7f32d6e2ed21";

export default function HomePage() {
  return (
    <div className="animate-fade-up">
      <section className="relative min-h-[min(78vh,720px)] overflow-hidden rounded-[2rem] border border-pearl/10 bg-void-soft shadow-panel">
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(ellipse 70% 60% at 72% 35%, rgba(196,165,116,0.14), transparent 55%), radial-gradient(ellipse 50% 40% at 20% 80%, rgba(245,242,235,0.06), transparent 50%)",
          }}
        />
        <div
          className="pointer-events-none absolute inset-0 opacity-[0.06]"
          style={{
            backgroundImage:
              "linear-gradient(rgba(245,242,235,0.7) 1px, transparent 1px), linear-gradient(90deg, rgba(245,242,235,0.7) 1px, transparent 1px)",
            backgroundSize: "56px 56px",
            maskImage: "radial-gradient(ellipse at 65% 40%, black 15%, transparent 70%)",
          }}
        />

        <div className="relative flex min-h-[min(78vh,720px)] flex-col justify-end px-6 pb-12 pt-20 sm:px-12 sm:pb-16">
          <div className="mb-6 flex h-14 w-14 items-center justify-center rounded-full border border-pearl/20 bg-void/60 text-pearl shadow-glow">
            <LogoMark size={30} className="text-pearl" />
          </div>
          <p className="font-display text-5xl font-semibold tracking-[0.06em] text-pearl uppercase sm:text-7xl">
            Lumen Dub
          </p>
          <h1 className="mt-4 max-w-xl text-lg font-medium text-pearl-dim sm:text-xl">
            On-device AI dubbing
          </h1>
          <div className="mt-3 flex max-w-xl flex-wrap items-center gap-2">
            <p className="text-sm text-pearl-mute">
              Beta — currently converts Hindi and English
            </p>
            <span className="rounded-md border border-gold/35 bg-gold/10 px-2 py-0.5 text-[11px] font-medium tracking-wide text-gold">
              Many other languages to come
            </span>
          </div>
          <p className="mt-3 max-w-md text-sm leading-relaxed text-pearl-mute">
            Upload a clip, review the transcript, then generate a dubbed video with matched
            mouth motion. Your video stays on this machine.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link href="/studio" className="btn-primary">
              Open studio <ArrowRight className="h-4 w-4" />
            </Link>
            <Link href={`/jobs/${SHOWCASE_JOB_ID}`} className="btn-ghost">
              <PlayCircle className="h-4 w-4" /> View demo result
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
