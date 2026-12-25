"use client";

type LogoMarkProps = {
  size?: number;
  className?: string;
  animated?: boolean;
  title?: string;
};

/**
 * Lumen aperture mark (from Google Stitch design):
 * black disc, pearl crescent arc, gold optical path, equalizer bars.
 */
export function LogoMark({
  size = 32,
  className = "",
  animated = false,
  title = "Lumen Dub",
}: LogoMarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 120 120"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={`logo-mark ${animated ? "logo-mark--animated" : ""} ${className}`}
      role="img"
      aria-label={title}
    >
      <title>{title}</title>
      <circle
        cx="60"
        cy="60"
        r="58"
        className="logo-disc"
        fill="currentColor"
        fillOpacity="0.08"
        stroke="currentColor"
        strokeOpacity="0.2"
        strokeWidth="1.5"
      />
      <path
        d="M60 16 A44 44 0 0 1 104 60 A44 44 0 0 1 76 100"
        stroke="currentColor"
        strokeWidth="3"
        strokeLinecap="round"
        className="logo-crescent"
      />
      <path
        d="M42 28 A36 36 0 0 1 88 48"
        stroke="#C4A574"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeDasharray="2 6"
        className="logo-optical"
      />
      <g className="logo-bars" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
        <line x1="50" y1="52" x2="50" y2="68" className="logo-bar" />
        <line x1="56" y1="44" x2="56" y2="76" className="logo-bar" />
        <line x1="62" y1="40" x2="62" y2="80" className="logo-bar" />
        <line x1="68" y1="46" x2="68" y2="74" className="logo-bar" />
        <line x1="74" y1="54" x2="74" y2="66" className="logo-bar" />
        <line x1="80" y1="58" x2="80" y2="62" className="logo-bar" />
      </g>
      <circle cx="34" cy="60" r="2.5" fill="#C4A574" className="logo-core" />
    </svg>
  );
}
