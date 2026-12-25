"use client";

import { LogoMark } from "./LogoMark";

type BrandLoaderProps = {
  label?: string;
  fullscreen?: boolean;
  size?: number;
};

/** Custom loading animation built from the Lumen aperture logo. */
export function BrandLoader({
  label = "Working…",
  fullscreen = false,
  size = 56,
}: BrandLoaderProps) {
  const body = (
    <div className="brand-loader" role="status" aria-live="polite" aria-label={label}>
      <div className="brand-loader__orbit" style={{ width: size + 28, height: size + 28 }}>
        <span className="brand-loader__sweep" aria-hidden />
        <span className="brand-loader__halo" aria-hidden />
        <LogoMark size={size} animated className="brand-loader__mark text-pearl" />
      </div>
      {label ? <p className="brand-loader__label">{label}</p> : null}
    </div>
  );

  if (!fullscreen) return body;
  return <div className="brand-loader__screen">{body}</div>;
}
