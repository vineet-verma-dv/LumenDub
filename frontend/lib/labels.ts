/** Demo-friendly labels (no raw codes / slugs in primary UI). */

const LANG: Record<string, string> = {
  auto: "Auto-detect",
  en: "English",
  hi: "Hindi",
  zh: "Chinese",
  ja: "Japanese",
  ko: "Korean",
  de: "German",
  fr: "French",
  es: "Spanish",
  pt: "Portuguese",
  ru: "Russian",
  it: "Italian",
};

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

export function languageLabel(code: string): string {
  return LANG[code] || code;
}

export function titleCaseStage(raw: string): string {
  return raw
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/** Single clear status line, e.g. "Lip Syncing · 71%" (never duplicated). */
export function jobStatusLine(
  status: string,
  currentStage?: string | null,
  progress?: number | null,
): string {
  if (status === "waiting_for_review") return "Waiting for review";
  if (TERMINAL.has(status)) return titleCaseStage(status);

  const stage = (currentStage || "").trim();
  const primary =
    stage && stage !== status ? titleCaseStage(stage) : titleCaseStage(status);

  if (typeof progress === "number" && !Number.isNaN(progress)) {
    return `${primary} · ${Math.round(progress)}%`;
  }
  return primary;
}

/** True when a spinning indicator is misleading (stuck queue / zero progress). */
export function isLikelyStalled(
  status: string,
  progress: number,
  updatedAt?: string | null,
): boolean {
  if (TERMINAL.has(status) || status === "waiting_for_review") return false;
  if (status === "queued" && (progress || 0) <= 0) return true;
  if ((progress || 0) <= 0 && updatedAt) {
    const ageMs = Date.now() - new Date(updatedAt).getTime();
    if (Number.isFinite(ageMs) && ageMs > 15 * 60 * 1000) return true;
  }
  return false;
}
