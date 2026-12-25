/**
 * Generate Lumen Dub page designs via Google Stitch API.
 * Usage: STITCH_API_KEY=... node scripts/stitch-design.mjs
 */
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { Stitch, StitchToolClient, StitchError } from "@google/stitch-sdk";

const __dirname = dirname(fileURLToPath(import.meta.url));
const outDir = join(__dirname, "..", "design", "stitch");
const rootEnv = join(__dirname, "..", "..", ".env.local");

async function loadApiKey() {
  if (process.env.STITCH_API_KEY) return process.env.STITCH_API_KEY;
  try {
    const text = await readFile(rootEnv, "utf8");
    const m = text.match(/STITCH_API_KEY\s*=\s*(.+)/);
    if (m) return m[1].trim();
  } catch {
    /* missing */
  }
  throw new Error("STITCH_API_KEY not set (env or ../../.env.local)");
}

const DESIGN_SYSTEM = {
  displayName: "Lumen Pearl",
  theme: {
    colorMode: "DARK",
    colorVariant: "MONOCHROME",
    font: "GEIST",
    headlineFont: "SPACE_GROTESK",
    bodyFont: "GEIST",
    labelFont: "GEIST",
    roundness: "ROUND_EIGHT",
    customColor: "#F5F2EB",
    overridePrimaryColor: "#C4A574",
    overrideSecondaryColor: "#F5F2EB",
    overrideNeutralColor: "#0A0A0A",
    overrideTertiaryColor: "#8A8478",
  },
};

const SCREENS = [
  {
    id: "home",
    prompt: `Premium SaaS landing page for "Lumen Dub" — local AI video dubbing studio.
Brand: Lumen Dub. Logo: circular aperture mark (crescent light + sound wave) in pearl white on pure black.
Palette ONLY: pure black (#0A0A0A) background, pearl white (#F5F2EB) text/surfaces, restrained accent gold (#C4A574) for primary CTAs, soft graphite (#1A1A1A) panels, subtle warm pearl borders.
Layout: full-bleed hero with brand name as the dominant wordmark (hero-level), one short headline, one supporting sentence, one CTA group ("Open studio"), no cards in hero, no stat strips, no purple gradients, no clutter.
Typography: refined geometric sans, generous tracking on labels, elegant hierarchy.
Atmosphere: cinematic black with soft pearl light falloff — technical, calm, luxurious.
Desktop 1440px. Dark mode.`,
  },
  {
    id: "studio",
    prompt: `Studio upload page for Lumen Dub AI video dubbing.
Black (#0A0A0A) + pearl white (#F5F2EB) + gold accent (#C4A574) for primary button.
Left: large elegant dashed drop-zone for MP4/MOV with pearl border; video preview below when selected.
Right: polished form — source language, target language, voice mode, lip-sync model, subtitles — clean selects, not crowded.
Header with Lumen aperture logo + nav (Home, Studio, Diagnostics).
No purple, no neon glow spam. Minimal, premium SaaS. Desktop.`,
  },
  {
    id: "job",
    prompt: `Job progress page for Lumen Dub.
Black and pearl white aesthetic with gold accents.
Top: job id, status, elapsed time, cancel/delete actions.
Center: elegant vertical pipeline timeline (Validate → Extract → Transcribe → Translate → TTS → Align → Lip-sync → Render → Download) with progress bar and current stage message.
Transcript review section with source/translated textareas in graphite panels.
When complete: side-by-side original vs dubbed video players and pearl download button.
Custom loading uses animated aperture logo. Polished, calm, production SaaS. Desktop.`,
  },
  {
    id: "diagnostics",
    prompt: `Diagnostics / system capabilities page for Lumen Dub.
Black (#0A0A0A), pearl white (#F5F2EB), gold accent (#C4A574).
Header with logo. Three metric tiles: API health, compute device, system RAM.
Sections below as clean panels for NVIDIA, PyTorch, FFmpeg, model registry — monospace JSON in subtle inset.
Refined, technical, premium. Desktop.`,
  },
];

async function download(url, dest) {
  if (!url) return null;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed ${res.status} ${url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  await writeFile(dest, buf);
  return dest;
}

async function generateOne(project, screenDef) {
  console.log(`Generating ${screenDef.id}...`);
  let screen;
  try {
    screen = await project.generate(screenDef.prompt, "DESKTOP");
  } catch (err) {
    if (err instanceof StitchError && err.code === "CLARIFICATION_REQUIRED") {
      const reply = err.clarification?.suggestions?.[0] || "Keep black and pearl white premium aesthetic";
      console.log(`  clarification → ${reply}`);
      screen = await project.generate(reply, "DESKTOP");
    } else {
      throw err;
    }
  }
  const htmlUrl = await screen.getHtml();
  const imageUrl = await screen.getImage();
  const htmlPath = join(outDir, `${screenDef.id}.html`);
  const imgPath = join(outDir, `${screenDef.id}.png`);
  await download(htmlUrl, htmlPath);
  try {
    await download(imageUrl, imgPath);
  } catch (e) {
    console.warn(`  image skip: ${e.message}`);
  }
  return {
    id: screenDef.id,
    screenId: screen.screenId || screen.id,
    htmlUrl,
    imageUrl,
    htmlPath,
    imgPath,
  };
}

async function main() {
  await mkdir(outDir, { recursive: true });
  const API_KEY = await loadApiKey();
  const client = new StitchToolClient({ apiKey: API_KEY, timeout: 300_000 });
  const sdk = new Stitch(client);

  console.log("Creating Stitch project...");
  const created = await client.callTool("create_project", {
    title: "Lumen Dub — Pearl Black",
  });
  const projectId =
    created?.project?.projectId ||
    created?.projectId ||
    created?.name?.replace?.("projects/", "") ||
    created?.project?.name?.replace?.("projects/", "");
  console.log("Project:", projectId, JSON.stringify(created).slice(0, 400));

  if (!projectId) {
    throw new Error("No projectId from create_project: " + JSON.stringify(created));
  }

  const project = sdk.project(String(projectId));

  try {
    console.log("Creating design system...");
    await project.createDesignSystem(DESIGN_SYSTEM);
  } catch (e) {
    console.warn("Design system note:", e.message);
  }

  const results = [];
  for (const def of SCREENS) {
    try {
      results.push(await generateOne(project, def));
    } catch (e) {
      console.error(`Failed ${def.id}:`, e.code || "", e.message);
      results.push({ id: def.id, error: e.message });
    }
  }

  const manifest = {
    projectId,
    generatedAt: new Date().toISOString(),
    designSystem: DESIGN_SYSTEM,
    results,
  };
  await writeFile(join(outDir, "manifest.json"), JSON.stringify(manifest, null, 2));
  console.log("Done →", outDir);
  await client.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
