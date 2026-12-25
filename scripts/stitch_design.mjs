/**
 * One-shot Stitch design generation for Lumen Dub.
 * Usage: STITCH_API_KEY=... node scripts/stitch_design.mjs
 * Does not write the API key to disk.
 */
import { writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const frontendRoot = join(__dirname, "..", "frontend");
const sdkEntry = join(frontendRoot, "node_modules", "@google", "stitch-sdk", "dist", "src", "index.js");
if (!existsSync(sdkEntry)) {
  console.error("Missing @google/stitch-sdk. Run: cd frontend && npm install @google/stitch-sdk");
  process.exit(1);
}
const { Stitch, StitchToolClient } = await import(pathToFileURL(sdkEntry).href);

const outDir = join(__dirname, "..", "docs", "stitch");
mkdirSync(outDir, { recursive: true });

const apiKey = process.env.STITCH_API_KEY;
if (!apiKey) {
  console.error("STITCH_API_KEY is required");
  process.exit(1);
}

const DESIGN_PROMPT_PREFIX = `
Brand: Lumen Dub — local AI video dubbing & lip-sync studio.
Visual system (strict):
- Background: pure black #0A0A0A
- Surfaces: soft charcoal #141414 with hairline borders #2A2A2A
- Primary text / light surfaces: pearl white #F7F4EF
- Secondary text: warm gray #A8A29E
- Accent (sparingly): warm gold #C9A227 for CTAs and focus
- Supporting context accent: soft teal #3D9B8F only for success/progress
- Typography: refined editorial display + clean geometric sans
- Aesthetic: premium minimal SaaS, cinematic, lots of negative space, no purple gradients, no clutter, no neon glow spam
- Logo mark: circular aperture / lens with a crescent sound-wave cut (pearl on black)
Device: DESKTOP web app, max-width content ~1120px, sticky header with logo + nav.
`.trim();

const screens = [
  {
    name: "home",
    prompt: `${DESIGN_PROMPT_PREFIX}

Design the LANDING page for Lumen Dub.
First viewport is one composition: oversized brand name "Lumen Dub", one short headline about local AI dubbing Hindi→English, one supporting sentence, primary CTA "Open studio", secondary "Diagnostics".
Full-bleed dark cinematic atmosphere with subtle film-grain / aperture motif — NOT a dashboard.
No cards in the hero. Keep it polished and memorable.`,
  },
  {
    name: "studio",
    prompt: `${DESIGN_PROMPT_PREFIX}

Design the STUDIO upload page.
Left: large pearl-bordered dashed dropzone for MP4/MOV with preview area.
Right: compact settings — source language, target language, voice mode, lip-sync model, subtitles, primary gold CTA "Start dubbing".
Clear hierarchy, generous spacing, premium form controls on black.`,
  },
  {
    name: "job",
    prompt: `${DESIGN_PROMPT_PREFIX}

Design the JOB processing page.
Top: job id + status + elapsed time.
Main: vertical pipeline progress list (Validate, Extract, Transcribe, Translate, TTS, Align, Lip-sync, Render, Verify) with gold active indicator and teal completed checkmarks.
Below: transcript review two-column editors (source / translated) and when complete side-by-side original vs dubbed video players with Download button.
Include a centered custom loading state concept using the circular aperture logo animating.`,
  },
  {
    name: "diagnostics",
    prompt: `${DESIGN_PROMPT_PREFIX}

Design the DIAGNOSTICS page.
Three metric tiles (API health, Compute device, System RAM) then expandable sections for NVIDIA, PyTorch, FFmpeg, model registry — monospace technical readouts on black panels with pearl labels. Calm, precise, premium ops aesthetic.`,
  },
];

const client = new StitchToolClient({ apiKey, timeout: 300_000 });
const stitch = new Stitch(client);

function extractProjectId(created) {
  if (!created) return null;
  if (typeof created === "string") return created.replace(/^projects\//, "");
  return (
    created.projectId ||
    created.id ||
    created.project?.projectId ||
    created.project?.id ||
    created.name?.replace?.(/^projects\//, "") ||
    created.result?.projectId ||
    created.result?.id ||
    null
  );
}

async function main() {
  console.log("Creating Stitch project…");
  const created = await client.callTool("create_project", {
    title: "Lumen Dub — Black Pearl",
  });
  console.log("create_project result", typeof created, JSON.stringify(created)?.slice(0, 400));
  const projectId = extractProjectId(created);
  writeFileSync(join(outDir, "project.json"), JSON.stringify(created, null, 2));
  if (!projectId) {
    console.error("Could not parse project id", created);
    process.exit(1);
  }
  console.log("projectId", projectId);
  const project = stitch.project(String(projectId).replace(/^projects\//, ""));

  const manifest = { projectId, screens: [] };

  for (const s of screens) {
    console.log("Generating", s.name, "…");
    try {
      const screen = await project.generate(s.prompt, "DESKTOP");
      const htmlUrl = await screen.getHtml().catch(() => null);
      const imageUrl = await screen.getImage().catch(() => null);
      const entry = {
        name: s.name,
        screenId: screen.screenId || screen.id,
        htmlUrl,
        imageUrl,
      };
      manifest.screens.push(entry);
      writeFileSync(join(outDir, `${s.name}.json`), JSON.stringify(entry, null, 2));
      console.log("  ok", entry.screenId);
    } catch (err) {
      console.error("  failed", s.name, err?.message || err);
      manifest.screens.push({ name: s.name, error: String(err?.message || err) });
    }
  }

  writeFileSync(join(outDir, "manifest.json"), JSON.stringify(manifest, null, 2));
  console.log("Wrote", join(outDir, "manifest.json"));
  await client.close();
}

main().catch(async (e) => {
  console.error(e);
  try {
    await client.close();
  } catch {}
  process.exit(1);
});
