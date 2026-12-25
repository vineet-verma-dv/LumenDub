import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        void: {
          DEFAULT: "#0A0A0A",
          soft: "#111111",
          panel: "#161616",
          lift: "#1C1C1C",
        },
        pearl: {
          DEFAULT: "#F5F2EB",
          dim: "#E8E4DA",
          mute: "#C9C3B5",
          faint: "#A39C8E",
        },
        gold: {
          DEFAULT: "#C4A574",
          soft: "#D4BC94",
          deep: "#9A7B4F",
        },
        ink: {
          50: "#F5F2EB",
          100: "#E8E4DA",
          200: "#C9C3B5",
          300: "#8A8478",
          400: "#5C574E",
          500: "#3D3933",
          600: "#2A2722",
          700: "#1C1C1C",
          800: "#161616",
          900: "#0A0A0A",
        },
        accent: {
          DEFAULT: "#C4A574",
          soft: "#D4BC94",
          dim: "#9A7B4F",
          glow: "rgba(196, 165, 116, 0.18)",
        },
      },
      fontFamily: {
        display: ["var(--font-display)", "Georgia", "serif"],
        sans: ["var(--font-sans)", "Segoe UI", "sans-serif"],
      },
      boxShadow: {
        panel: "0 1px 0 rgba(245,242,235,0.04), 0 24px 64px rgba(0,0,0,0.55)",
        lift: "0 12px 40px rgba(0,0,0,0.35)",
        glow: "0 0 0 1px rgba(196,165,116,0.25), 0 0 40px rgba(196,165,116,0.08)",
      },
      keyframes: {
        "fade-up": {
          "0%": { opacity: "0", transform: "translateY(12px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        pulsebar: {
          "0%, 100%": { opacity: "0.35", transform: "scaleX(0.55)" },
          "50%": { opacity: "1", transform: "scaleX(1)" },
        },
        "aperture-spin": {
          "0%": { transform: "rotate(0deg)" },
          "100%": { transform: "rotate(360deg)" },
        },
        "aperture-pulse": {
          "0%, 100%": { opacity: "0.35", transform: "scale(0.92)" },
          "50%": { opacity: "1", transform: "scale(1)" },
        },
        "wave-pulse": {
          "0%, 100%": { opacity: "0.25", strokeDashoffset: "24" },
          "50%": { opacity: "0.85", strokeDashoffset: "0" },
        },
        "core-breathe": {
          "0%, 100%": { transform: "scale(0.85)", opacity: "0.6" },
          "50%": { transform: "scale(1.15)", opacity: "1" },
        },
        "orbit-sweep": {
          "0%": { transform: "rotate(0deg)" },
          "100%": { transform: "rotate(360deg)" },
        },
      },
      animation: {
        "fade-up": "fade-up 0.55s ease-out both",
        pulsebar: "pulsebar 1.6s ease-in-out infinite",
        "aperture-spin": "aperture-spin 8s linear infinite",
        "aperture-pulse": "aperture-pulse 2.2s ease-in-out infinite",
        "wave-pulse": "wave-pulse 1.8s ease-in-out infinite",
        "core-breathe": "core-breathe 1.6s ease-in-out infinite",
        "orbit-sweep": "orbit-sweep 2.4s linear infinite",
      },
      backgroundImage: {
        mesh: "radial-gradient(900px 520px at 15% -10%, rgba(245,242,235,0.07), transparent 55%), radial-gradient(700px 420px at 90% 10%, rgba(196,165,116,0.08), transparent 50%), linear-gradient(180deg, #0A0A0A 0%, #111111 50%, #0A0A0A 100%)",
        "mesh-light": "radial-gradient(900px 480px at 10% -10%, rgba(196,165,116,0.12), transparent 50%), linear-gradient(180deg, #F5F2EB 0%, #EDE9DF 100%)",
      },
    },
  },
  plugins: [],
};

export default config;
