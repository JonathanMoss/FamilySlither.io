export interface SnakeSkin {
  name: string;
  colors: string[];
  glow: string;
}

export const SNAKE_SKINS: SnakeSkin[] = [
  { name: "Neon Cyan", colors: ["#38bdf8", "#0284c7", "#7dd3fc"], glow: "rgba(56, 189, 248, 0.55)" },
  { name: "Emerald", colors: ["#34d399", "#059669", "#6ee7b7"], glow: "rgba(52, 211, 153, 0.55)" },
  { name: "Solar Flare", colors: ["#fb923c", "#ea580c", "#fde047"], glow: "rgba(251, 146, 60, 0.55)" },
  { name: "Cyber Pink", colors: ["#f472b6", "#db2777", "#fbcfe8"], glow: "rgba(244, 114, 182, 0.55)" },
  { name: "Amethyst", colors: ["#c084fc", "#7e22ce", "#e9d5ff"], glow: "rgba(192, 132, 252, 0.55)" },
  { name: "Crimson", colors: ["#fb7185", "#e11d48", "#fda4af"], glow: "rgba(251, 113, 133, 0.55)" },
  { name: "Rainbow", colors: ["#f43f5e", "#fb923c", "#facc15", "#4ade80", "#38bdf8", "#a855f7"], glow: "rgba(168, 85, 247, 0.55)" },
  { name: "Gold Rush", colors: ["#facc15", "#ca8a04", "#fef08a"], glow: "rgba(250, 204, 21, 0.55)" },
  { name: "Mint Frost", colors: ["#2dd4bf", "#0d9488", "#99f6e4"], glow: "rgba(45, 212, 191, 0.55)" },
  { name: "Cobalt", colors: ["#60a5fa", "#2563eb", "#bfdbfe"], glow: "rgba(96, 165, 250, 0.55)" },
  { name: "Coral", colors: ["#f87171", "#f59e0b", "#fca5a5"], glow: "rgba(248, 113, 113, 0.55)" },
  { name: "Ghost", colors: ["#e2e8f0", "#94a3b8", "#f8fafc"], glow: "rgba(226, 232, 240, 0.55)" },
];

export const PELLET_COLORS: string[] = [
  "#38bdf8",
  "#4ade80",
  "#facc15",
  "#fb7185",
  "#c084fc",
  "#fb923c",
  "#2dd4bf",
  "#f472b6",
  "#a3e635",
  "#60a5fa",
  "#fde047",
  "#e879f9",
  "#34d399",
  "#f87171",
  "#818cf8",
  "#ffffff",
];

export const CONTROL_LABELS: Record<number, { tag: string; icon: string; color: string }> = {
  0: { tag: "HUMAN", icon: "👤", color: "#38bdf8" },
  1: { tag: "BOT", icon: "🤖", color: "#94a3b8" },
  2: { tag: "ONNX", icon: "🧠", color: "#c084fc" },
  3: { tag: "AGENT", icon: "⚡", color: "#4ade80" },
};
