import {
  decodeServerMessage,
  encodeInput,
  encodeJoin,
  encodePing,
  encodeSpectate,
  Snapshot,
  SPECTATE_AUTO_FOLLOW,
} from "./protocol";
import { ArenaRenderer } from "./renderer";
import { CONTROL_LABELS, SNAKE_SKINS } from "./skins";

const isTrainingView = window.location.pathname.startsWith("/training");
let debugEnabled = isTrainingView;

const arenaCanvas = document.getElementById("arena-canvas") as HTMLCanvasElement;
const minimapCanvas = document.getElementById("minimap-canvas") as HTMLCanvasElement;
const hudEl = document.getElementById("hud") as HTMLElement;
const leaderboardEl = document.getElementById("leaderboard") as HTMLElement;
const leaderboardList = document.getElementById("leaderboard-list") as HTMLOListElement;
const hudMass = document.getElementById("hud-mass") as HTMLElement;
const hudRank = document.getElementById("hud-rank") as HTMLElement;
const hudFps = document.getElementById("hud-fps") as HTMLElement;
const hudPing = document.getElementById("hud-ping") as HTMLElement;
const hudDebugBadge = document.getElementById("hud-debug-badge") as HTMLElement;

const joinDialog = document.getElementById("join-dialog") as HTMLDialogElement;
const joinForm = document.getElementById("join-form") as HTMLFormElement;
const nicknameInput = document.getElementById("nickname-input") as HTMLInputElement;
const skinPicker = document.getElementById("skin-picker") as HTMLElement;
const deathSummary = document.getElementById("death-summary") as HTMLElement;
const spectateBtn = document.getElementById("spectate-button") as HTMLButtonElement;

const spectateBar = document.getElementById("spectate-bar") as HTMLElement;
const specName = document.getElementById("spec-name") as HTMLElement;
const specPrev = document.getElementById("spec-prev") as HTMLButtonElement;
const specNext = document.getElementById("spec-next") as HTMLButtonElement;
const specFree = document.getElementById("spec-free") as HTMLButtonElement;
const specOnnx = document.getElementById("spec-onnx") as HTMLButtonElement;
const specDebug = document.getElementById("spec-debug") as HTMLButtonElement;
const specPlay = document.getElementById("spec-play") as HTMLButtonElement;

const rlPanel = document.getElementById("rl-panel") as HTMLElement;
const rlStatusPill = document.getElementById("rl-status-pill") as HTMLElement;
const rlModelInfo = document.getElementById("rl-model-info") as HTMLElement;
const rlStepsInfo = document.getElementById("rl-steps-info") as HTMLElement;
const rlRewardInfo = document.getElementById("rl-reward-info") as HTMLElement;
const rlProgressBar = document.getElementById("rl-progress-bar") as HTMLElement;
const rlSparkline = document.getElementById("rl-sparkline") as unknown as SVGSVGElement;

// Training-only controls remain hidden on standard `/` page.
if (isTrainingView) {
  document.title = "FamilySlither.io — Training & Telemetry";
  specOnnx.hidden = false;
  specDebug.hidden = false;
} else {
  rlPanel.hidden = true;
  specOnnx.hidden = true;
  specDebug.hidden = true;
  hudDebugBadge.hidden = true;
}

function syncDebugBadge(): void {
  hudDebugBadge.hidden = !(isTrainingView && debugEnabled);
  specDebug.classList.toggle("is-active", isTrainingView && debugEnabled);
}
syncDebugBadge();

const renderer = new ArenaRenderer(arenaCanvas, minimapCanvas);
window.addEventListener("resize", () => renderer.resize());

// Build skin swatches
let selectedSkin = 0;
SNAKE_SKINS.forEach((skin, idx) => {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "skin-swatch";
  btn.title = skin.name;
  btn.setAttribute("aria-label", skin.name);
  btn.setAttribute("aria-pressed", idx === 0 ? "true" : "false");
  btn.style.background = `linear-gradient(135deg, ${skin.colors[0]}, ${skin.colors[1]})`;
  btn.addEventListener("click", () => {
    selectedSkin = idx;
    for (const child of skinPicker.children) {
      child.setAttribute("aria-pressed", "false");
    }
    btn.setAttribute("aria-pressed", "true");
  });
  skinPicker.appendChild(btn);
});

// Prevent Esc from dismissing the mandatory join modal before playing/spectating
joinDialog.addEventListener("cancel", (e) => e.preventDefault());

let ws: WebSocket | null = null;
let prevSnapshot: Snapshot | null = null;
let currSnapshot: Snapshot | null = null;
let tickRateHz = 30;
let playing = false;
let spectating = false;
let freeRoam = false;
let followSnakeId = SPECTATE_AUTO_FOLLOW;

let targetAngle = 0;
let isBoosting = false;
let lastInputSentAt = 0;
let lastCamSyncAt = 0;
let pingTimer: number | null = null;

// Free-roam panning state
let isDragging = false;
let dragLastX = 0;
let dragLastY = 0;
const panKeys = new Set<string>();

function syncSpectateUi(): void {
  arenaCanvas.classList.toggle("is-spectating", spectating);
  arenaCanvas.classList.toggle("is-dragging", spectating && isDragging);
  specFree.classList.toggle("is-active", spectating && freeRoam);
}

function buildWsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws`;
}

function ensureSocket(onReady: () => void): void {
  if (ws && ws.readyState === WebSocket.OPEN) {
    onReady();
    return;
  }

  ws?.close();
  ws = new WebSocket(buildWsUrl());
  ws.binaryType = "arraybuffer";

  ws.addEventListener("open", () => {
    onReady();
    if (pingTimer !== null) window.clearInterval(pingTimer);
    pingTimer = window.setInterval(() => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(encodePing(performance.now()));
      }
    }, 1000);
  });

  ws.addEventListener("message", (ev) => {
    if (!(ev.data instanceof ArrayBuffer)) return;
    const now = performance.now();
    const msg = decodeServerMessage(ev.data, now);
    if (!msg) return;

    if (msg.type === "welcome") {
      tickRateHz = msg.tickRateHz;
      playing = msg.snakeId !== 0;
      spectating = msg.snakeId === 0;
      if (playing) {
        freeRoam = false;
      }
      hudEl.hidden = false;
      leaderboardEl.hidden = false;
      leaderboardEl.classList.toggle("spectating", spectating);
      minimapCanvas.hidden = false;
      spectateBar.hidden = !spectating;
      syncSpectateUi();
      if (joinDialog.open) joinDialog.close();
    } else if (msg.type === "snapshot") {
      prevSnapshot = currSnapshot;
      currSnapshot = msg.snapshot;
      updateHudAndLeaderboard(currSnapshot);
    } else if (msg.type === "pong") {
      const rtt = Math.max(0, Math.round(now - msg.clientTimeMs));
      hudPing.textContent = `${rtt} ms`;
    } else if (msg.type === "death") {
      playing = false;
      isBoosting = false;
      const reasonText = msg.reason === 0 ? "hit the arena boundary" : "collided with another snake";
      deathSummary.textContent = `You ${reasonText}! Final length: ${Math.round(msg.finalMass)}`;
      deathSummary.hidden = false;
      if (!joinDialog.open) joinDialog.showModal();
    }
  });

  ws.addEventListener("close", () => {
    if (pingTimer !== null) {
      window.clearInterval(pingTimer);
      pingTimer = null;
    }
    if (playing || spectating) {
      playing = false;
      spectating = false;
      freeRoam = false;
      isDragging = false;
      spectateBar.hidden = true;
      syncSpectateUi();
      deathSummary.textContent = "Disconnected from server. Click Play or Observe to reconnect.";
      deathSummary.hidden = false;
      if (!joinDialog.open) joinDialog.showModal();
    }
  });
}

function connectAndJoin(name: string, skinId: number): void {
  freeRoam = false;
  const allowDebug = isTrainingView && debugEnabled;
  ensureSocket(() => {
    ws?.send(encodeJoin(name, skinId, allowDebug));
  });
}

function connectAndSpectate(targetId: number): void {
  followSnakeId = targetId;
  freeRoam = targetId === 0;
  syncSpectateUi();
  const cam = renderer.getCamera();
  const allowDebug = isTrainingView && debugEnabled;
  ensureSocket(() => {
    ws?.send(encodeSpectate(allowDebug, followSnakeId, cam.x, cam.y));
  });
}

function enterFreeRoam(): void {
  if (!spectating) return;
  if (!freeRoam) {
    freeRoam = true;
    followSnakeId = 0;
    syncSpectateUi();
    specName.textContent = "Free Roam";
    syncFreeRoamCamera(true);
  }
}

function syncFreeRoamCamera(force = false): void {
  if (!spectating || !freeRoam || !ws || ws.readyState !== WebSocket.OPEN) return;
  const now = performance.now();
  if (!force && now - lastCamSyncAt < 120) return;
  lastCamSyncAt = now;
  const cam = renderer.getCamera();
  ws.send(encodeSpectate(isTrainingView && debugEnabled, 0, cam.x, cam.y));
}

function cycleSpectateTarget(delta: number): void {
  if (!currSnapshot) return;
  const ids = Array.from(currSnapshot.snakes.keys()).sort((a, b) => a - b);
  if (ids.length === 0) return;
  const curIdx = freeRoam ? -1 : ids.indexOf(currSnapshot.viewerSnakeId);
  const nextIdx = curIdx < 0 ? 0 : (curIdx + delta + ids.length) % ids.length;
  connectAndSpectate(ids[nextIdx]);
}

function followTopOnnxBot(): void {
  if (!currSnapshot) return;
  let bestId = SPECTATE_AUTO_FOLLOW;
  let bestMass = -1;
  for (const [id, s] of currSnapshot.snakes) {
    if (s.control === 2 && s.mass > bestMass) {
      bestMass = s.mass;
      bestId = id;
    }
  }
  connectAndSpectate(bestId);
}

function updateHudAndLeaderboard(snap: Snapshot): void {
  const followed = freeRoam ? undefined : snap.snakes.get(snap.viewerSnakeId);
  if (followed) {
    hudMass.textContent = String(Math.round(followed.mass));
    if (spectating) {
      if (isTrainingView) {
        const tag = CONTROL_LABELS[followed.control]?.tag ?? "BOT";
        specName.textContent = `${followed.name} [${tag}]`;
      } else {
        specName.textContent = followed.name;
      }
    }
  } else if (spectating) {
    hudMass.textContent = "-";
    specName.textContent = freeRoam ? "Free Roam" : "Free Roam";
  }

  let rankText = `- / ${snap.totalSnakes}`;
  leaderboardList.textContent = "";
  snap.leaderboard.forEach((entry, idx) => {
    const isFocused = !freeRoam && entry.id === snap.viewerSnakeId;
    if (isFocused) {
      rankText = `${idx + 1} / ${snap.totalSnakes}`;
    }
    const li = document.createElement("li");
    if (isFocused) li.className = "is-self";

    const nameSpan = document.createElement("span");
    nameSpan.className = "lb-name";
    nameSpan.textContent = entry.name;

    const massSpan = document.createElement("span");
    massSpan.className = "lb-mass";
    massSpan.textContent = String(Math.round(entry.mass));

    li.append(nameSpan, massSpan);
    if (spectating) {
      li.title = `Focus ${entry.name}`;
      li.addEventListener("click", () => connectAndSpectate(entry.id));
    }
    leaderboardList.appendChild(li);
  });
  hudRank.textContent = rankText;
}

function sendCurrentInput(force = false): void {
  if (!playing || !ws || ws.readyState !== WebSocket.OPEN) return;
  const now = performance.now();
  if (!force && now - lastInputSentAt < 25) return;
  lastInputSentAt = now;
  ws.send(encodeInput(targetAngle, isBoosting));
}

// Pointer & keyboard controls
arenaCanvas.addEventListener("pointermove", (e) => {
  if (spectating && isDragging) {
    const dx = e.clientX - dragLastX;
    const dy = e.clientY - dragLastY;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    if (Math.abs(dx) > 0 || Math.abs(dy) > 0) {
      enterFreeRoam();
      const cam = renderer.getCamera();
      const radius = currSnapshot?.arenaRadius ?? 4000;
      renderer.panCamera(-dx / cam.zoom, -dy / cam.zoom, radius);
      syncFreeRoamCamera();
    }
    return;
  }
  if (!playing) return;
  const cx = window.innerWidth / 2;
  const cy = window.innerHeight / 2;
  targetAngle = Math.atan2(e.clientY - cy, e.clientX - cx);
  sendCurrentInput();
});

arenaCanvas.addEventListener("pointerdown", (e) => {
  if (spectating) {
    isDragging = true;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    arenaCanvas.setPointerCapture(e.pointerId);
    syncSpectateUi();
    return;
  }
  if (!playing) return;
  const cx = window.innerWidth / 2;
  const cy = window.innerHeight / 2;
  targetAngle = Math.atan2(e.clientY - cy, e.clientX - cx);
  isBoosting = true;
  sendCurrentInput(true);
});

window.addEventListener("pointerup", () => {
  if (isDragging) {
    isDragging = false;
    syncSpectateUi();
    syncFreeRoamCamera(true);
  }
  if (isBoosting) {
    isBoosting = false;
    sendCurrentInput(true);
  }
});

arenaCanvas.addEventListener(
  "wheel",
  (e) => {
    if (!spectating) return;
    e.preventDefault();
    const factor = e.deltaY > 0 ? 0.92 : 1.08;
    renderer.adjustZoom(factor);
  },
  { passive: false }
);

const PAN_KEY_CODES = new Set([
  "KeyW",
  "KeyA",
  "KeyS",
  "KeyD",
  "ArrowUp",
  "ArrowLeft",
  "ArrowDown",
  "ArrowRight",
]);

window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && playing && !isBoosting) {
    e.preventDefault();
    isBoosting = true;
    sendCurrentInput(true);
  } else if (spectating && !joinDialog.open && PAN_KEY_CODES.has(e.code)) {
    e.preventDefault();
    panKeys.add(e.code);
    enterFreeRoam();
  }
});

window.addEventListener("keyup", (e) => {
  if (e.code === "Space" && isBoosting) {
    isBoosting = false;
    sendCurrentInput(true);
  }
  if (panKeys.delete(e.code)) {
    syncFreeRoamCamera(true);
  }
});

// Dialog & spectator button handlers
joinForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const name = nicknameInput.value.trim() || "Player";
  deathSummary.hidden = true;
  connectAndJoin(name, selectedSkin);
});

spectateBtn.addEventListener("click", () => {
  deathSummary.hidden = true;
  // Standard `/` view never enables debug rays or training telemetry.
  debugEnabled = isTrainingView;
  syncDebugBadge();
  connectAndSpectate(SPECTATE_AUTO_FOLLOW);
});

specPrev.addEventListener("click", () => cycleSpectateTarget(-1));
specNext.addEventListener("click", () => cycleSpectateTarget(1));
specFree.addEventListener("click", () => enterFreeRoam());
specOnnx.addEventListener("click", () => followTopOnnxBot());
specDebug.addEventListener("click", () => {
  if (!isTrainingView) return;
  debugEnabled = !debugEnabled;
  syncDebugBadge();
  if (spectating) {
    const target = freeRoam ? 0 : currSnapshot?.viewerSnakeId ?? SPECTATE_AUTO_FOLLOW;
    connectAndSpectate(target);
  }
});
specPlay.addEventListener("click", () => {
  spectating = false;
  freeRoam = false;
  isDragging = false;
  panKeys.clear();
  spectateBar.hidden = true;
  leaderboardEl.classList.remove("spectating");
  syncSpectateUi();
  deathSummary.hidden = true;
  if (!joinDialog.open) joinDialog.showModal();
});

// Live RL training stats polling (`/api/rl/stats`) — ONLY on `/training`
interface RlHistoryPoint {
  step: number;
  reward: number;
  mass: number;
  sps: number;
}

interface RlStatsPayload {
  onnx_bots_active: number;
  onnx_model_version: number;
  training: {
    status: string;
    update: number;
    num_updates: number;
    global_step: number;
    total_timesteps: number;
    sps: number;
    mean_reward: number;
    mean_mass: number;
    episodes_completed: number;
    checkpoint_version: number;
    history: RlHistoryPoint[];
  } | null;
}

function renderSparkline(points: RlHistoryPoint[]): void {
  rlSparkline.textContent = "";
  if (points.length < 2) return;

  const w = 220;
  const h = 48;
  const pad = 4;

  const makePath = (vals: number[], stroke: string) => {
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const span = Math.max(1e-5, max - min);
    const coords = vals.map((v, i) => {
      const x = pad + (i / (vals.length - 1)) * (w - pad * 2);
      const y = h - pad - ((v - min) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const poly = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", stroke);
    poly.setAttribute("stroke-width", "1.8");
    poly.setAttribute("points", coords.join(" "));
    rlSparkline.appendChild(poly);
  };

  makePath(points.map((p) => p.mass), "#38bdf8");
  makePath(points.map((p) => p.reward), "#e879f9");
}

async function pollRlStats(): Promise<void> {
  if (!isTrainingView) return;
  try {
    const res = await fetch("/api/rl/stats");
    if (!res.ok) return;
    const data = (await res.json()) as RlStatsPayload;
    rlPanel.hidden = false;

    rlModelInfo.textContent = `v${data.onnx_model_version} · ${data.onnx_bots_active} bots`;

    if (data.training) {
      const t = data.training;
      const isLive = t.status === "training";
      rlStatusPill.textContent = t.status.toUpperCase();
      rlStatusPill.classList.toggle("is-live", isLive);
      const pct = Math.min(100, Math.round((t.global_step / Math.max(1, t.total_timesteps)) * 100));
      rlProgressBar.style.width = `${pct}%`;
      rlStepsInfo.textContent = `${(t.global_step / 1000).toFixed(1)}k (${pct}%) · ${t.sps.toLocaleString()} SPS`;
      rlRewardInfo.textContent = `${t.mean_mass.toFixed(1)} · ${t.mean_reward >= 0 ? "+" : ""}${t.mean_reward.toFixed(3)}`;
      renderSparkline(t.history ?? []);
    } else {
      rlStatusPill.textContent = "WAITING";
      rlStatusPill.classList.remove("is-live");
      rlProgressBar.style.width = "0%";
      rlStepsInfo.textContent = "Run train_ppo.py";
      rlRewardInfo.textContent = "--";
      rlSparkline.textContent = "";
    }
  } catch {
    // Ignore transient network errors
  }
}

if (isTrainingView) {
  window.setInterval(pollRlStats, 1500);
  pollRlStats();
}

// Expose lightweight debug hook for Playwright E2E inspection
declare global {
  interface Window {
    __slitherDebug?: {
      isPlaying: () => boolean;
      isSpectating: () => boolean;
      isFreeRoam: () => boolean;
      isTrainingView: () => boolean;
      getTick: () => number;
      getSnakeCount: () => number;
      isDebugEnabled: () => boolean;
    };
  }
}

window.__slitherDebug = {
  isPlaying: () => playing,
  isSpectating: () => spectating,
  isFreeRoam: () => freeRoam,
  isTrainingView: () => isTrainingView,
  getTick: () => currSnapshot?.tick ?? 0,
  getSnakeCount: () => currSnapshot?.snakes.size ?? 0,
  isDebugEnabled: () => isTrainingView && debugEnabled,
};

// Render & FPS loop
let fpsFrames = 0;
let fpsLastSample = performance.now();
let lastFrameAt = performance.now();

function frame(now: number): void {
  const dtSec = Math.min(0.1, Math.max(0, (now - lastFrameAt) / 1000));
  lastFrameAt = now;

  // Smooth WASD / Arrow camera panning while in observer mode
  if (spectating && panKeys.size > 0) {
    let vx = 0;
    let vy = 0;
    if (panKeys.has("KeyA") || panKeys.has("ArrowLeft")) vx -= 1;
    if (panKeys.has("KeyD") || panKeys.has("ArrowRight")) vx += 1;
    if (panKeys.has("KeyW") || panKeys.has("ArrowUp")) vy -= 1;
    if (panKeys.has("KeyS") || panKeys.has("ArrowDown")) vy += 1;
    if (vx !== 0 || vy !== 0) {
      const len = Math.hypot(vx, vy);
      const cam = renderer.getCamera();
      const speed = 780 / Math.max(0.35, cam.zoom);
      const radius = currSnapshot?.arenaRadius ?? 4000;
      renderer.panCamera((vx / len) * speed * dtSec, (vy / len) * speed * dtSec, radius);
      syncFreeRoamCamera();
    }
  }

  fpsFrames++;
  if (now - fpsLastSample >= 500) {
    const fps = Math.round((fpsFrames * 1000) / (now - fpsLastSample));
    hudFps.textContent = String(fps);
    fpsFrames = 0;
    fpsLastSample = now;
  }

  renderer.render(
    prevSnapshot,
    currSnapshot,
    now,
    tickRateHz,
    isTrainingView && debugEnabled,
    spectating && freeRoam
  );
  requestAnimationFrame(frame);
}

if (isTrainingView) {
  debugEnabled = true;
  syncDebugBadge();
  connectAndSpectate(SPECTATE_AUTO_FOLLOW);
} else {
  joinDialog.showModal();
}
requestAnimationFrame(frame);
