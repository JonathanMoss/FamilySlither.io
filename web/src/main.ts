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
import { SoundEngine } from "./sound";

const isTrainingView = window.location.pathname.startsWith("/training");
let debugEnabled = isTrainingView;

const arenaCanvas = document.getElementById("arena-canvas") as HTMLCanvasElement;
const minimapCanvas = document.getElementById("minimap-canvas") as HTMLCanvasElement;
const hudEl = document.getElementById("hud") as HTMLElement;
const hudToggleBtn = document.getElementById("hud-toggle") as HTMLButtonElement;
const hudSummaryEl = document.getElementById("hud-summary") as HTMLElement;
const leaderboardEl = document.getElementById("leaderboard") as HTMLElement;
const lbToggleBtn = document.getElementById("lb-toggle") as HTMLButtonElement;
const leaderboardList = document.getElementById("leaderboard-list") as HTMLOListElement;
const lbTabButtons = Array.from(document.querySelectorAll<HTMLButtonElement>(".lb-tab"));
const hudMass = document.getElementById("hud-mass") as HTMLElement;
const hudRank = document.getElementById("hud-rank") as HTMLElement;
const hudFps = document.getElementById("hud-fps") as HTMLElement;
const hudPing = document.getElementById("hud-ping") as HTMLElement;
const hudDebugBadge = document.getElementById("hud-debug-badge") as HTMLElement;
const muteBtn = document.getElementById("mute-btn") as HTMLButtonElement;
const zoomOutBtn = document.getElementById("zoom-out-btn") as HTMLButtonElement;
const zoomInBtn = document.getElementById("zoom-in-btn") as HTMLButtonElement;
const boostMeterWrap = document.getElementById("boost-meter-wrap") as HTMLElement;
const boostMeterBar = document.getElementById("boost-meter-bar") as HTMLElement;
const boostMeterText = document.getElementById("boost-meter-text") as HTMLElement;
const killFeedEl = document.getElementById("kill-feed") as HTMLElement;

const joinDialog = document.getElementById("join-dialog") as HTMLDialogElement;
const joinForm = document.getElementById("join-form") as HTMLFormElement;
const nicknameInput = document.getElementById("nickname-input") as HTMLInputElement;
const skinPicker = document.getElementById("skin-picker") as HTMLElement;
const deathSummary = document.getElementById("death-summary") as HTMLElement;
const spectateBtn = document.getElementById("spectate-button") as HTMLButtonElement;
const hofPanel = document.getElementById("hall-of-fame") as HTMLElement;
const hofList = document.getElementById("hof-list") as HTMLOListElement;

const spectateBar = document.getElementById("spectate-bar") as HTMLElement;
const specToggleBtn = document.getElementById("spec-toggle") as HTMLButtonElement;
const specName = document.getElementById("spec-name") as HTMLElement;
const specPrev = document.getElementById("spec-prev") as HTMLButtonElement;
const specNext = document.getElementById("spec-next") as HTMLButtonElement;
const specFree = document.getElementById("spec-free") as HTMLButtonElement;
const specOnnx = document.getElementById("spec-onnx") as HTMLButtonElement;
const specDebug = document.getElementById("spec-debug") as HTMLButtonElement;
const specPlay = document.getElementById("spec-play") as HTMLButtonElement;

const touchControls = document.getElementById("touch-controls") as HTMLElement;
const touchJoy = document.getElementById("touch-joy") as HTMLElement;
const touchKnob = document.getElementById("touch-knob") as HTMLElement;
const touchBoostBtn = document.getElementById("touch-boost") as HTMLButtonElement;

const rlPanel = document.getElementById("rl-panel") as HTMLElement;
const rlStatusPill = document.getElementById("rl-status-pill") as HTMLElement;
const rlModelInfo = document.getElementById("rl-model-info") as HTMLElement;
const rlStepsInfo = document.getElementById("rl-steps-info") as HTMLElement;
const rlRewardInfo = document.getElementById("rl-reward-info") as HTMLElement;
const rlProgressBar = document.getElementById("rl-progress-bar") as HTMLElement;
const rlSparkline = document.getElementById("rl-sparkline") as unknown as SVGSVGElement;

const sound = new SoundEngine();
function syncMuteButton(): void {
  muteBtn.textContent = sound.isMuted() ? "🔇 Muted" : "🔊 Sound On";
}
syncMuteButton();
muteBtn.addEventListener("click", () => {
  sound.toggleMute();
  syncMuteButton();
});

zoomOutBtn.addEventListener("click", () => renderer.adjustZoom(0.86));
zoomInBtn.addEventListener("click", () => renderer.adjustZoom(1.16));

// Foldable HUD, Leaderboard & Spectator bar (auto-folded on narrow mobile screens)
const isCompactScreen = window.innerWidth <= 768;

function initCollapsiblePanel(
  panel: HTMLElement,
  toggleBtn: HTMLButtonElement,
  storageKey: string,
  defaultCollapsed: boolean
): void {
  let collapsed = defaultCollapsed;
  try {
    const saved = window.localStorage.getItem(storageKey);
    if (saved === "1") collapsed = true;
    else if (saved === "0") collapsed = false;
  } catch {
    // Ignore storage errors
  }

  const apply = () => {
    panel.classList.toggle("is-collapsed", collapsed);
    toggleBtn.setAttribute("aria-expanded", collapsed ? "false" : "true");
  };
  apply();

  toggleBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  toggleBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    collapsed = !collapsed;
    apply();
    try {
      window.localStorage.setItem(storageKey, collapsed ? "1" : "0");
    } catch {
      // Ignore storage errors
    }
  });
}

initCollapsiblePanel(hudEl, hudToggleBtn, "family-slither-hud-collapsed", isCompactScreen);
initCollapsiblePanel(leaderboardEl, lbToggleBtn, "family-slither-lb-collapsed", isCompactScreen);
initCollapsiblePanel(spectateBar, specToggleBtn, "family-slither-spec-collapsed", false);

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

// Load saved nickname & skin from localStorage
const NAME_KEY = "family-slither-name";
const SKIN_KEY = "family-slither-skin";
let selectedSkin = 0;
try {
  const savedName = window.localStorage.getItem(NAME_KEY);
  if (savedName) nicknameInput.value = savedName.slice(0, 24);
  const savedSkin = Number(window.localStorage.getItem(SKIN_KEY));
  if (Number.isInteger(savedSkin) && savedSkin >= 0 && savedSkin < SNAKE_SKINS.length) {
    selectedSkin = savedSkin;
  }
} catch {
  // Ignore storage errors
}

// Build skin swatches
SNAKE_SKINS.forEach((skin, idx) => {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "skin-swatch";
  btn.title = skin.name;
  btn.setAttribute("aria-label", skin.name);
  btn.setAttribute("aria-pressed", idx === selectedSkin ? "true" : "false");
  btn.style.background = `linear-gradient(135deg, ${skin.colors[0]}, ${skin.colors[1]})`;
  btn.addEventListener("click", () => {
    selectedSkin = idx;
    try {
      window.localStorage.setItem(SKIN_KEY, String(idx));
    } catch {
      // Ignore storage errors
    }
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
let myPlayerName = "";
let activeLbTab: "current" | "rank" | "length" = "current";

interface SessionLbEntry {
  name: string;
  control: number;
  rank_points: number;
  total_length: number;
}
let sessionLbHistory: { by_rank: SessionLbEntry[]; by_length: SessionLbEntry[] } = {
  by_rank: [],
  by_length: [],
};

lbTabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = (btn.dataset.lbTab as "current" | "rank" | "length") || "current";
    activeLbTab = tab;
    lbTabButtons.forEach((b) => {
      const isActive = b === btn;
      b.classList.toggle("is-active", isActive);
      b.setAttribute("aria-selected", isActive ? "true" : "false");
    });
    if (tab !== "current") {
      void pollLeaderboardHistory();
    }
    if (currSnapshot) {
      updateHudAndLeaderboard(currSnapshot);
    }
  });
});

async function pollLeaderboardHistory(): Promise<void> {
  try {
    const res = await fetch("/api/leaderboard/history");
    if (!res.ok) return;
    const data = (await res.json()) as {
      by_rank?: SessionLbEntry[];
      by_length?: SessionLbEntry[];
    };
    sessionLbHistory = {
      by_rank: data.by_rank ?? [],
      by_length: data.by_length ?? [],
    };
    if (currSnapshot && activeLbTab !== "current") {
      updateHudAndLeaderboard(currSnapshot);
    }
  } catch {
    // Ignore transient errors
  }
}
window.setInterval(() => {
  if (!leaderboardEl.hidden && activeLbTab !== "current") {
    void pollLeaderboardHistory();
  }
}, 2000);

let targetAngle = 0;
let isBoosting = false;
let lastInputSentAt = 0;
let lastCamSyncAt = 0;
let pingTimer: number | null = null;

// Touch device detection
let isTouchDevice = window.matchMedia("(pointer: coarse)").matches || "ontouchstart" in window;
function syncTouchUi(): void {
  touchControls.hidden = !(playing && isTouchDevice);
}

// Free-roam panning & click-to-follow state
let isDragging = false;
let dragStartX = 0;
let dragStartY = 0;
let dragLastX = 0;
let dragLastY = 0;
let dragMoved = false;
const panKeys = new Set<string>();

function syncSpectateUi(): void {
  arenaCanvas.classList.toggle("is-spectating", spectating);
  arenaCanvas.classList.toggle("is-dragging", spectating && isDragging);
  specFree.classList.toggle("is-active", spectating && freeRoam);
  syncTouchUi();
}

function formatDuration(totalSecs: number): string {
  const mins = Math.floor(totalSecs / 60);
  const secs = totalSecs % 60;
  return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
}

function pushKillToast(killerName: string, victimName: string, victimMass: number): void {
  const toast = document.createElement("div");
  const isSelfKill = playing && killerName.length > 0 && killerName === myPlayerName;
  toast.className = isSelfKill ? "kill-toast is-self-kill" : "kill-toast";
  const massTag = Math.round(victimMass);
  if (killerName) {
    toast.textContent = `${killerName} eliminated ${victimName} (+${massTag})`;
  } else {
    toast.textContent = `${victimName} hit the arena wall (${massTag})`;
  }
  killFeedEl.appendChild(toast);
  while (killFeedEl.children.length > 4) {
    killFeedEl.firstElementChild?.remove();
  }
  window.setTimeout(() => toast.remove(), 4300);

  if (isSelfKill) {
    sound.playKill();
  }
}

interface ScoreRecord {
  name: string;
  mass: number;
  kills: number;
  survived_secs: number;
}

async function refreshHallOfFame(): Promise<void> {
  try {
    const res = await fetch("/api/highscores");
    if (!res.ok) return;
    const data = (await res.json()) as { top_length?: ScoreRecord[] };
    const records = data.top_length ?? [];
    if (records.length === 0) {
      hofPanel.hidden = true;
      return;
    }
    hofList.textContent = "";
    records.slice(0, 5).forEach((rec) => {
      const li = document.createElement("li");
      const nameSpan = document.createElement("span");
      nameSpan.textContent = rec.name;
      const metaSpan = document.createElement("span");
      metaSpan.className = "hof-meta";
      metaSpan.textContent = `${rec.mass} len · ${rec.kills}K · ${formatDuration(rec.survived_secs)}`;
      li.append(nameSpan, metaSpan);
      hofList.appendChild(li);
    });
    hofPanel.hidden = false;
  } catch {
    // Ignore transient network errors
  }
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
      prevSnapshot = null;
      if (playing) {
        freeRoam = false;
      }
      hudEl.hidden = false;
      leaderboardEl.hidden = false;
      leaderboardEl.classList.toggle("spectating", spectating);
      minimapCanvas.hidden = false;
      spectateBar.hidden = !spectating;
      boostMeterWrap.hidden = !playing;
      syncSpectateUi();
      if (joinDialog.open) joinDialog.close();
    } else if (msg.type === "snapshot") {
      prevSnapshot = currSnapshot;
      currSnapshot = msg.snapshot;
      const eat = renderer.onSnapshotReceived(
        currSnapshot,
        now,
        playing ? currSnapshot.viewerSnakeId : 0
      );
      if (eat.ateSelf) {
        sound.playEat(eat.ateBig);
      }
      updateHudAndLeaderboard(currSnapshot);
    } else if (msg.type === "kill_feed") {
      renderer.spawnDeathBurst(msg.x, msg.y, msg.victimMass);
      pushKillToast(msg.killerName, msg.victimName, msg.victimMass);
    } else if (msg.type === "pong") {
      const rtt = Math.max(0, Math.round(now - msg.clientTimeMs));
      hudPing.textContent = `${rtt} ms`;
    } else if (msg.type === "death") {
      playing = false;
      isBoosting = false;
      sound.playDeath();
      syncTouchUi();
      const cause =
        msg.reason === 0
          ? "Hit the arena boundary"
          : msg.killerName
            ? `Eliminated by ${msg.killerName}`
            : "Collided with another snake";
      const statsParts = [
        `Length ${Math.round(msg.finalMass)}`,
        msg.peakRank > 0 ? `Peak #${msg.peakRank}` : null,
        `${msg.kills} kill${msg.kills === 1 ? "" : "s"}`,
        msg.survivedSecs > 0 ? `Survived ${formatDuration(msg.survivedSecs)}` : null,
      ].filter(Boolean);
      deathSummary.textContent = `${cause} · ${statsParts.join(" · ")}`;
      deathSummary.hidden = false;
      void refreshHallOfFame();
      if (!joinDialog.open) joinDialog.showModal();
    }
  });

  ws.addEventListener("close", () => {
    if (pingTimer !== null) {
      window.clearInterval(pingTimer);
      pingTimer = null;
    }
    sound.setBoostHum(false);
    if (playing || spectating) {
      playing = false;
      spectating = false;
      freeRoam = false;
      isDragging = false;
      spectateBar.hidden = true;
      syncSpectateUi();
      deathSummary.textContent = "Disconnected from server. Click Play or Observe to reconnect.";
      deathSummary.hidden = false;
      void refreshHallOfFame();
      if (!joinDialog.open) joinDialog.showModal();
    }
  });
}

function connectAndJoin(name: string, skinId: number): void {
  myPlayerName = name;
  try {
    window.localStorage.setItem(NAME_KEY, name);
    window.localStorage.setItem(SKIN_KEY, String(skinId));
  } catch {
    // Ignore storage errors
  }
  freeRoam = false;
  sound.unlock();
  const allowDebug = isTrainingView && debugEnabled;
  ensureSocket(() => {
    ws?.send(encodeJoin(name, skinId, allowDebug));
  });
}

function connectAndSpectate(targetId: number): void {
  followSnakeId = targetId;
  freeRoam = targetId === 0;
  sound.setBoostHum(false);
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
    if (playing) {
      sound.setBoostHum(followed.isBoosting);
      const reserve = Math.max(0, followed.mass - 18.0);
      const pct = Math.min(100, Math.round((reserve / 60.0) * 100));
      boostMeterBar.style.width = `${pct}%`;
      boostMeterBar.classList.toggle("is-low", reserve < 4.0);
      boostMeterBar.classList.toggle("is-boosting", followed.isBoosting);
      boostMeterText.textContent =
        reserve < 1.0 ? "Empty" : followed.isBoosting ? "Active!" : `${Math.round(reserve)}`;
    }
    if (spectating) {
      const meta = CONTROL_LABELS[followed.control];
      const icon = meta?.icon ?? "🤖";
      if (isTrainingView) {
        specName.textContent = `${icon} ${followed.name} [${meta?.tag ?? "BOT"}]`;
      } else {
        specName.textContent = `${icon} ${followed.name}`;
      }
    }
  } else if (spectating) {
    hudMass.textContent = "-";
    specName.textContent = "Free Roam";
  }

  let rankText = `- / ${snap.totalSnakes}`;
  let shortRank = "-";
  snap.leaderboard.forEach((entry, idx) => {
    if (!freeRoam && entry.id === snap.viewerSnakeId) {
      rankText = `${idx + 1} / ${snap.totalSnakes}`;
      shortRank = `#${idx + 1}`;
    }
  });
  hudRank.textContent = rankText;
  const massDisplay = followed ? String(Math.round(followed.mass)) : "-";
  hudSummaryEl.textContent = `Len ${massDisplay} · ${shortRank}`;

  leaderboardList.textContent = "";
  if (activeLbTab === "current") {
    snap.leaderboard.forEach((entry, idx) => {
      const isFocused = !freeRoam && entry.id === snap.viewerSnakeId;
      const snake = snap.snakes.get(entry.id);
      const icon = CONTROL_LABELS[snake?.control ?? 1]?.icon ?? "🤖";
      const li = document.createElement("li");
      if (isFocused) li.className = "is-self";

      const nameSpan = document.createElement("span");
      nameSpan.className = "lb-name";
      const crown = idx === 0 ? "👑" : "";
      nameSpan.textContent = `${crown}${icon} ${entry.name}`;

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
  } else {
    const rows = activeLbTab === "rank" ? sessionLbHistory.by_rank : sessionLbHistory.by_length;
    rows.forEach((entry, idx) => {
      const icon = CONTROL_LABELS[entry.control]?.icon ?? "🤖";
      const li = document.createElement("li");
      if (playing && entry.control === 0 && entry.name === myPlayerName) {
        li.className = "is-self";
      }

      const nameSpan = document.createElement("span");
      nameSpan.className = "lb-name";
      const crown = idx === 0 ? "👑" : "";
      nameSpan.textContent = `${crown}${icon} ${entry.name}`;

      const valSpan = document.createElement("span");
      valSpan.className = "lb-mass";
      valSpan.textContent =
        activeLbTab === "rank" ? `${entry.rank_points} pts` : `${entry.total_length}`;

      li.append(nameSpan, valSpan);
      leaderboardList.appendChild(li);
    });
  }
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
  if (e.pointerType === "touch" && playing) return;
  if (spectating && isDragging) {
    const dx = e.clientX - dragLastX;
    const dy = e.clientY - dragLastY;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    if (Math.hypot(e.clientX - dragStartX, e.clientY - dragStartY) > 6) {
      dragMoved = true;
    }
    if (dragMoved && (Math.abs(dx) > 0 || Math.abs(dy) > 0)) {
      enterFreeRoam();
      const cam = renderer.getCamera();
      const radius = currSnapshot?.arenaRadius ?? 2000;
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
  if (e.pointerType === "touch") {
    isTouchDevice = true;
    syncTouchUi();
    if (playing) return;
  }
  if (spectating) {
    isDragging = true;
    dragMoved = false;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    arenaCanvas.setPointerCapture(e.pointerId);
    syncSpectateUi();
    return;
  }
  if (!playing) return;
  sound.unlock();
  const cx = window.innerWidth / 2;
  const cy = window.innerHeight / 2;
  targetAngle = Math.atan2(e.clientY - cy, e.clientX - cx);
  isBoosting = true;
  sendCurrentInput(true);
});

window.addEventListener("pointerup", (e) => {
  if (isDragging) {
    const wasClick = !dragMoved;
    isDragging = false;
    syncSpectateUi();
    if (wasClick && spectating && currSnapshot) {
      // Click-to-follow: hit-test snakes in the arena under the clicked world point
      const pt = renderer.screenToWorld(e.clientX, e.clientY);
      let hitId = 0;
      let bestDistSq = Infinity;
      for (const [sid, s] of currSnapshot.snakes) {
        const hitR = s.radius + 16;
        const hitR2 = hitR * hitR;
        const segCount = s.segments.length / 2;
        for (let i = 0; i < segCount; i++) {
          const dx = s.segments[i * 2] - pt.x;
          const dy = s.segments[i * 2 + 1] - pt.y;
          const d2 = dx * dx + dy * dy;
          if (d2 <= hitR2 && d2 < bestDistSq) {
            bestDistSq = d2;
            hitId = sid;
          }
        }
      }
      if (hitId !== 0) {
        connectAndSpectate(hitId);
      }
    } else {
      syncFreeRoamCamera(true);
    }
  }
  if (isBoosting && !touchBoostBtn.classList.contains("is-pressed")) {
    isBoosting = false;
    sendCurrentInput(true);
  }
});

// Mobile / Tablet virtual joystick & boost button
let joyPointerId: number | null = null;
function updateJoystick(clientX: number, clientY: number): void {
  const rect = touchJoy.getBoundingClientRect();
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  const dx = clientX - cx;
  const dy = clientY - cy;
  const maxR = rect.width * 0.36;
  const dist = Math.hypot(dx, dy);
  const clamped = Math.min(dist, maxR);
  const ang = Math.atan2(dy, dx);
  const kx = Math.cos(ang) * clamped;
  const ky = Math.sin(ang) * clamped;
  touchKnob.style.transform = `translate(${kx.toFixed(1)}px, ${ky.toFixed(1)}px)`;
  if (dist > 6) {
    targetAngle = ang;
    sendCurrentInput();
  }
}

touchJoy.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  sound.unlock();
  joyPointerId = e.pointerId;
  touchJoy.setPointerCapture(e.pointerId);
  updateJoystick(e.clientX, e.clientY);
});

touchJoy.addEventListener("pointermove", (e) => {
  if (e.pointerId !== joyPointerId) return;
  e.preventDefault();
  updateJoystick(e.clientX, e.clientY);
});

const resetJoystick = (e: PointerEvent) => {
  if (e.pointerId !== joyPointerId) return;
  joyPointerId = null;
  touchKnob.style.transform = "translate(0px, 0px)";
};
touchJoy.addEventListener("pointerup", resetJoystick);
touchJoy.addEventListener("pointercancel", resetJoystick);

touchBoostBtn.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  sound.unlock();
  touchBoostBtn.classList.add("is-pressed");
  touchBoostBtn.setPointerCapture(e.pointerId);
  isBoosting = true;
  sendCurrentInput(true);
});

const releaseTouchBoost = () => {
  touchBoostBtn.classList.remove("is-pressed");
  if (isBoosting) {
    isBoosting = false;
    sendCurrentInput(true);
  }
};
touchBoostBtn.addEventListener("pointerup", releaseTouchBoost);
touchBoostBtn.addEventListener("pointercancel", releaseTouchBoost);

arenaCanvas.addEventListener(
  "wheel",
  (e) => {
    if (!spectating && !playing) return;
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
  if (joinDialog.open) return;
  if (e.code === "Space" && playing && !isBoosting) {
    e.preventDefault();
    isBoosting = true;
    sendCurrentInput(true);
  } else if (e.key === "-" || e.key === "_") {
    renderer.adjustZoom(0.88);
  } else if (e.key === "=" || e.key === "+") {
    renderer.adjustZoom(1.14);
  } else if (e.key === "0") {
    renderer.resetZoom();
  } else if (spectating && PAN_KEY_CODES.has(e.code)) {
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
  void refreshHallOfFame();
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
      const radius = currSnapshot?.arenaRadius ?? 2000;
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
  void refreshHallOfFame();
  joinDialog.showModal();
}
requestAnimationFrame(frame);
