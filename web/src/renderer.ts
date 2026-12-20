import { NUM_RAYS, Snapshot, SnakeDebugState, SnakeState } from "./protocol";
import { CONTROL_LABELS, PELLET_COLORS, SNAKE_SKINS } from "./skins";

const RAY_MAX_DIST = 420;
const TAU = Math.PI * 2;

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpAngle(a: number, b: number, t: number): number {
  let diff = ((b - a + Math.PI) % TAU + TAU) % TAU - Math.PI;
  return a + diff * t;
}

interface DeathParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  radius: number;
  color: string;
  bornAt: number;
  lifeMs: number;
}

interface MagnetPellet {
  startX: number;
  startY: number;
  targetSnakeId: number;
  radius: number;
  color: string;
  bornAt: number;
  durationMs: number;
}

export class ArenaRenderer {
  private ctx: CanvasRenderingContext2D;
  private minimapCtx: CanvasRenderingContext2D;
  private camX = 0;
  private camY = 0;
  private camZoom = 1.0;
  private userZoomScale = 1.0;
  private particles: DeathParticle[] = [];
  private magnetPellets: MagnetPellet[] = [];
  private lastPelletMap = new Map<number, { x: number; y: number; radius: number; colorId: number }>();

  spawnDeathBurst(x: number, y: number, mass: number): void {
    const now = performance.now();
    const count = Math.min(36, Math.max(14, Math.round(mass * 0.14)));
    for (let i = 0; i < count; i++) {
      const ang = (i / count) * TAU + (Math.random() - 0.5) * 0.35;
      const spd = 70 + Math.random() * 210;
      const color = PELLET_COLORS[Math.floor(Math.random() * PELLET_COLORS.length)];
      this.particles.push({
        x,
        y,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        radius: 3 + Math.random() * 4.5,
        color,
        bornAt: now,
        lifeMs: 420 + Math.random() * 260,
      });
    }
    if (this.particles.length > 200) {
      this.particles.splice(0, this.particles.length - 200);
    }
  }

  onSnapshotReceived(
    snap: Snapshot,
    now: number,
    selfSnakeId = 0
  ): { ateSelf: boolean; ateBig: boolean } {
    const currIds = new Set<number>();
    for (const p of snap.pellets) {
      currIds.add(p.id);
    }
    let ateSelf = false;
    let ateBig = false;
    // Detect pellets that vanished right next to a snake head -> magnet pull animation!
    for (const [pid, old] of this.lastPelletMap) {
      if (currIds.has(pid)) continue;
      let bestSnakeId = 0;
      let bestDistSq = 115 * 115;
      for (const [sid, s] of snap.snakes) {
        if (s.segments.length < 2) continue;
        const dx = old.x - s.segments[0];
        const dy = old.y - s.segments[1];
        const d2 = dx * dx + dy * dy;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          bestSnakeId = sid;
        }
      }
      if (bestSnakeId !== 0) {
        if (selfSnakeId !== 0 && bestSnakeId === selfSnakeId) {
          ateSelf = true;
          if (old.radius >= 6.0) ateBig = true;
        }
        this.magnetPellets.push({
          startX: old.x,
          startY: old.y,
          targetSnakeId: bestSnakeId,
          radius: old.radius,
          color: PELLET_COLORS[old.colorId % PELLET_COLORS.length],
          bornAt: now,
          durationMs: 115,
        });
      }
    }
    if (this.magnetPellets.length > 90) {
      this.magnetPellets.splice(0, this.magnetPellets.length - 90);
    }

    this.lastPelletMap.clear();
    for (const p of snap.pellets) {
      this.lastPelletMap.set(p.id, { x: p.x, y: p.y, radius: p.radius, colorId: p.colorId });
    }
    return { ateSelf, ateBig };
  }

  getCamera(): { x: number; y: number; zoom: number } {
    return { x: this.camX, y: this.camY, zoom: this.camZoom };
  }

  screenToWorld(clientX: number, clientY: number): { x: number; y: number } {
    const w = window.innerWidth;
    const h = window.innerHeight;
    return {
      x: this.camX + (clientX - w / 2) / this.camZoom,
      y: this.camY + (clientY - h / 2) / this.camZoom,
    };
  }

  panCamera(dxWorld: number, dyWorld: number, arenaRadius: number): void {
    this.camX += dxWorld;
    this.camY += dyWorld;
    const limit = Math.max(200, arenaRadius * 1.05);
    const dist = Math.hypot(this.camX, this.camY);
    if (dist > limit) {
      this.camX = (this.camX / dist) * limit;
      this.camY = (this.camY / dist) * limit;
    }
  }

  adjustZoom(factor: number): void {
    this.userZoomScale = Math.max(0.55, Math.min(1.45, this.userZoomScale * factor));
    this.camZoom = Math.max(0.35, Math.min(1.45, this.camZoom * factor));
  }

  resetZoom(): void {
    this.userZoomScale = 1.0;
  }

  constructor(
    private canvas: HTMLCanvasElement,
    private minimap: HTMLCanvasElement
  ) {
    const ctx = canvas.getContext("2d");
    const mctx = minimap.getContext("2d");
    if (!ctx || !mctx) {
      throw new Error("2D Canvas context unavailable");
    }
    this.ctx = ctx;
    this.minimapCtx = mctx;
    this.resize();
  }

  resize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.floor(window.innerWidth * dpr);
    this.canvas.height = Math.floor(window.innerHeight * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  render(
    prev: Snapshot | null,
    curr: Snapshot | null,
    now: number,
    tickRateHz: number,
    debugEnabled: boolean,
    freeRoam = false
  ): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const ctx = this.ctx;

    ctx.fillStyle = "#0b101b";
    ctx.fillRect(0, 0, w, h);

    if (!curr) {
      this.drawBackgroundGrid(ctx, w, h, 0, 0, 1.0);
      return;
    }

    const tickMs = 1000 / Math.max(10, tickRateHz);
    const alpha = prev
      ? Math.min(1.0, Math.max(0.0, (now - curr.receivedAt) / tickMs))
      : 1.0;

    // Smooth camera tracking on viewer's snake unless observer is in free-roam mode.
    const selfCurr = freeRoam ? undefined : curr.snakes.get(curr.viewerSnakeId);
    const selfPrev = freeRoam ? undefined : prev?.snakes.get(curr.viewerSnakeId);
    if (selfCurr && selfCurr.segments.length >= 2) {
      const targetX =
        selfPrev && selfPrev.segments.length >= 2
          ? lerp(selfPrev.segments[0], selfCurr.segments[0], alpha)
          : selfCurr.segments[0];
      const targetY =
        selfPrev && selfPrev.segments.length >= 2
          ? lerp(selfPrev.segments[1], selfCurr.segments[1], alpha)
          : selfCurr.segments[1];
      this.camX = lerp(this.camX, targetX, 0.22);
      this.camY = lerp(this.camY, targetY, 0.22);

      // Gentle dynamic zoom-out as the snake grows thicker, scaled by player's zoom preference.
      const baseZoom = Math.max(0.58, Math.min(1.05, 1.12 - (selfCurr.radius - 10) * 0.018));
      const desiredZoom = Math.max(0.35, Math.min(1.45, baseZoom * this.userZoomScale));
      this.camZoom = lerp(this.camZoom, desiredZoom, 0.08);
    }

    this.drawBackgroundGrid(ctx, w, h, this.camX, this.camY, this.camZoom);

    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.scale(this.camZoom, this.camZoom);
    ctx.translate(-this.camX, -this.camY);

    this.drawArenaBoundary(ctx, curr.arenaRadius);
    if (curr.bigDrop) {
      this.drawBigDropBeacon(ctx, curr.bigDrop.x, curr.bigDrop.y, now);
    }
    this.drawPellets(ctx, curr, now);
    this.drawMagnetPellets(ctx, curr, now);
    this.drawParticles(ctx, now);

    const leaderId = curr.leaderboard.length > 0 ? curr.leaderboard[0].id : 0;
    for (const [id, snake] of curr.snakes) {
      const prevSnake = prev?.snakes.get(id) ?? null;
      this.drawSnake(
        ctx,
        prevSnake,
        snake,
        alpha,
        !freeRoam && id === curr.viewerSnakeId,
        id === leaderId,
        debugEnabled,
        now
      );
      if (debugEnabled) {
        const dbg = curr.debug.get(id);
        if (dbg) {
          this.drawDebugOverlay(ctx, prevSnake, snake, alpha, dbg);
        }
      }
    }

    ctx.restore();

    this.drawMinimap(curr, debugEnabled, freeRoam, now);
  }

  private drawBackgroundGrid(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    camX: number,
    camY: number,
    zoom: number
  ): void {
    const spacing = 64 * zoom;
    const offsetX = (((w / 2 - camX * zoom) % spacing) + spacing) % spacing;
    const offsetY = (((h / 2 - camY * zoom) % spacing) + spacing) % spacing;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.065)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = offsetX; x < w; x += spacing) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
    }
    for (let y = offsetY; y < h; y += spacing) {
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
    }
    ctx.stroke();
  }

  private drawArenaBoundary(ctx: CanvasRenderingContext2D, radius: number): void {
    ctx.save();
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, TAU);
    ctx.lineWidth = 8;
    ctx.strokeStyle = "#f43f5e";
    ctx.shadowColor = "rgba(244, 63, 94, 0.65)";
    ctx.shadowBlur = 24;
    ctx.stroke();
    ctx.restore();
  }

  private drawPellets(ctx: CanvasRenderingContext2D, snapshot: Snapshot, now: number): void {
    const pulse = 0.9 + 0.14 * Math.sin(now * 0.006);
    for (const p of snapshot.pellets) {
      const color = PELLET_COLORS[p.colorId % PELLET_COLORS.length];
      const r = p.kind === 2 ? p.radius * pulse : p.radius;

      ctx.beginPath();
      ctx.arc(p.x, p.y, r * 1.45, 0, TAU);
      ctx.fillStyle = color;
      ctx.globalAlpha = p.kind === 2 ? 0.28 : 0.16;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, TAU);
      ctx.globalAlpha = 0.95;
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;
  }

  private drawBigDropBeacon(
    ctx: CanvasRenderingContext2D,
    bx: number,
    by: number,
    now: number
  ): void {
    const phase = (now % 1400) / 1400;
    const ringR = 28 + phase * 95;
    ctx.save();
    ctx.beginPath();
    ctx.arc(bx, by, ringR, 0, TAU);
    ctx.strokeStyle = `rgba(250, 204, 21, ${(1 - phase) * 0.65})`;
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.restore();
  }

  private drawMagnetPellets(ctx: CanvasRenderingContext2D, snap: Snapshot, now: number): void {
    for (let i = this.magnetPellets.length - 1; i >= 0; i--) {
      const m = this.magnetPellets[i];
      const t = (now - m.bornAt) / m.durationMs;
      if (t >= 1) {
        this.magnetPellets.splice(i, 1);
        continue;
      }
      const target = snap.snakes.get(m.targetSnakeId);
      if (!target || target.segments.length < 2) {
        this.magnetPellets.splice(i, 1);
        continue;
      }
      const ease = t * t;
      const px = lerp(m.startX, target.segments[0], ease);
      const py = lerp(m.startY, target.segments[1], ease);
      const r = m.radius * (1 - 0.55 * ease);
      ctx.beginPath();
      ctx.arc(px, py, Math.max(1.2, r), 0, TAU);
      ctx.fillStyle = m.color;
      ctx.globalAlpha = 1 - ease * 0.7;
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;
  }

  private drawParticles(ctx: CanvasRenderingContext2D, now: number): void {
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      const age = now - p.bornAt;
      if (age >= p.lifeMs) {
        this.particles.splice(i, 1);
        continue;
      }
      const t = age / p.lifeMs;
      const dtSec = age / 1000;
      const drag = 1 - t * 0.45;
      const px = p.x + p.vx * dtSec * drag;
      const py = p.y + p.vy * dtSec * drag;
      ctx.beginPath();
      ctx.arc(px, py, p.radius * (1 - t * 0.6), 0, TAU);
      ctx.fillStyle = p.color;
      ctx.globalAlpha = 1 - t;
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;
  }

  private drawSnake(
    ctx: CanvasRenderingContext2D,
    prev: SnakeState | null,
    curr: SnakeState,
    alpha: number,
    isSelf: boolean,
    isLeader: boolean,
    debugEnabled: boolean,
    now: number
  ): void {
    const segCount = curr.segments.length / 2;
    if (segCount === 0) return;

    const skin = SNAKE_SKINS[curr.skinId % SNAKE_SKINS.length];
    const prevCount = prev ? prev.segments.length / 2 : 0;

    // Draw body from tail to head so the head overlaps cleanly.
    ctx.save();
    if (curr.isShielded) {
      ctx.globalAlpha = 0.72 + 0.18 * Math.sin(now * 0.015);
    }
    if (curr.isBoosting) {
      ctx.shadowColor = skin.glow;
      ctx.shadowBlur = 18;
    }

    for (let i = segCount - 1; i >= 0; i--) {
      let sx = curr.segments[i * 2];
      let sy = curr.segments[i * 2 + 1];
      if (prev && i < prevCount) {
        sx = lerp(prev.segments[i * 2], sx, alpha);
        sy = lerp(prev.segments[i * 2 + 1], sy, alpha);
      }

      const color = skin.colors[Math.floor(i / 2) % skin.colors.length];
      const taper = i > segCount - 4 ? 0.8 + 0.05 * (segCount - i) : 1.0;

      ctx.beginPath();
      ctx.arc(sx, sy, curr.radius * taper, 0, TAU);
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.restore();

    // Pulsing spawn invulnerability halo around head when shielded.
    const hx =
      prev && prevCount > 0 ? lerp(prev.segments[0], curr.segments[0], alpha) : curr.segments[0];
    const hy =
      prev && prevCount > 0 ? lerp(prev.segments[1], curr.segments[1], alpha) : curr.segments[1];
    if (curr.isShielded) {
      const pulse = 0.5 + 0.5 * Math.sin(now * 0.014);
      ctx.save();
      ctx.beginPath();
      ctx.arc(hx, hy, curr.radius + 7 + pulse * 4, 0, TAU);
      ctx.strokeStyle = `rgba(125, 211, 252, ${0.55 + 0.35 * pulse})`;
      ctx.lineWidth = 2.4;
      ctx.stroke();
      ctx.restore();
    }

    // Draw eyes on head.
    const heading = prev ? lerpAngle(prev.heading, curr.heading, alpha) : curr.heading;

    const eyeFwd = curr.radius * 0.42;
    const eyeSide = curr.radius * 0.38;
    const eyeR = Math.max(2.6, curr.radius * 0.26);
    const cos = Math.cos(heading);
    const sin = Math.sin(heading);

    for (const side of [-1, 1]) {
      const ex = hx + cos * eyeFwd - sin * eyeSide * side;
      const ey = hy + sin * eyeFwd + cos * eyeSide * side;
      ctx.beginPath();
      ctx.arc(ex, ey, eyeR, 0, TAU);
      ctx.fillStyle = "#ffffff";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(ex + cos * (eyeR * 0.35), ey + sin * (eyeR * 0.35), eyeR * 0.52, 0, TAU);
      ctx.fillStyle = "#0f172a";
      ctx.fill();
    }

    // Nameplate with player/bot/RL icon & optional debug control badge.
    ctx.font = isSelf ? "700 13px system-ui, sans-serif" : "600 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = isSelf ? "#fde047" : "rgba(241, 245, 249, 0.9)";
    const meta = CONTROL_LABELS[curr.control];
    const icon = meta?.icon ?? "🤖";
    const badge = debugEnabled ? ` [${meta?.tag ?? "?"}]` : "";
    ctx.fillText(`${icon} ${curr.name}${badge}`, hx, hy - curr.radius - 10);

    // Golden crown above the #1 leaderboard leader's head.
    if (isLeader) {
      const bob = Math.sin(now * 0.006) * 2.2;
      const cy = hy - curr.radius - 26 + bob;
      ctx.save();
      ctx.translate(hx, cy);
      ctx.fillStyle = "#facc15";
      ctx.strokeStyle = "#854d0e";
      ctx.lineWidth = 1.4;
      ctx.shadowColor = "rgba(250, 204, 21, 0.7)";
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.moveTo(-9, 5);
      ctx.lineTo(-10, -5);
      ctx.lineTo(-4, 0);
      ctx.lineTo(0, -8);
      ctx.lineTo(4, 0);
      ctx.lineTo(10, -5);
      ctx.lineTo(9, 5);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }

  private drawDebugOverlay(
    ctx: CanvasRenderingContext2D,
    prev: SnakeState | null,
    curr: SnakeState,
    alpha: number,
    dbg: SnakeDebugState
  ): void {
    const prevCount = prev ? prev.segments.length / 2 : 0;
    const hx =
      prev && prevCount > 0 ? lerp(prev.segments[0], curr.segments[0], alpha) : curr.segments[0];
    const hy =
      prev && prevCount > 0 ? lerp(prev.segments[1], curr.segments[1], alpha) : curr.segments[1];
    const heading = prev ? lerpAngle(prev.heading, curr.heading, alpha) : curr.heading;

    ctx.save();
    // 1. 24 egocentric danger raycasts
    ctx.lineWidth = 1.1;
    for (let i = 0; i < NUM_RAYS; i++) {
      const norm = dbg.rayDangers[i] / 255;
      const dist = norm * RAY_MAX_DIST;
      const angle = heading + (i * TAU) / NUM_RAYS;
      const ex = hx + Math.cos(angle) * dist;
      const ey = hy + Math.sin(angle) * dist;

      if (norm < 0.25) {
        ctx.strokeStyle = "rgba(244, 63, 94, 0.75)";
      } else if (norm < 0.55) {
        ctx.strokeStyle = "rgba(250, 204, 21, 0.55)";
      } else {
        ctx.strokeStyle = "rgba(74, 222, 128, 0.22)";
      }

      ctx.beginPath();
      ctx.moveTo(hx, hy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
    }

    // 2. Target steering vector
    const vecLen = curr.radius + 54;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(hx, hy);
    ctx.lineTo(hx + Math.cos(dbg.targetAngle) * vecLen, hy + Math.sin(dbg.targetAngle) * vecLen);
    ctx.stroke();

    // 3. Neural network probabilities for ONNX bots (control == 2)
    if (curr.control === 2) {
      const [steer, boostProb] = dbg.nnOutputs;
      ctx.font = "600 11px monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = "#e879f9";
      ctx.fillText(
        `NN steer=${steer.toFixed(2)} boost=${Math.round(boostProb * 100)}%`,
        hx,
        hy + curr.radius + 16
      );
    }
    ctx.restore();
  }

  private drawMinimap(
    snapshot: Snapshot,
    debugEnabled: boolean,
    freeRoam: boolean,
    now: number
  ): void {
    const m = this.minimap;
    const ctx = this.minimapCtx;
    const size = m.width;
    const half = size / 2;
    const scale = (half - 8) / Math.max(1, snapshot.arenaRadius);

    ctx.clearRect(0, 0, size, size);

    ctx.beginPath();
    ctx.arc(half, half, half - 4, 0, TAU);
    ctx.strokeStyle = "rgba(244, 63, 94, 0.45)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Pulsing gold beacon on minimap when a big pellet cluster drops!
    if (snapshot.bigDrop) {
      const bx = half + snapshot.bigDrop.x * scale;
      const by = half + snapshot.bigDrop.y * scale;
      const pulse = (now % 900) / 900;
      ctx.beginPath();
      ctx.arc(bx, by, 3 + pulse * 10, 0, TAU);
      ctx.strokeStyle = `rgba(250, 204, 21, ${(1 - pulse) * 0.9})`;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(bx, by, 2.8, 0, TAU);
      ctx.fillStyle = "#facc15";
      ctx.fill();
    }

    const leaderId = snapshot.leaderboard.length > 0 ? snapshot.leaderboard[0].id : 0;
    for (const [id, snake] of snapshot.snakes) {
      if (snake.segments.length < 2) continue;
      const mx = half + snake.segments[0] * scale;
      const my = half + snake.segments[1] * scale;
      const isSelf = !freeRoam && id === snapshot.viewerSnakeId;
      const isLeader = id === leaderId;

      ctx.beginPath();
      ctx.arc(mx, my, isSelf ? 3.8 : isLeader ? 3.1 : 2.1, 0, TAU);
      ctx.fillStyle = isSelf
        ? "#fde047"
        : isLeader
          ? "#f59e0b"
          : debugEnabled
            ? CONTROL_LABELS[snake.control]?.color ?? "#94a3b8"
            : "#94a3b8";
      ctx.fill();
    }

    if (freeRoam) {
      const cx = half + this.camX * scale;
      const cy = half + this.camY * scale;
      ctx.beginPath();
      ctx.arc(cx, cy, 4.2, 0, TAU);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  }
}
