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

export class ArenaRenderer {
  private ctx: CanvasRenderingContext2D;
  private minimapCtx: CanvasRenderingContext2D;
  private camX = 0;
  private camY = 0;
  private camZoom = 1.0;

  getCamera(): { x: number; y: number; zoom: number } {
    return { x: this.camX, y: this.camY, zoom: this.camZoom };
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
    this.camZoom = Math.max(0.35, Math.min(1.25, this.camZoom * factor));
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

      // Gentle dynamic zoom-out as the snake grows thicker.
      const desiredZoom = Math.max(0.58, Math.min(1.05, 1.12 - (selfCurr.radius - 10) * 0.018));
      this.camZoom = lerp(this.camZoom, desiredZoom, 0.06);
    }

    this.drawBackgroundGrid(ctx, w, h, this.camX, this.camY, this.camZoom);

    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.scale(this.camZoom, this.camZoom);
    ctx.translate(-this.camX, -this.camY);

    this.drawArenaBoundary(ctx, curr.arenaRadius);
    this.drawPellets(ctx, curr, now);

    for (const [id, snake] of curr.snakes) {
      const prevSnake = prev?.snakes.get(id) ?? null;
      this.drawSnake(ctx, prevSnake, snake, alpha, !freeRoam && id === curr.viewerSnakeId, debugEnabled);
      if (debugEnabled) {
        const dbg = curr.debug.get(id);
        if (dbg) {
          this.drawDebugOverlay(ctx, prevSnake, snake, alpha, dbg);
        }
      }
    }

    ctx.restore();

    this.drawMinimap(curr, debugEnabled, freeRoam);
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

  private drawSnake(
    ctx: CanvasRenderingContext2D,
    prev: SnakeState | null,
    curr: SnakeState,
    alpha: number,
    isSelf: boolean,
    debugEnabled: boolean
  ): void {
    const segCount = curr.segments.length / 2;
    if (segCount === 0) return;

    const skin = SNAKE_SKINS[curr.skinId % SNAKE_SKINS.length];
    const prevCount = prev ? prev.segments.length / 2 : 0;

    // Draw body from tail to head so the head overlaps cleanly.
    ctx.save();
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

    // Draw eyes on head.
    const hx =
      prev && prevCount > 0 ? lerp(prev.segments[0], curr.segments[0], alpha) : curr.segments[0];
    const hy =
      prev && prevCount > 0 ? lerp(prev.segments[1], curr.segments[1], alpha) : curr.segments[1];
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

    // Nameplate & optional debug control badge.
    ctx.font = isSelf ? "700 13px system-ui, sans-serif" : "600 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = isSelf ? "#fde047" : "rgba(241, 245, 249, 0.88)";
    const badge = debugEnabled ? ` [${CONTROL_LABELS[curr.control]?.tag ?? "?"}]` : "";
    ctx.fillText(`${curr.name}${badge}`, hx, hy - curr.radius - 10);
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

  private drawMinimap(snapshot: Snapshot, debugEnabled: boolean, freeRoam: boolean): void {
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

    for (const [id, snake] of snapshot.snakes) {
      if (snake.segments.length < 2) continue;
      const mx = half + snake.segments[0] * scale;
      const my = half + snake.segments[1] * scale;
      const isSelf = !freeRoam && id === snapshot.viewerSnakeId;

      ctx.beginPath();
      ctx.arc(mx, my, isSelf ? 3.8 : 2.1, 0, TAU);
      ctx.fillStyle = isSelf
        ? "#fde047"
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
