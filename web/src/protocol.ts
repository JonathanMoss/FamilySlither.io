/**
 * Binary WebSocket protocol codec matching `crates/slither-server/src/protocol.ts` 1:1.
 */

export const C2S_JOIN = 0x01;
export const C2S_INPUT = 0x02;
export const C2S_PING = 0x03;
export const C2S_SPECTATE = 0x04;

export const S2C_WELCOME = 0x81;
export const S2C_SNAPSHOT = 0x82;
export const S2C_PONG = 0x83;
export const S2C_DEATH = 0x84;
export const S2C_KILL_FEED = 0x85;

export const NUM_RAYS = 24;

export interface LeaderboardEntry {
  id: number;
  mass: number;
  kills: number;
  name: string;
}

export interface SnakeState {
  id: number;
  control: number;
  skinId: number;
  isBoosting: boolean;
  isShielded: boolean;
  heading: number;
  targetAngle: number;
  radius: number;
  mass: number;
  name: string;
  /** Interleaved `[x0, y0, x1, y1, ...]` segment coordinates. */
  segments: Float32Array;
}

export interface PelletState {
  id: number;
  x: number;
  y: number;
  radius: number;
  colorId: number;
  kind: number;
}

export interface SnakeDebugState {
  snakeId: number;
  targetAngle: number;
  rayDangers: Uint8Array;
  nnOutputs: [number, number, number];
}

export interface BigDropPing {
  x: number;
  y: number;
  ageTicks: number;
}

export interface Snapshot {
  receivedAt: number;
  tick: number;
  viewerSnakeId: number;
  alive: boolean;
  arenaRadius: number;
  totalSnakes: number;
  leaderboard: LeaderboardEntry[];
  snakes: Map<number, SnakeState>;
  pellets: PelletState[];
  debug: Map<number, SnakeDebugState>;
  bigDrop: BigDropPing | null;
}

export type ServerMessage =
  | { type: "welcome"; snakeId: number; arenaRadius: number; tickRateHz: number }
  | { type: "snapshot"; snapshot: Snapshot }
  | { type: "pong"; clientTimeMs: number; serverTick: number }
  | {
      type: "death";
      finalMass: number;
      kills: number;
      reason: number;
      peakRank: number;
      survivedSecs: number;
      killerName: string;
    }
  | {
      type: "kill_feed";
      victimMass: number;
      x: number;
      y: number;
      killerName: string;
      victimName: string;
    };

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

export function encodeJoin(name: string, skinId: number, debug: boolean): ArrayBuffer {
  const nameBytes = textEncoder.encode(name.slice(0, 24));
  const buf = new ArrayBuffer(4 + nameBytes.length);
  const view = new Uint8Array(buf);
  view[0] = C2S_JOIN;
  view[1] = skinId & 0xff;
  view[2] = debug ? 1 : 0;
  view[3] = nameBytes.length;
  view.set(nameBytes, 4);
  return buf;
}

export function encodeInput(targetAngle: number, boost: boolean): ArrayBuffer {
  const buf = new ArrayBuffer(6);
  const dv = new DataView(buf);
  dv.setUint8(0, C2S_INPUT);
  dv.setFloat32(1, targetAngle, true);
  dv.setUint8(5, boost ? 1 : 0);
  return buf;
}

export function encodePing(clientTimeMs: number): ArrayBuffer {
  const buf = new ArrayBuffer(9);
  const dv = new DataView(buf);
  dv.setUint8(0, C2S_PING);
  dv.setBigUint64(1, BigInt(Math.max(0, Math.floor(clientTimeMs))), true);
  return buf;
}

export const SPECTATE_AUTO_FOLLOW = 0xffffffff;

export function encodeSpectate(
  debug: boolean,
  followSnakeId = 0,
  camX = 0,
  camY = 0
): ArrayBuffer {
  const buf = new ArrayBuffer(14);
  const dv = new DataView(buf);
  dv.setUint8(0, C2S_SPECTATE);
  dv.setUint8(1, debug ? 1 : 0);
  dv.setUint32(2, followSnakeId >>> 0, true);
  dv.setFloat32(6, camX, true);
  dv.setFloat32(10, camY, true);
  return buf;
}

export function decodeServerMessage(buffer: ArrayBuffer, now: number): ServerMessage | null {
  if (buffer.byteLength < 1) return null;
  const dv = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const opcode = dv.getUint8(0);

  if (opcode === S2C_WELCOME && buffer.byteLength >= 11) {
    return {
      type: "welcome",
      snakeId: dv.getUint32(1, true),
      arenaRadius: dv.getFloat32(5, true),
      tickRateHz: dv.getUint16(9, true),
    };
  }

  if (opcode === S2C_PONG && buffer.byteLength >= 17) {
    return {
      type: "pong",
      clientTimeMs: Number(dv.getBigUint64(1, true)),
      serverTick: Number(dv.getBigUint64(9, true)),
    };
  }

  if (opcode === S2C_DEATH && buffer.byteLength >= 10) {
    const finalMass = dv.getFloat32(1, true);
    const kills = dv.getUint32(5, true);
    const reason = dv.getUint8(9);
    let peakRank = 0;
    let survivedSecs = 0;
    let killerName = "";
    if (buffer.byteLength >= 17) {
      peakRank = dv.getUint16(10, true);
      survivedSecs = dv.getUint32(12, true);
      const nameLen = dv.getUint8(16);
      if (17 + nameLen <= buffer.byteLength) {
        killerName = textDecoder.decode(bytes.subarray(17, 17 + nameLen));
      }
    }
    return {
      type: "death",
      finalMass,
      kills,
      reason,
      peakRank,
      survivedSecs,
      killerName,
    };
  }

  if (opcode === S2C_KILL_FEED && buffer.byteLength >= 15) {
    let off = 1;
    const victimMass = dv.getFloat32(off, true);
    off += 4;
    const x = dv.getFloat32(off, true);
    off += 4;
    const y = dv.getFloat32(off, true);
    off += 4;
    const killerLen = dv.getUint8(off++);
    const killerName = textDecoder.decode(bytes.subarray(off, off + killerLen));
    off += killerLen;
    const victimLen = dv.getUint8(off++);
    const victimName = textDecoder.decode(bytes.subarray(off, off + victimLen));
    return {
      type: "kill_feed",
      victimMass,
      x,
      y,
      killerName,
      victimName,
    };
  }

  if (opcode === S2C_SNAPSHOT) {
    let off = 1;
    const tick = Number(dv.getBigUint64(off, true));
    off += 8;
    const viewerSnakeId = dv.getUint32(off, true);
    off += 4;
    const alive = dv.getUint8(off++) !== 0;
    const arenaRadius = dv.getFloat32(off, true);
    off += 4;
    const totalSnakes = dv.getUint16(off, true);
    off += 2;

    const lbCount = dv.getUint8(off++);
    const leaderboard: LeaderboardEntry[] = [];
    for (let i = 0; i < lbCount; i++) {
      const id = dv.getUint32(off, true);
      off += 4;
      const mass = dv.getFloat32(off, true);
      off += 4;
      const kills = dv.getUint32(off, true);
      off += 4;
      const nameLen = dv.getUint8(off++);
      const name = textDecoder.decode(bytes.subarray(off, off + nameLen));
      off += nameLen;
      leaderboard.push({ id, mass, kills, name });
    }

    const snakeCount = dv.getUint16(off, true);
    off += 2;
    const snakes = new Map<number, SnakeState>();
    for (let i = 0; i < snakeCount; i++) {
      const id = dv.getUint32(off, true);
      off += 4;
      const control = dv.getUint8(off++);
      const skinId = dv.getUint8(off++);
      const flags = dv.getUint8(off++);
      const isBoosting = (flags & 0x01) !== 0;
      const isShielded = (flags & 0x02) !== 0;
      const heading = dv.getFloat32(off, true);
      off += 4;
      const targetAngle = dv.getFloat32(off, true);
      off += 4;
      const radius = dv.getFloat32(off, true);
      off += 4;
      const mass = dv.getFloat32(off, true);
      off += 4;
      const nameLen = dv.getUint8(off++);
      const name = textDecoder.decode(bytes.subarray(off, off + nameLen));
      off += nameLen;

      const segCount = dv.getUint16(off, true);
      off += 2;
      const segments = new Float32Array(segCount * 2);
      for (let j = 0; j < segCount * 2; j++) {
        segments[j] = dv.getFloat32(off, true);
        off += 4;
      }

      snakes.set(id, {
        id,
        control,
        skinId,
        isBoosting,
        isShielded,
        heading,
        targetAngle,
        radius,
        mass,
        name,
        segments,
      });
    }

    const pelletCount = dv.getUint16(off, true);
    off += 2;
    const pellets: PelletState[] = new Array(pelletCount);
    for (let i = 0; i < pelletCount; i++) {
      const id = dv.getUint32(off, true);
      off += 4;
      const x = dv.getFloat32(off, true);
      off += 4;
      const y = dv.getFloat32(off, true);
      off += 4;
      const radius = dv.getFloat32(off, true);
      off += 4;
      const colorId = dv.getUint8(off++);
      const kind = dv.getUint8(off++);
      pellets[i] = { id, x, y, radius, colorId, kind };
    }

    const debug = new Map<number, SnakeDebugState>();
    if (off + 2 <= buffer.byteLength) {
      const debugCount = dv.getUint16(off, true);
      off += 2;
      for (let i = 0; i < debugCount; i++) {
        const snakeId = dv.getUint32(off, true);
        off += 4;
        const targetAngle = dv.getFloat32(off, true);
        off += 4;
        const rayDangers = bytes.slice(off, off + NUM_RAYS);
        off += NUM_RAYS;
        const nn0 = dv.getFloat32(off, true);
        off += 4;
        const nn1 = dv.getFloat32(off, true);
        off += 4;
        const nn2 = dv.getFloat32(off, true);
        off += 4;
        debug.set(snakeId, {
          snakeId,
          targetAngle,
          rayDangers,
          nnOutputs: [nn0, nn1, nn2],
        });
      }
    }

    let bigDrop: BigDropPing | null = null;
    if (off < buffer.byteLength) {
      const hasDrop = dv.getUint8(off++);
      if (hasDrop === 1 && off + 10 <= buffer.byteLength) {
        const bx = dv.getFloat32(off, true);
        off += 4;
        const by = dv.getFloat32(off, true);
        off += 4;
        const ageTicks = dv.getUint16(off, true);
        bigDrop = { x: bx, y: by, ageTicks };
      }
    }

    return {
      type: "snapshot",
      snapshot: {
        receivedAt: now,
        tick,
        viewerSnakeId,
        alive,
        arenaRadius,
        totalSnakes,
        leaderboard,
        snakes,
        pellets,
        debug,
        bigDrop,
      },
    };
  }

  return null;
}
