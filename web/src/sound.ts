/**
 * Zero-asset Web Audio API synthesizer for FamilySlither.io sound effects.
 * Plays soft ascending combo pops on eating, triumphant kill chimes,
 * death thuds, and a subtle filtered boost hum. Persists mute preference.
 */

const STORAGE_KEY = "family-slither-muted";

export class SoundEngine {
  private ctx: AudioContext | null = null;
  private muted: boolean;
  private combo = 0;
  private lastEatAt = 0;

  private boostOsc: OscillatorNode | null = null;
  private boostGain: GainNode | null = null;
  private boostActive = false;

  constructor() {
    try {
      this.muted = window.localStorage.getItem(STORAGE_KEY) === "1";
    } catch {
      this.muted = false;
    }
  }

  isMuted(): boolean {
    return this.muted;
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    try {
      window.localStorage.setItem(STORAGE_KEY, muted ? "1" : "0");
    } catch {
      // Ignore storage failures
    }
    if (muted) {
      this.setBoostHum(false);
    }
  }

  toggleMute(): boolean {
    this.setMuted(!this.muted);
    return this.muted;
  }

  unlock(): void {
    if (this.muted) return;
    const ctx = this.ensureContext();
    if (ctx && ctx.state === "suspended") {
      void ctx.resume();
    }
  }

  private ensureContext(): AudioContext | null {
    if (this.muted) return null;
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  playEat(big = false): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = performance.now();
    // Rate-limit to ~12 pops/sec so eating dense trails sounds crisp & musical
    if (now - this.lastEatAt < 80) {
      return;
    }
    if (now - this.lastEatAt < 480) {
      this.combo = Math.min(12, this.combo + 1);
    } else {
      this.combo = 0;
    }
    this.lastEatAt = now;

    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    // Gentle pentatonic-ish ascending pitch on eating combos
    const baseFreq = (big ? 440 : 340) * Math.pow(1.06, this.combo);
    osc.type = big ? "triangle" : "sine";
    osc.frequency.setValueAtTime(baseFreq, t);
    osc.frequency.exponentialRampToValueAtTime(baseFreq * 1.38, t + 0.085);

    gain.gain.setValueAtTime(0.001, t);
    gain.gain.linearRampToValueAtTime(big ? 0.11 : 0.065, t + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.11);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t);
    osc.stop(t + 0.12);
  }

  playKill(): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const t = ctx.currentTime;
    const notes = [523.25, 659.25, 783.99]; // C5 - E5 - G5 chime
    notes.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const start = t + idx * 0.065;
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, start);

      gain.gain.setValueAtTime(0.001, start);
      gain.gain.linearRampToValueAtTime(0.12, start + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, start + 0.24);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start);
      osc.stop(start + 0.26);
    });
  }

  playDeath(): void {
    this.setBoostHum(false);
    const ctx = this.ensureContext();
    if (!ctx) return;

    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sawtooth";
    osc.frequency.setValueAtTime(220, t);
    osc.frequency.exponentialRampToValueAtTime(52, t + 0.35);

    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(620, t);

    gain.gain.setValueAtTime(0.001, t);
    gain.gain.linearRampToValueAtTime(0.14, t + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.38);

    osc.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t);
    osc.stop(t + 0.4);
  }

  setBoostHum(active: boolean): void {
    if (this.muted) active = false;
    if (active === this.boostActive) return;
    this.boostActive = active;

    if (active) {
      const ctx = this.ensureContext();
      if (!ctx) {
        this.boostActive = false;
        return;
      }
      const t = ctx.currentTime;
      const osc = ctx.createOscillator();
      const filter = ctx.createBiquadFilter();
      const gain = ctx.createGain();

      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(92, t);
      filter.type = "lowpass";
      filter.frequency.setValueAtTime(210, t);

      gain.gain.setValueAtTime(0.001, t);
      gain.gain.linearRampToValueAtTime(0.04, t + 0.08);

      osc.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t);

      this.boostOsc = osc;
      this.boostGain = gain;
    } else if (this.boostOsc && this.boostGain && this.ctx) {
      const t = this.ctx.currentTime;
      const osc = this.boostOsc;
      const gain = this.boostGain;
      this.boostOsc = null;
      this.boostGain = null;
      try {
        gain.gain.cancelScheduledValues(t);
        gain.gain.setValueAtTime(Math.max(0.001, gain.gain.value), t);
        gain.gain.exponentialRampToValueAtTime(0.0005, t + 0.08);
        osc.stop(t + 0.09);
      } catch {
        // Ignore already-stopped oscillator
      }
    }
  }
}
