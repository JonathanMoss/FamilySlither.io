import { defineConfig } from "@playwright/test";
import path from "path";

const PORT = 18080;
const serverBin = path.resolve(__dirname, "../target/debug/slither-server");

export default defineConfig({
  testDir: "./tests",
  timeout: 30_000,
  retries: 0,
  workers: 1,
  reporter: "list",
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    headless: true,
    viewport: { width: 1280, height: 720 },
  },
  webServer: {
    command: `${serverBin}`,
    url: `http://127.0.0.1:${PORT}/healthz`,
    reuseExistingServer: false,
    timeout: 15_000,
    env: {
      BIND_ADDR: `127.0.0.1:${PORT}`,
      ARENA_RADIUS: "600",
      MIN_BOTS: "2",
      MAX_PLAYERS: "20",
      TICK_RATE_HZ: "30",
      WORLD_SEED: "424242",
    },
  },
});
