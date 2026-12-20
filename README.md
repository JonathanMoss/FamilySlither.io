# FamilySlither.io

A high-performance, self-hosted multiplayer Slither.io arena built in **Rust**, **TypeScript + HTML5 Canvas**, and **PyTorch + ONNX Runtime**, designed for smooth 60 FPS local/LAN family play alongside built-in heuristic and Reinforcement Learning (RL) bots.

## Features

- **Authoritative Rust Simulation (`slither-core`)**: Fixed-timestep 30 Hz physics, immutable head-trail arc-length segment kinematics, spatial hash grids for $O(1)$ neighborhood queries, self-collision immunity, **angle+mass head-to-head resolution** (only 1 snake dies), **magnetic pellet suction** (`~35px` smooth pull into the snake's mouth), boost trails, length-scaled death drops that gradually fade and thin, random high-value big pellet clusters, and isolated safe spawning.
- **Single-Binary Multiplayer Server (`slither-server`)**: Axum HTTP + compact little-endian binary WebSockets (`/ws`), embedded Vite frontend assets (`rust-embed`), native ONNX Runtime (`ort`) inference with live `.onnx` hot-reload, lazy debug raycast computation (zero raycast overhead when `/training` is closed), persistent **Family Hall of Fame** (`/api/highscores`), Prometheus metrics (`/metrics`), health endpoint (`/healthz`), and REST/MCP endpoints for external AI agents.
- **Clean Player & Observer UI (`/`)**:
  - Zero-clutter 60 FPS arena with smooth interpolation, dynamic zoom, minimap with **pulsing gold big-drop pings**, golden **crown on the #1 leader**, **magnetic pellet suction**, **death particle bursts**, a live **kill feed**, and **multi-tab leaderboard** (`Now`, `Rank` points over time, `Total` length over time via `/api/leaderboard/history`) with clear identity icons (`👤` Human, `🤖` Bot, `🧠` RL Bot, `⚡` MCP Agent).
  - **Zero-asset Web Audio synth** (ascending eat-combo bloops, boost hum, kill chime, death thud) with a persistent mute toggle.
  - **Mobile & tablet touch controls**: automatic virtual joystick + Boost button on touchscreens.
  - **Family Hall of Fame & Rich Death Recap**: persistent top scores right on the join modal, plus killer name, peak rank, kills, and survival time on respawn.
  - **Observe mode**: watch live matches without playing, click any snake on the leaderboard to follow it, or switch to **Free Roam** (drag, WASD/Arrow keys, scroll-wheel zoom) to explore the arena freely. Click **Play** anytime to jump in.
  - Automatic population balancing: maintains the configured arena cap (default `12` snakes: `6` heuristic bots + `6` RL bots); when a human or MCP agent joins a full arena, a bot is eliminated as though it died (bursting into pellets).
- **Training & Telemetry View (`/training`)**:
  - Dedicated observer dashboard showing 24-ray egocentric danger raycasts, target steering vectors, neural network `steer` / `boost%` readouts, `[ONNX]` / `[BOT]` badges, and a live **RL Training** progress & reward/mass sparkline panel.
- **Vectorized RL Pipeline (`slither-py` + `rl/`)**:
  - PyO3 + Rayon headless Rust environments (`100k+` steps/sec on CPU) exposed as a Gymnasium-compatible vectorized environment.
  - Behavior Cloning warm-start (`rl/pretrain_bc.py`) + Self-Play PPO (`rl/train_ppo.py`) with automatic `.onnx` checkpoint export and hot-reload into the live server.

## Quick Start (Docker)

```bash
docker compose up -d --build
```

- **Play / Observe**: http://localhost:8080/
- **Training & Debug Telemetry**: http://localhost:8080/training
- **Health Check**: http://localhost:8080/healthz
- **Prometheus Metrics**: http://localhost:8080/metrics

## Local Development

### Prerequisites
- Rust toolchain (`cargo` / `rustc`)
- Node.js 22+ (`npm`)
- Python 3.12+ (only required for RL training)

### Build & Run Server
```bash
# 1. Build frontend bundle (embedded into slither-server)
npm --prefix web ci
npm --prefix web run build

# 2. Run Rust tests
cargo test

# 3. Start the server
ONNX_MODEL_PATH=./models/slither_ppo.onnx cargo run --release --bin slither-server
```

### Train Your Own RL Bots
```bash
python3 -m venv rl/.venv
source rl/.venv/bin/activate
pip install -r rl/requirements.txt maturin

# Build the Rust-to-Python PyO3 bridge
maturin develop --release -m crates/slither-py/Cargo.toml

# Optional: Behavior Cloning warm-start from heuristic bots
python rl/pretrain_bc.py --out models/slither_ppo.pt --export-onnx models/slither_ppo.onnx

# Self-Play PPO training (hot-reloads into the running server automatically)
python rl/train_ppo.py --resume models/slither_ppo.pt --total-timesteps 10000000 --export-onnx models/slither_ppo.onnx
```

## Configuration

Environment variables supported by `slither-server` and `docker-compose.yml`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PORT` / `BIND_ADDR` | `8080` / `0.0.0.0:8080` | Server bind address |
| `ARENA_RADIUS` | `2000` | Circular arena radius in world units |
| `TARGET_AMBIENT_PELLETS` | `220` | Target ambient pellet count |
| `MAX_AMBIENT_PELLETS` | `380` | Soft cap on ambient + lingered pellets |
| `AMBIENT_PELLET_SPAWN_RATE` | `8.0` | Ambient pellets spawned per second |
| `BIG_DROP_INTERVAL_SECS` | `8.0` | Seconds between random big pellet cluster drops (`0` disables) |
| `HIGHSCORES_PATH` | `/data/highscores.json` | JSON file path for persistent Family Hall of Fame |
| `MIN_BOTS` | `6` | Target number of built-in heuristic bots |
| `ONNX_BOTS` | `6` | Target number of ONNX RL bots |
| `MAX_PLAYERS` | `12` | Total snake cap (humans + bots + MCP agents) |
| `MAX_MCP_AGENTS` | `5` | Maximum concurrent external MCP / REST agents |
| `TICK_RATE_HZ` | `30` | Authoritative simulation tick rate |
| `ONNX_MODEL_PATH` | `/models/slither_ppo.onnx` | Path to ONNX policy (watched for hot-reload) |

## External AI Agent API (REST & MCP)

- `POST /api/agent/join` — Spawn an external agent snake (`name`, `skin_id`) and receive `snake_id` + `agent_token`.
- `GET /api/agent/state/{snake_id}` — Compact JSON observation (threats, food clusters, wall distance, rank, heading).
- `POST /api/agent/action` — Submit `{ agent_token, snake_id, target_angle, boost }`.
- `POST /mcp` — JSON-RPC 2.0 Model Context Protocol endpoint (`join_game`, `observe_arena`, `steer_snake`, `leave_game`, `get_telemetry`). `observe_arena` provides full 24-ray egocentric scans + enemy head/heading/mass telemetry for 1:1 parity with ONNX bots.

## Project Layout

```text
├── crates/
│   ├── slither-core/    # Headless deterministic simulation, physics, raycasts, heuristic bots
│   ├── slither-server/  # Axum HTTP/WS server, ONNX runner, REST/MCP APIs, embedded web UI
│   └── slither-py/      # PyO3 + Rayon vectorized Gymnasium RL bridge
├── web/                 # TypeScript + HTML5 Canvas client (Vite)
├── rl/                  # PyTorch BC pretraining & Self-Play PPO training scripts
├── e2e/                 # Playwright end-to-end browser tests
├── models/              # Pretrained ONNX policy (slither_ppo.onnx)
├── Dockerfile           # Multi-stage Node + Rust -> Distroless runtime image
└── docker-compose.yml
```

## License

This project is licensed under the **GNU General Public License v3.0** — see the [LICENSE](LICENSE) file for details.
