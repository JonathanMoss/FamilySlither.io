# Project Specification: High-Performance, Agent-Native Slither.io Clone (Rust + Python RL)

## Role & Execution Protocol
You are an expert systems and game-engine engineer. We will build this project **strictly milestone-by-milestone**. 
- **Do NOT attempt to write the entire codebase in a single response.**
- Complete **one milestone at a time**, verify all code compiles and passes tests for that milestone, and **stop and ask for confirmation** before moving to the next milestone.

---

## 1. Objective & High-Performance Architecture
Build a lightweight, self-hosted, real-time multiplayer *Slither.io* clone for a homelab server. The system must support heuristic bots, ultra-fast Reinforcement Learning (RL) neural network training, and an external AI agent interface (MCP/REST/WS).

### Optimal Lightweight Tech Stack
1. **Core Game Engine & Authoritative Server (Rust):**
   - Use **Rust** (`tokio`, `axum`, `tokio-tungstenite`) for minimal memory footprint (<30MB RAM idle), predictable sub-millisecond tick times, and zero garbage-collection pauses.
   - Separate the **pure deterministic simulation crate (`slither-core`)** from the **network/server crate (`slither-server`)** so the simulation can run headless at thousands of ticks per second.
   - Use flat contiguous vectors (`Vec<f32>`), a fixed-grid spatial hash for $O(1)$ broad-phase collision detection, and binary serialization (`bincode` or `flatbuffers` / raw byte frames) over WebSockets.
2. **RL / Neural Network Bridge (Rust -> Python via Shared Memory / Unix Domain Sockets):**
   - Do **not** use JSON for RL training loops.
   - Expose a high-throughput **Gymnasium-compatible Python environment** (`slither_env`) backed by either **PyO3 native Rust bindings** (ideal for zero-copy `numpy` array passing in-process) or raw binary buffers (`Float32` tensors) over a **Unix Domain Socket (UDS)**.
   - Support **vectorized parallel environments** (running $N$ headless arenas simultaneously across CPU cores via `rayon`) for maximum steps-per-second (SPS) during training.
   - Support **ONNX Runtime (`ort` crate in Rust)** so trained neural network weights (`.onnx`) can run natively inside the Rust game server at inference time without needing Python running in production.
3. **Agent-Native Interface (MCP + HTTP/WS):**
   - Built into `slither-server` via `axum` routes and a **Model Context Protocol (MCP)** JSON-RPC endpoint so external LLM agents can inspect semantic game state and control snakes.
4. **Frontend Client:**
   - Zero-framework, lightweight **TypeScript + HTML5 Canvas 2D** bundled with Vite into static assets embedded directly into the Rust binary (via `rust-embed`) for a single-binary deployment.
5. **Containerization & E2E Testing:**
   - Multi-stage `Dockerfile` producing a minimal distroless/alpine runtime image (~20–30MB) + `docker-compose.yml`.
   - Full unit tests (`cargo test`), Python RL bridge tests (`pytest`), and browser E2E tests (`Playwright`).

---

## 2. Game Mechanics & Features
- **Arena & Physics:** Circular arena with lethal boundary; continuous forward movement with turn-rate limiting; smooth segment-following kinematics; boost mechanic (speed increase, length drain, dropping trailing pellets); self-collision disabled; head-to-body collision converts dead snake into high-value pellets.
- **Built-in Heuristic Bots:** Configurable `MIN_BOTS` / `MAX_PLAYERS` via env vars. Bots forage, avoid walls/snakes using raycasts, and opportunistically boost to cut off opponents.
- **Agent-Native Endpoints:**
  - `POST /api/agent/join` -> spawns snake, returns `agent_token` and `snake_id`.
  - `GET /api/agent/state/{snake_id}` -> token-efficient JSON summary (nearby threats, food clusters, wall distance, rank, heading).
  - `POST /api/agent/action` -> sets target steering angle and boost state.
  - `POST /mcp` -> MCP-compliant tool definitions (`join_game`, `observe_arena`, `steer_snake`, `get_telemetry`).
- **Frontend & Debug Mode (`?debug=1`):**
  - Nickname/skin selector, minimap, top-10 leaderboard, FPS/ping HUD, client-side entity interpolation.
  - `?debug=1` toggles live rendering of bot raycasts, target steering vectors, ONNX neural network action probabilities, and agent status labels.

---

## 3. Milestone Roadmap

### Milestone 1: Workspace Setup & `slither-core` Headless Engine
- Initialize Cargo workspace (`crates/slither-core`, `crates/slither-server`, `crates/slither-py`).
- Implement deterministic arena physics, snake movement, boost mechanics, spatial-hash collision detection, pellet spawning, and egocentric raycast observation extraction (`[f32; OBS_DIM]`).
- Implement built-in heuristic bots inside `slither-core`.
- Write comprehensive `cargo test` unit tests covering physics, collisions, boost drain, and headless multi-tick determinism.
- **Deliverable:** Working Rust core crate with passing `cargo test`.

### Milestone 2: `slither-server`, Binary WebSocket Protocol & ONNX Bot Inference
- Implement `axum` server with binary WebSocket protocol for real-time state sync.
- Integrate `ort` (ONNX Runtime) so `.onnx` neural network models can be loaded from disk and run natively as server bots alongside heuristic bots.
- Implement `/healthz`, `/metrics` (Prometheus), and the Agent-Native REST + MCP endpoints.
- Write integration tests for WebSocket multiplayer sync and Agent API / MCP tool calls.
- **Deliverable:** Runnable Rust server with passing server & agent API integration tests.

### Milestone 3: High-Speed Python RL Bridge (`slither-py` + Gymnasium)
- Build `slither-py` using **PyO3 + `numpy`** (or zero-copy UDS binary protocol) exposing a vectorized `SlitherVecEnv` compatible with Gymnasium and `stable-baselines3` / CleanRL.
- Benchmark steps-per-second (SPS) across parallel headless instances.
- Provide a clean sample PPO training script and an export script to `.onnx` so trained models drop straight into Milestone 2's server.
- Write `pytest` tests verifying observation shapes, reward signals, episode resets, and ONNX export compatibility.
- **Deliverable:** Verified high-speed RL training pipeline with passing `pytest` suite.

### Milestone 4: Lightweight Web Frontend & `?debug=1` Visualizer
- Build TypeScript + HTML5 Canvas client with smooth snapshot interpolation, minimap, leaderboard, and `?debug=1` raycast/NN visualization overlay.
- Embed built static frontend into `slither-server` via `rust-embed`.
- **Deliverable:** Complete playable browser client served directly from the Rust binary.

### Milestone 5: Homelab Containerization & Playwright E2E Test Suite
- Create multi-stage `Dockerfile` (minimal runtime image) and `docker-compose.yml` (with an optional `rl-train` profile).
- Write Playwright E2E tests verifying two browser clients connecting, moving, boosting, colliding/eliminating, updating the leaderboard, and rendering `?debug=1` without console errors.
- **Deliverable:** Full containerized stack with all unit, integration, and E2E tests passing.

---

## 4. Immediate Next Step
Start with **Milestone 1 ONLY**:
1. Propose the exact repository directory layout and core data structures (`Snake`, `Pellet`, `SpatialGrid`, `ObservationTensor`).
2. Implement `crates/slither-core` and its unit tests.
3. Show the `cargo test` results and wait for my approval before proceeding to Milestone 2.

