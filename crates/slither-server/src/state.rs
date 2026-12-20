//! Shared server state, Prometheus metrics, agent token registry, and fixed-timestep game loop.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use serde::Serialize;
use slither_core::{
    pick_unique_bot_name, ControlKind, DeathEvent, DeathReason, SnakeId, World, NEURAL_BOT_NAMES,
    NUM_RAYS,
};
use tokio::sync::{broadcast, RwLock};
use tracing::{info, warn};

use crate::config::ServerConfig;
use crate::highscores::HighScores;
use crate::onnx_bot::OnnxBotRunner;
use crate::protocol::SnakeDebugInfo;

/// Human-readable elimination event for the live kill feed & death particle bursts.
#[derive(Debug, Clone)]
pub struct KillFeedEvent {
    pub victim_id: SnakeId,
    pub victim_name: String,
    pub killer_name: Option<String>,
    pub final_mass: f32,
    pub x: f32,
    pub y: f32,
}

/// Tick notification broadcast to connected WebSocket tasks after every simulation tick.
#[derive(Debug, Clone)]
pub struct TickBroadcast {
    pub tick: u64,
    pub deaths: Vec<DeathEvent>,
    pub kill_feed: Vec<KillFeedEvent>,
}

/// Lock-free runtime telemetry exposed via `/metrics` and MCP `get_telemetry`.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    pub ticks_total: AtomicU64,
    pub last_tick_us: AtomicU64,
    pub ws_clients: AtomicUsize,
    pub debug_clients: AtomicUsize,
    pub agent_sessions: AtomicUsize,
    pub onnx_bots_active: AtomicUsize,
    pub onnx_model_version: AtomicU64,
}

/// Per-session cumulative leaderboard stats for a player or bot.
#[derive(Debug, Clone, Serialize)]
pub struct SessionPlayerEntry {
    pub name: String,
    pub control: u8,
    pub rank_points: u64,
    pub total_length: u64,
}

#[derive(Debug, Default, Clone)]
pub struct SessionPlayerAccum {
    pub name: String,
    pub control: u8,
    pub rank_points: f64,
    pub total_length: f64,
}

/// Shared application state passed into all Axum handlers and the game loop.
pub struct AppState {
    pub config: ServerConfig,
    pub world: RwLock<World>,
    pub tick_tx: broadcast::Sender<TickBroadcast>,
    pub metrics: ServerMetrics,
    /// Maps `agent_token -> SnakeId` for authenticated REST/MCP steering.
    pub agent_tokens: Mutex<HashMap<String, SnakeId>>,
    /// Latest per-snake debug overlay info (raycasts + NN outputs) for `/training`.
    pub debug_overlay: RwLock<Vec<SnakeDebugInfo>>,
    /// Persistent Family Hall of Fame records.
    pub highscores: Mutex<HighScores>,
    /// Per-session cumulative ranking points & total length eaten (humans + bots).
    pub session_stats: Mutex<HashMap<(String, u8), SessionPlayerAccum>>,
    /// Optional ONNX Runtime policy runner for `ControlKind::NeuralBot` snakes.
    pub onnx_runner: Mutex<Option<OnnxBotRunner>>,
    /// Last loaded modification timestamp of `config.onnx_model_path` for hot-reload.
    onnx_last_mtime: Mutex<Option<SystemTime>>,
    token_counter: AtomicU64,
}

impl AppState {
    /// Initializes `AppState`, creating the deterministic `World` and optionally loading an ONNX model.
    pub fn new(config: ServerConfig) -> Arc<Self> {
        let mut world = World::new(config.arena.clone(), config.world_seed);

        let mut initial_mtime: Option<SystemTime> = None;
        let onnx_runner = if let Some(ref path) = config.onnx_model_path {
            if path.exists() {
                match OnnxBotRunner::load(path) {
                    Ok(runner) => {
                        initial_mtime = std::fs::metadata(path).ok().and_then(|m| m.modified().ok());
                        info!("Loaded ONNX bot policy from {}", path.display());
                        Some(runner)
                    }
                    Err(err) => {
                        warn!("Could not load ONNX policy ({err}); falling back to heuristic bots only");
                        None
                    }
                }
            } else {
                info!(
                    "Watching {} for ONNX bot policy (hot-reload enabled)",
                    path.display()
                );
                None
            }
        } else {
            None
        };

        let mut active_onnx = 0usize;
        if onnx_runner.is_some() {
            for i in 0..config.onnx_bots {
                let name = pick_unique_bot_name(NEURAL_BOT_NAMES, &world.snakes, &mut world.rng);
                if world
                    .spawn_snake(name, ((i + 5) % 12) as u8, ControlKind::NeuralBot)
                    .is_some()
                {
                    active_onnx += 1;
                }
            }
            world.rebuild_spatial_grids();
        }

        let (tick_tx, _) = broadcast::channel(64);
        let metrics = ServerMetrics::default();
        metrics.onnx_bots_active.store(active_onnx, Ordering::Relaxed);
        if onnx_runner.is_some() {
            metrics.onnx_model_version.store(1, Ordering::Relaxed);
        }

        let highscores = HighScores::load(config.highscores_path.clone());

        Arc::new(Self {
            config,
            world: RwLock::new(world),
            tick_tx,
            metrics,
            agent_tokens: Mutex::new(HashMap::new()),
            debug_overlay: RwLock::new(Vec::new()),
            highscores: Mutex::new(highscores),
            session_stats: Mutex::new(HashMap::new()),
            onnx_runner: Mutex::new(onnx_runner),
            onnx_last_mtime: Mutex::new(initial_mtime),
            token_counter: AtomicU64::new(1),
        })
    }

    /// Generates a unique opaque token for an external agent session and binds it to `snake_id`.
    pub fn register_agent_token(&self, snake_id: SnakeId) -> String {
        let seq = self.token_counter.fetch_add(1, Ordering::Relaxed);
        let token = format!("agt_{snake_id}_{seq:08x}");
        let mut map = self.agent_tokens.lock().unwrap();
        map.insert(token.clone(), snake_id);
        self.metrics.agent_sessions.store(map.len(), Ordering::Relaxed);
        token
    }

    /// Validates that `token` owns `snake_id`.
    pub fn validate_agent_token(&self, token: &str, snake_id: SnakeId) -> bool {
        let map = self.agent_tokens.lock().unwrap();
        map.get(token).copied() == Some(snake_id)
    }

    /// Removes `token` from the active agent session registry.
    pub fn revoke_agent_token(&self, token: &str) {
        let mut map = self.agent_tokens.lock().unwrap();
        if map.remove(token).is_some() {
            self.metrics.agent_sessions.store(map.len(), Ordering::Relaxed);
        }
    }

    /// Resets the arena (world, bots, pellets, and session leaderboard stats) to a fresh
    /// match when the first human player joins an empty-of-humans arena.
    /// Leaves the persistent Family Hall of Fame (`highscores`) untouched.
    pub fn reset_arena_for_first_human(&self, world: &mut World) {
        let next_seed = world
            .rng
            .next_u64()
            .wrapping_add(world.tick)
            .wrapping_add(1);
        let has_onnx = self.onnx_runner.lock().unwrap().is_some();
        let bot_slots = self.config.arena.max_players.saturating_sub(1);
        let target_onnx = if has_onnx {
            self.config.onnx_bots.min((bot_slots + 1) / 2)
        } else {
            0
        };
        let target_heur = self
            .config
            .arena
            .min_bots
            .min(bot_slots.saturating_sub(target_onnx));

        let prev_next_id = world.next_snake_id();
        let mut fresh_cfg = self.config.arena.clone();
        fresh_cfg.min_bots = target_heur;
        *world = World::new_with_starting_id(fresh_cfg, next_seed, prev_next_id);

        let mut active_onnx = 0usize;
        if has_onnx {
            for i in 0..target_onnx {
                let name = pick_unique_bot_name(NEURAL_BOT_NAMES, &world.snakes, &mut world.rng);
                if world
                    .spawn_snake(name, ((i + 5) % 12) as u8, ControlKind::NeuralBot)
                    .is_some()
                {
                    active_onnx += 1;
                }
            }
            world.rebuild_spatial_grids();
        }
        self.metrics
            .onnx_bots_active
            .store(active_onnx, Ordering::Relaxed);
        self.session_stats.lock().unwrap().clear();
        self.agent_tokens.lock().unwrap().clear();
        self.metrics.agent_sessions.store(0, Ordering::Relaxed);
    }

    /// Returns `(by_rank, by_length)` top-10 session leaderboard tables.
    pub fn session_leaderboard_snapshot(
        &self,
    ) -> (Vec<SessionPlayerEntry>, Vec<SessionPlayerEntry>) {
        let map = self.session_stats.lock().unwrap();
        let all: Vec<SessionPlayerEntry> = map
            .values()
            .map(|a| SessionPlayerEntry {
                name: a.name.clone(),
                control: a.control,
                rank_points: a.rank_points.round() as u64,
                total_length: a.total_length.round() as u64,
            })
            .collect();

        let mut by_rank = all.clone();
        by_rank.sort_by(|a, b| {
            b.rank_points
                .cmp(&a.rank_points)
                .then_with(|| b.total_length.cmp(&a.total_length))
        });
        by_rank.truncate(10);

        let mut by_length = all;
        by_length.sort_by(|a, b| {
            b.total_length
                .cmp(&a.total_length)
                .then_with(|| b.rank_points.cmp(&a.rank_points))
        });
        by_length.truncate(10);

        (by_rank, by_length)
    }

    /// Formats Prometheus text exposition metrics.
    pub async fn render_prometheus_metrics(&self) -> String {
        let (snakes_alive, pellets_count) = {
            let w = self.world.read().await;
            (w.snakes.len(), w.pellets.len())
        };
        let ticks = self.metrics.ticks_total.load(Ordering::Relaxed);
        let last_tick_ms = self.metrics.last_tick_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let ws = self.metrics.ws_clients.load(Ordering::Relaxed);
        let agents = self.metrics.agent_sessions.load(Ordering::Relaxed);
        let onnx = self.metrics.onnx_bots_active.load(Ordering::Relaxed);
        let onnx_ver = self.metrics.onnx_model_version.load(Ordering::Relaxed);

        format!(
            "# HELP slither_ticks_total Total simulation ticks executed\n\
             # TYPE slither_ticks_total counter\n\
             slither_ticks_total {ticks}\n\
             # HELP slither_tick_duration_ms Duration of the last simulation tick in milliseconds\n\
             # TYPE slither_tick_duration_ms gauge\n\
             slither_tick_duration_ms {last_tick_ms:.3}\n\
             # HELP slither_snakes_alive Current number of alive snakes in the arena\n\
             # TYPE slither_snakes_alive gauge\n\
             slither_snakes_alive {snakes_alive}\n\
             # HELP slither_pellets_count Current number of pellets in the arena\n\
             # TYPE slither_pellets_count gauge\n\
             slither_pellets_count {pellets_count}\n\
             # HELP slither_ws_clients Current connected WebSocket clients\n\
             # TYPE slither_ws_clients gauge\n\
             slither_ws_clients {ws}\n\
             # HELP slither_agent_sessions Active external agent sessions\n\
             # TYPE slither_agent_sessions gauge\n\
             slither_agent_sessions {agents}\n\
             # HELP slither_onnx_bots_active Active ONNX neural network bots\n\
             # TYPE slither_onnx_bots_active gauge\n\
             slither_onnx_bots_active {onnx}\n\
             # HELP slither_onnx_model_version Number of ONNX policy loads/hot-reloads\n\
             # TYPE slither_onnx_model_version counter\n\
             slither_onnx_model_version {onnx_ver}\n"
        )
    }

    /// Checks `config.onnx_model_path` for a new or updated `.onnx` file and hot-reloads it.
    pub fn maybe_hot_reload_onnx(&self) {
        let Some(ref path) = self.config.onnx_model_path else {
            return;
        };
        let Ok(meta) = std::fs::metadata(path) else {
            return;
        };
        let Ok(mtime) = meta.modified() else {
            return;
        };

        let should_reload = {
            let last = self.onnx_last_mtime.lock().unwrap();
            *last != Some(mtime)
        };
        if !should_reload {
            return;
        }

        match OnnxBotRunner::load(path) {
            Ok(new_runner) => {
                *self.onnx_runner.lock().unwrap() = Some(new_runner);
                *self.onnx_last_mtime.lock().unwrap() = Some(mtime);
                let ver = self.metrics.onnx_model_version.fetch_add(1, Ordering::Relaxed) + 1;
                info!(
                    "Hot-reloaded ONNX bot policy v{ver} from {}",
                    path.display()
                );
            }
            Err(err) => {
                warn!("ONNX hot-reload skipped ({err}); keeping previous model");
            }
        }
    }
}

/// If the arena is at `max_players`, eliminates the smallest bot (keeping heuristic and
/// ONNX neural bots balanced) as though it died—bursting into death-drop pellets—so a
/// human player or external MCP agent can take its slot.
pub fn evict_bot_if_full(world: &mut World) {
    if world.snakes.len() < world.config.max_players {
        return;
    }
    let heur_count = world
        .snakes
        .iter()
        .filter(|s| s.alive && s.control == ControlKind::HeuristicBot)
        .count();
    let neural_count = world
        .snakes
        .iter()
        .filter(|s| s.alive && s.control == ControlKind::NeuralBot)
        .count();
    if heur_count == 0 && neural_count == 0 {
        return;
    }
    let target_kind = if neural_count > heur_count {
        ControlKind::NeuralBot
    } else if heur_count > 0 {
        ControlKind::HeuristicBot
    } else {
        ControlKind::NeuralBot
    };
    let victim_id = world
        .snakes
        .iter()
        .filter(|s| s.alive && s.control == target_kind)
        .min_by(|a, b| {
            a.mass
                .partial_cmp(&b.mass)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        })
        .map(|s| s.id);
    if let Some(vid) = victim_id {
        world.kill_snake_as_death(vid);
    }
}

/// Spawns the authoritative fixed-timestep simulation loop on the Tokio runtime.
pub fn spawn_game_loop(state: Arc<AppState>) -> tokio::task::JoinHandle<()> {
    let tick_ms = (1000.0 / state.config.tick_rate_hz.max(1) as f64).round() as u64;
    let period = Duration::from_millis(tick_ms.max(1));

    tokio::spawn(async move {
        let mut interval = tokio::time::interval(period);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let reload_every_ticks = (state.config.tick_rate_hz as u64).max(1) * 2;
        let mut loop_tick = 0u64;

        loop {
            interval.tick().await;
            let started = Instant::now();
            loop_tick += 1;

            // Periodically check for newly exported / updated `.onnx` checkpoints (~every 2s).
            if loop_tick % reload_every_ticks == 0 {
                state.maybe_hot_reload_onnx();
            }

            // 1. Balance bot populations (up to max_players) and run ONNX inference.
            let mut nn_debug_map: HashMap<SnakeId, [f32; 3]> = HashMap::new();
            {
                let mut world = state.world.write().await;
                let non_bots = world
                    .snakes
                    .iter()
                    .filter(|s| {
                        s.alive
                            && matches!(
                                s.control,
                                ControlKind::Human | ControlKind::ExternalAgent
                            )
                    })
                    .count();
                let bot_slots = world.config.max_players.saturating_sub(non_bots);

                let mut runner_guard = state.onnx_runner.lock().unwrap();
                if let Some(ref mut runner) = *runner_guard {
                    // Split remaining bot slots evenly between ONNX and heuristic bots
                    // (e.g. 0 humans -> 5 ONNX + 5 Heuristic; 1 human -> 5 ONNX + 4 Heuristic).
                    let target_onnx = state.config.onnx_bots.min((bot_slots + 1) / 2);
                    let target_heur = state
                        .config
                        .arena
                        .min_bots
                        .min(bot_slots.saturating_sub(target_onnx));
                    world.config.min_bots = target_heur;

                    let mut current_onnx = world
                        .snakes
                        .iter()
                        .filter(|s| s.alive && s.control == ControlKind::NeuralBot)
                        .count();
                    while current_onnx < target_onnx
                        && world.snakes.len() < world.config.max_players
                    {
                        let w = &mut *world;
                        let name =
                            pick_unique_bot_name(NEURAL_BOT_NAMES, &w.snakes, &mut w.rng);
                        let skin = w.rng.range_u8(12);
                        if w.spawn_snake(name, skin, ControlKind::NeuralBot).is_some() {
                            current_onnx += 1;
                        } else {
                            break;
                        }
                    }
                    state
                        .metrics
                        .onnx_bots_active
                        .store(current_onnx, Ordering::Relaxed);

                    let neural_ids: Vec<SnakeId> = world
                        .snakes
                        .iter()
                        .filter(|s| s.alive && s.control == ControlKind::NeuralBot)
                        .map(|s| s.id)
                        .collect();

                    let mut actions = Vec::with_capacity(neural_ids.len());
                    for id in neural_ids {
                        if let (Some(snake), Some(obs)) = (world.get_snake(id), world.observe_snake(id)) {
                            if let Ok(decision) = runner.infer(snake, &obs) {
                                nn_debug_map.insert(id, decision.debug_outputs);
                                actions.push((id, decision.action));
                            }
                        }
                    }
                    for (id, action) in actions {
                        world.set_input(id, action);
                    }
                } else {
                    world.config.min_bots = state.config.arena.min_bots.min(bot_slots);
                }
            }

            // 2. Step the core simulation world & lazily compute debug raycasts only when needed.
            let compute_debug = state.metrics.debug_clients.load(Ordering::Relaxed) > 0;
            let (tick_num, deaths, kill_feed, debug_entries) = {
                let mut world = state.world.write().await;
                let name_map: HashMap<SnakeId, String> = world
                    .snakes
                    .iter()
                    .map(|s| (s.id, s.name.clone()))
                    .collect();

                let events = world.tick();

                // Accumulate per-session Top-3 ranking points & total length eaten.
                {
                    let dt = world.config.tick_dt as f64;
                    let top3 = world.leaderboard(3);
                    let mut stats = state.session_stats.lock().unwrap();
                    for snake in &world.snakes {
                        if !snake.alive {
                            continue;
                        }
                        let eaten = (snake.eaten_ambient_mass
                            + snake.eaten_death_drop_mass
                            + snake.eaten_enemy_trail_mass) as f64;
                        if eaten > 0.0 {
                            let key = (snake.name.clone(), snake.control as u8);
                            let entry = stats.entry(key).or_insert_with(|| SessionPlayerAccum {
                                name: snake.name.clone(),
                                control: snake.control as u8,
                                rank_points: 0.0,
                                total_length: 0.0,
                            });
                            entry.total_length += eaten;
                        }
                    }
                    for (pos, (sid, _)) in top3.iter().enumerate() {
                        if let Some(s) = world.get_snake(*sid) {
                            let pts = match pos {
                                0 => 3.0 * dt,
                                1 => 2.0 * dt,
                                2 => 1.0 * dt,
                                _ => 0.0,
                            };
                            let key = (s.name.clone(), s.control as u8);
                            let entry = stats.entry(key).or_insert_with(|| SessionPlayerAccum {
                                name: s.name.clone(),
                                control: s.control as u8,
                                rank_points: 0.0,
                                total_length: 0.0,
                            });
                            entry.rank_points += pts;
                        }
                    }
                }

                let kill_feed: Vec<KillFeedEvent> = events
                    .deaths
                    .iter()
                    .map(|d| {
                        let victim_name = name_map
                            .get(&d.victim_id)
                            .cloned()
                            .unwrap_or_else(|| "Unknown".to_string());
                        let killer_name = match d.reason {
                            DeathReason::SnakeCollision { killer_id } => {
                                name_map.get(&killer_id).cloned()
                            }
                            DeathReason::ArenaBoundary => None,
                        };
                        KillFeedEvent {
                            victim_id: d.victim_id,
                            victim_name,
                            killer_name,
                            final_mass: d.final_mass,
                            x: d.x,
                            y: d.y,
                        }
                    })
                    .collect();

                let debug_entries = if compute_debug {
                    let mut entries = Vec::with_capacity(world.snakes.len());
                    for snake in &world.snakes {
                        if !snake.alive {
                            continue;
                        }
                        if let Some(obs) = world.observe_snake(snake.id) {
                            let mut ray_dangers = [255u8; NUM_RAYS];
                            for (i, slot) in ray_dangers.iter_mut().enumerate() {
                                *slot = (obs.ray_danger(i).clamp(0.0, 1.0) * 255.0).round() as u8;
                            }
                            let nn_outputs =
                                nn_debug_map.get(&snake.id).copied().unwrap_or([0.0; 3]);
                            entries.push(SnakeDebugInfo {
                                snake_id: snake.id,
                                target_angle: snake.target_angle,
                                ray_dangers,
                                nn_outputs,
                            });
                        }
                    }
                    Some(entries)
                } else {
                    None
                };
                (world.tick, events.deaths, kill_feed, debug_entries)
            };

            // 3. Prune dead external agent tokens.
            if !deaths.is_empty() {
                let mut tokens = state.agent_tokens.lock().unwrap();
                for d in &deaths {
                    tokens.retain(|_, &mut sid| sid != d.victim_id);
                }
                state
                    .metrics
                    .agent_sessions
                    .store(tokens.len(), Ordering::Relaxed);
            }

            // 4. Publish debug overlay (only when debug viewers exist) and broadcast tick.
            if let Some(entries) = debug_entries {
                let mut overlay = state.debug_overlay.write().await;
                *overlay = entries;
            }

            let elapsed_us = started.elapsed().as_micros() as u64;
            state.metrics.ticks_total.store(tick_num, Ordering::Relaxed);
            state.metrics.last_tick_us.store(elapsed_us, Ordering::Relaxed);

            let _ = state.tick_tx.send(TickBroadcast {
                tick: tick_num,
                deaths,
                kill_feed,
            });
        }
    })
}
