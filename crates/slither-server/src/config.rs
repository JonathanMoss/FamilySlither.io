//! Server configuration loaded from environment variables.

use std::env;
use std::path::PathBuf;

use slither_core::ArenaConfig;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub arena: ArenaConfig,
    pub tick_rate_hz: u16,
    pub world_seed: u64,
    pub onnx_model_path: Option<PathBuf>,
    pub onnx_bots: usize,
    pub max_mcp_agents: usize,
    pub highscores_path: Option<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "0.0.0.0:8080".to_string(),
            arena: ArenaConfig::default(),
            tick_rate_hz: 30,
            world_seed: 2026_01_01,
            onnx_model_path: None,
            onnx_bots: 0,
            max_mcp_agents: 5,
            highscores_path: None,
        }
    }
}

impl ServerConfig {
    /// Parses configuration from environment variables (`PORT`, `BIND_ADDR`, `MIN_BOTS`,
    /// `MAX_PLAYERS`, `ARENA_RADIUS`, `TICK_RATE_HZ`, `ONNX_MODEL_PATH`, `ONNX_BOTS`).
    pub fn from_env() -> Self {
        let mut cfg = Self::default();

        if let Ok(addr) = env::var("BIND_ADDR") {
            cfg.bind_addr = addr;
        } else if let Ok(port) = env::var("PORT") {
            cfg.bind_addr = format!("0.0.0.0:{port}");
        }

        if let Ok(v) = env::var("MIN_BOTS") {
            if let Ok(n) = v.parse::<usize>() {
                cfg.arena.min_bots = n;
            }
        }
        if let Ok(v) = env::var("MAX_PLAYERS") {
            if let Ok(n) = v.parse::<usize>() {
                cfg.arena.max_players = n;
            }
        }
        if let Ok(v) = env::var("ARENA_RADIUS") {
            if let Ok(r) = v.parse::<f32>() {
                cfg.arena.arena_radius = r.clamp(400.0, 10000.0);
            }
        }
        if let Ok(v) = env::var("TICK_RATE_HZ") {
            if let Ok(hz) = v.parse::<u16>() {
                cfg.tick_rate_hz = hz.clamp(10, 120);
                cfg.arena.tick_dt = 1.0 / (cfg.tick_rate_hz as f32);
            }
        }
        if let Ok(v) = env::var("WORLD_SEED") {
            if let Ok(s) = v.parse::<u64>() {
                cfg.world_seed = s;
            }
        }
        if let Ok(path) = env::var("ONNX_MODEL_PATH") {
            if !path.trim().is_empty() {
                cfg.onnx_model_path = Some(PathBuf::from(path));
                cfg.onnx_bots = 6; // default ONNX bots when a model path is provided
            }
        }
        if let Ok(v) = env::var("ONNX_BOTS") {
            if let Ok(n) = v.parse::<usize>() {
                cfg.onnx_bots = n;
            }
        }
        if let Ok(v) = env::var("MAX_MCP_AGENTS") {
            if let Ok(n) = v.parse::<usize>() {
                cfg.max_mcp_agents = n;
            }
        }
        if let Ok(v) = env::var("TARGET_AMBIENT_PELLETS") {
            if let Ok(n) = v.parse::<usize>() {
                cfg.arena.target_ambient_pellets = n;
            }
        }
        if let Ok(v) = env::var("MAX_AMBIENT_PELLETS") {
            if let Ok(n) = v.parse::<usize>() {
                cfg.arena.max_ambient_pellets = n;
            }
        }
        if let Ok(v) = env::var("AMBIENT_PELLET_SPAWN_RATE") {
            if let Ok(r) = v.parse::<f32>() {
                cfg.arena.ambient_pellet_spawn_per_sec = r.clamp(0.0, 200.0);
            }
        }
        if let Ok(v) = env::var("BIG_DROP_INTERVAL_SECS") {
            if let Ok(s) = v.parse::<f32>() {
                cfg.arena.big_drop_interval_secs = s.max(0.0);
            }
        }
        if let Ok(path) = env::var("HIGHSCORES_PATH") {
            if !path.trim().is_empty() {
                cfg.highscores_path = Some(PathBuf::from(path));
            }
        }

        cfg
    }
}
