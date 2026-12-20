//! `slither-server`: Authoritative multiplayer game server with binary WebSockets,
//! native ONNX Runtime bot inference, Prometheus metrics, and Agent REST + MCP endpoints.

pub mod agent;
pub mod assets;
pub mod config;
pub mod highscores;
pub mod mcp;
pub mod onnx_bot;
pub mod protocol;
pub mod state;
pub mod ws;

use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::State;
use axum::http::header;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

pub use config::ServerConfig;
pub use state::{spawn_game_loop, AppState};

/// Builds the full Axum `Router` for `slither-server`.
pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/metrics", get(metrics))
        .route("/ws", get(ws::ws_handler))
        .route("/api/agent/join", post(agent::agent_join))
        .route("/api/agent/state/{snake_id}", get(agent::agent_state))
        .route("/api/agent/action", post(agent::agent_action))
        .route("/api/rl/stats", get(rl_stats))
        .route("/api/highscores", get(highscores_handler))
        .route("/api/leaderboard/history", get(leaderboard_history_handler))
        .route("/mcp", post(mcp::mcp_handler))
        .fallback(assets::static_handler)
        .with_state(state)
}

async fn healthz(State(state): State<Arc<AppState>>) -> Json<Value> {
    let world = state.world.read().await;
    Json(json!({
        "status": "ok",
        "tick": world.tick,
        "snakes": world.snakes.len(),
        "pellets": world.pellets.len(),
        "onnx_bots_active": state.metrics.onnx_bots_active.load(Ordering::Relaxed),
        "onnx_model_version": state.metrics.onnx_model_version.load(Ordering::Relaxed)
    }))
}

async fn rl_stats(State(state): State<Arc<AppState>>) -> Json<Value> {
    let onnx_bots = state.metrics.onnx_bots_active.load(Ordering::Relaxed);
    let model_ver = state.metrics.onnx_model_version.load(Ordering::Relaxed);

    let training: Option<Value> = state.config.onnx_model_path.as_ref().and_then(|p| {
        let stats_path = p.with_file_name("rl_stats.json");
        let raw = std::fs::read_to_string(stats_path).ok()?;
        serde_json::from_str(&raw).ok()
    });

    Json(json!({
        "onnx_bots_active": onnx_bots,
        "onnx_model_version": model_ver,
        "training": training
    }))
}

async fn highscores_handler(State(state): State<Arc<AppState>>) -> Json<Value> {
    let snap = state.highscores.lock().unwrap().snapshot();
    Json(serde_json::to_value(snap).unwrap_or_else(|_| json!({})))
}

async fn leaderboard_history_handler(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (by_rank, by_length) = state.session_leaderboard_snapshot();
    Json(json!({
        "by_rank": by_rank,
        "by_length": by_length
    }))
}

async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let body = state.render_prometheus_metrics().await;
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}
