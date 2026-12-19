//! Agent-Native REST API (`/api/agent/join`, `/api/agent/state/{snake_id}`, `/api/agent/action`)
//! and semantic state summarization for LLM / external AI agents.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::Json;
use serde::{Deserialize, Serialize};
use slither_core::{
    shortest_angle_diff, ControlKind, InputAction, PelletKind, SnakeId, World,
};

use crate::state::{evict_bot_if_full, AppState};

#[derive(Debug, Deserialize)]
pub struct AgentJoinRequest {
    #[serde(default = "default_agent_name")]
    pub name: String,
    #[serde(default)]
    pub skin_id: u8,
}

fn default_agent_name() -> String {
    "AI-Agent".to_string()
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AgentJoinResponse {
    pub agent_token: String,
    pub snake_id: SnakeId,
    pub arena_radius: f32,
}

#[derive(Debug, Deserialize)]
pub struct AgentActionRequest {
    pub agent_token: String,
    pub snake_id: SnakeId,
    pub target_angle: f32,
    #[serde(default)]
    pub boost: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AgentActionResponse {
    pub accepted: bool,
    pub snake_id: SnakeId,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ThreatSummary {
    pub snake_id: SnakeId,
    pub dist: f32,
    pub rel_angle: f32,
    pub radius: f32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FoodSummary {
    pub dist: f32,
    pub rel_angle: f32,
    pub value: f32,
    pub kind: String,
}

/// Token-efficient semantic snapshot returned to external AI agents.
#[derive(Debug, Serialize, Deserialize)]
pub struct AgentStateSummary {
    pub snake_id: SnakeId,
    pub alive: bool,
    pub tick: u64,
    pub position: [f32; 2],
    pub heading: f32,
    pub mass: f32,
    pub kills: u32,
    pub rank: usize,
    pub alive_count: usize,
    pub wall_distance: f32,
    pub is_boosting: bool,
    pub can_boost: bool,
    pub nearby_threats: Vec<ThreatSummary>,
    pub food_clusters: Vec<FoodSummary>,
}

/// Builds a compact, token-efficient semantic state summary for `snake_id`.
pub fn build_semantic_state(world: &World, snake_id: SnakeId) -> AgentStateSummary {
    let Some(idx) = world.snakes.iter().position(|s| s.id == snake_id) else {
        return AgentStateSummary {
            snake_id,
            alive: false,
            tick: world.tick,
            position: [0.0, 0.0],
            heading: 0.0,
            mass: 0.0,
            kills: 0,
            rank: 0,
            alive_count: world.snakes.len(),
            wall_distance: 0.0,
            is_boosting: false,
            can_boost: false,
            nearby_threats: Vec::new(),
            food_clusters: Vec::new(),
        };
    };

    let snake = &world.snakes[idx];
    let hx = snake.head_x();
    let hy = snake.head_y();
    let heading = snake.heading;
    let (rank, alive_count) = world.compute_rank(idx);
    let dist_center = (hx * hx + hy * hy).sqrt();
    let wall_distance = (world.config.arena_radius - snake.radius - dist_center).max(0.0);

    // Nearest segment per enemy snake within 550 units.
    let mut threats: Vec<ThreatSummary> = Vec::new();
    for other in &world.snakes {
        if !other.alive || other.id == snake_id {
            continue;
        }
        let mut best_d2 = 550.0f32 * 550.0;
        let mut best_pt = None;
        for i in 0..other.len() {
            let dx = other.seg_x[i] - hx;
            let dy = other.seg_y[i] - hy;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_pt = Some((dx, dy));
            }
        }
        if let Some((dx, dy)) = best_pt {
            let dist = best_d2.sqrt();
            let rel_angle = shortest_angle_diff(heading, dy.atan2(dx));
            threats.push(ThreatSummary {
                snake_id: other.id,
                dist: (dist * 10.0).round() / 10.0,
                rel_angle: (rel_angle * 100.0).round() / 100.0,
                radius: (other.radius * 10.0).round() / 10.0,
            });
        }
    }
    threats.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(std::cmp::Ordering::Equal));
    threats.truncate(5);

    // Top 5 food targets scored by value / (dist + 40).
    let mut foods: Vec<(f32, FoodSummary)> = Vec::new();
    world.pellet_grid.query_aabb(hx, hy, 500.0, |entry| {
        let p = &world.pellets[entry.owner_idx as usize];
        let dx = p.x - hx;
        let dy = p.y - hy;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist <= 500.0 {
            let score = p.value / (dist + 40.0);
            let rel_angle = shortest_angle_diff(heading, dy.atan2(dx));
            let kind = match p.kind {
                PelletKind::Ambient => "ambient",
                PelletKind::BoostTrail => "boost",
                PelletKind::DeathDrop => "death_drop",
            }
            .to_string();
            foods.push((
                score,
                FoodSummary {
                    dist: (dist * 10.0).round() / 10.0,
                    rel_angle: (rel_angle * 100.0).round() / 100.0,
                    value: (p.value * 10.0).round() / 10.0,
                    kind,
                },
            ));
        }
    });
    foods.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let food_clusters = foods.into_iter().take(5).map(|(_, f)| f).collect();

    AgentStateSummary {
        snake_id,
        alive: snake.alive,
        tick: world.tick,
        position: [(hx * 10.0).round() / 10.0, (hy * 10.0).round() / 10.0],
        heading: (heading * 1000.0).round() / 1000.0,
        mass: (snake.mass * 10.0).round() / 10.0,
        kills: snake.kills,
        rank,
        alive_count,
        wall_distance: (wall_distance * 10.0).round() / 10.0,
        is_boosting: snake.is_boosting,
        can_boost: snake.can_boost(&world.config),
        nearby_threats: threats,
        food_clusters,
    }
}

/// `POST /api/agent/join`
pub async fn agent_join(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AgentJoinRequest>,
) -> Result<Json<AgentJoinResponse>, (StatusCode, String)> {
    let mut world = state.world.write().await;
    let active_agents = world
        .snakes
        .iter()
        .filter(|s| s.alive && s.control == ControlKind::ExternalAgent)
        .count();
    if active_agents >= state.config.max_mcp_agents {
        return Err((
            StatusCode::TOO_MANY_REQUESTS,
            format!(
                "Max external agents reached (limit: {})",
                state.config.max_mcp_agents
            ),
        ));
    }
    evict_bot_if_full(&mut world);
    let snake_id = world
        .spawn_snake(req.name, req.skin_id, ControlKind::ExternalAgent)
        .ok_or_else(|| (StatusCode::SERVICE_UNAVAILABLE, "Arena is full".to_string()))?;
    world.rebuild_spatial_grids();
    let arena_radius = world.config.arena_radius;
    drop(world);

    let agent_token = state.register_agent_token(snake_id);
    Ok(Json(AgentJoinResponse {
        agent_token,
        snake_id,
        arena_radius,
    }))
}

/// `GET /api/agent/state/{snake_id}`
pub async fn agent_state(
    State(state): State<Arc<AppState>>,
    Path(snake_id): Path<SnakeId>,
) -> Json<AgentStateSummary> {
    let world = state.world.read().await;
    Json(build_semantic_state(&world, snake_id))
}

/// `POST /api/agent/action`
pub async fn agent_action(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AgentActionRequest>,
) -> Result<Json<AgentActionResponse>, (StatusCode, String)> {
    if !state.validate_agent_token(&req.agent_token, req.snake_id) {
        return Err((
            StatusCode::UNAUTHORIZED,
            "Invalid agent_token for snake_id".to_string(),
        ));
    }

    let mut world = state.world.write().await;
    let accepted = world.set_input(req.snake_id, InputAction::new(req.target_angle, req.boost));
    Ok(Json(AgentActionResponse {
        accepted,
        snake_id: req.snake_id,
    }))
}
