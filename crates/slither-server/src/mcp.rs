//! Model Context Protocol (MCP) JSON-RPC 2.0 endpoint (`POST /mcp`).
//!
//! Exposes `join_game`, `observe_arena`, `steer_snake`, and `get_telemetry`
//! so external LLM agents can inspect semantic game state and control snakes directly.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::State;
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use slither_core::{ControlKind, InputAction, SnakeId};

use crate::agent::build_semantic_state;
use crate::state::{evict_bot_if_full, AppState};

#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
}

impl JsonRpcResponse {
    fn ok(id: Option<Value>, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    fn err(id: Option<Value>, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
            }),
        }
    }
}

/// `POST /mcp` JSON-RPC 2.0 handler.
pub async fn mcp_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<JsonRpcRequest>,
) -> Json<JsonRpcResponse> {
    if req.jsonrpc != "2.0" {
        return Json(JsonRpcResponse::err(
            req.id,
            -32600,
            "Invalid Request: jsonrpc must be '2.0'",
        ));
    }

    match req.method.as_str() {
        "initialize" => Json(JsonRpcResponse::ok(
            req.id,
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "family-slither-server",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }),
        )),
        "tools/list" => Json(JsonRpcResponse::ok(
            req.id,
            json!({
                "tools": [
                    {
                        "name": "join_game",
                        "description": "Spawn a new AI-controlled snake in the Slither arena and receive a snake_id and agent_token.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string", "description": "Display name for the snake" },
                                "skin_id": { "type": "integer", "minimum": 0, "maximum": 15 }
                            }
                        }
                    },
                    {
                        "name": "observe_arena",
                        "description": "Get a compact semantic summary of your snake's position, wall distance, 24-ray egocentric obstacle/food scans, nearby threats (including enemy heads, headings, and mass), and top 10 food clusters.",
                        "inputSchema": {
                            "type": "object",
                            "required": ["snake_id"],
                            "properties": {
                                "snake_id": { "type": "integer" }
                            }
                        }
                    },
                    {
                        "name": "steer_snake",
                        "description": "Set your snake's target heading angle (radians) and boost state.",
                        "inputSchema": {
                            "type": "object",
                            "required": ["agent_token", "snake_id", "target_angle"],
                            "properties": {
                                "agent_token": { "type": "string" },
                                "snake_id": { "type": "integer" },
                                "target_angle": { "type": "number" },
                                "boost": { "type": "boolean" }
                            }
                        }
                    },
                    {
                        "name": "leave_game",
                        "description": "Cleanly disconnect and remove your AI-controlled snake from the arena.",
                        "inputSchema": {
                            "type": "object",
                            "required": ["agent_token", "snake_id"],
                            "properties": {
                                "agent_token": { "type": "string" },
                                "snake_id": { "type": "integer" }
                            }
                        }
                    },
                    {
                        "name": "get_telemetry",
                        "description": "Return server telemetry: tick count, tick duration, alive snakes, pellets, leaderboard, and active ONNX/WS counts.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {}
                        }
                    }
                ]
            }),
        )),
        "tools/call" => handle_tool_call(state, req.id, req.params).await,
        _ => Json(JsonRpcResponse::err(
            req.id,
            -32601,
            format!("Method not found: {}", req.method),
        )),
    }
}

async fn handle_tool_call(
    state: Arc<AppState>,
    id: Option<Value>,
    params: Value,
) -> Json<JsonRpcResponse> {
    let Some(tool_name) = params.get("name").and_then(|v| v.as_str()) else {
        return Json(JsonRpcResponse::err(id, -32602, "Missing tool 'name'"));
    };
    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

    match tool_name {
        "join_game" => {
            let name = args
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("MCP-Agent")
                .to_string();
            let skin_id = args.get("skin_id").and_then(|v| v.as_u64()).unwrap_or(0) as u8;

            let mut world = state.world.write().await;
            let active_agents = world
                .snakes
                .iter()
                .filter(|s| s.alive && s.control == ControlKind::ExternalAgent)
                .count();
            if active_agents >= state.config.max_mcp_agents {
                return Json(JsonRpcResponse::err(
                    id,
                    -32000,
                    format!(
                        "Max external agents reached (limit: {})",
                        state.config.max_mcp_agents
                    ),
                ));
            }
            evict_bot_if_full(&mut world);
            let Some(snake_id) = world.spawn_snake(name, skin_id, ControlKind::ExternalAgent) else {
                return Json(JsonRpcResponse::err(id, -32000, "Arena is full"));
            };
            world.rebuild_spatial_grids();
            let arena_radius = world.config.arena_radius;
            drop(world);

            let agent_token = state.register_agent_token(snake_id);
            let payload = json!({
                "agent_token": agent_token,
                "snake_id": snake_id,
                "arena_radius": arena_radius
            });
            Json(tool_text_result(id, payload))
        }
        "observe_arena" => {
            let Some(snake_id) = args.get("snake_id").and_then(|v| v.as_u64()) else {
                return Json(JsonRpcResponse::err(id, -32602, "Missing integer 'snake_id'"));
            };
            let world = state.world.read().await;
            let summary = build_semantic_state(&world, snake_id as SnakeId);
            Json(tool_text_result(id, serde_json::to_value(summary).unwrap()))
        }
        "steer_snake" => {
            let Some(token) = args.get("agent_token").and_then(|v| v.as_str()) else {
                return Json(JsonRpcResponse::err(id, -32602, "Missing 'agent_token'"));
            };
            let Some(snake_id) = args.get("snake_id").and_then(|v| v.as_u64()) else {
                return Json(JsonRpcResponse::err(id, -32602, "Missing 'snake_id'"));
            };
            let Some(target_angle) = args.get("target_angle").and_then(|v| v.as_f64()) else {
                return Json(JsonRpcResponse::err(id, -32602, "Missing 'target_angle'"));
            };
            let boost = args.get("boost").and_then(|v| v.as_bool()).unwrap_or(false);

            let sid = snake_id as SnakeId;
            if !state.validate_agent_token(token, sid) {
                return Json(JsonRpcResponse::err(
                    id,
                    -32001,
                    "Unauthorized: invalid agent_token for snake_id",
                ));
            }
            let mut world = state.world.write().await;
            let accepted = world.set_input(sid, InputAction::new(target_angle as f32, boost));
            Json(tool_text_result(
                id,
                json!({ "accepted": accepted, "snake_id": sid }),
            ))
        }
        "leave_game" => {
            let Some(token) = args.get("agent_token").and_then(|v| v.as_str()) else {
                return Json(JsonRpcResponse::err(id, -32602, "Missing 'agent_token'"));
            };
            let Some(snake_id) = args.get("snake_id").and_then(|v| v.as_u64()) else {
                return Json(JsonRpcResponse::err(id, -32602, "Missing 'snake_id'"));
            };
            let sid = snake_id as SnakeId;
            if !state.validate_agent_token(token, sid) {
                return Json(JsonRpcResponse::err(
                    id,
                    -32001,
                    "Unauthorized: invalid agent_token for snake_id",
                ));
            }
            let mut world = state.world.write().await;
            let removed = world.remove_snake(sid);
            world.rebuild_spatial_grids();
            drop(world);
            state.revoke_agent_token(token);
            Json(tool_text_result(
                id,
                json!({ "left": true, "removed": removed, "snake_id": sid }),
            ))
        }
        "get_telemetry" => {
            let world = state.world.read().await;
            let leaderboard: Vec<Value> = world
                .leaderboard(5)
                .into_iter()
                .filter_map(|(sid, mass)| {
                    world.get_snake(sid).map(|s| {
                        json!({
                            "snake_id": sid,
                            "name": s.name,
                            "mass": (mass * 10.0).round() / 10.0,
                            "kills": s.kills
                        })
                    })
                })
                .collect();
            let payload = json!({
                "tick": world.tick,
                "tick_duration_ms": state.metrics.last_tick_us.load(Ordering::Relaxed) as f64 / 1000.0,
                "snakes_alive": world.snakes.len(),
                "pellets_count": world.pellets.len(),
                "ws_clients": state.metrics.ws_clients.load(Ordering::Relaxed),
                "agent_sessions": state.metrics.agent_sessions.load(Ordering::Relaxed),
                "onnx_bots_active": state.metrics.onnx_bots_active.load(Ordering::Relaxed),
                "leaderboard": leaderboard
            });
            Json(tool_text_result(id, payload))
        }
        other => Json(JsonRpcResponse::err(
            id,
            -32602,
            format!("Unknown tool: {other}"),
        )),
    }
}

fn tool_text_result(id: Option<Value>, payload: Value) -> JsonRpcResponse {
    JsonRpcResponse::ok(
        id,
        json!({
            "content": [
                {
                    "type": "text",
                    "text": payload.to_string()
                }
            ]
        }),
    )
}
