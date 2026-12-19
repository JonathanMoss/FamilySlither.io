//! Binary WebSocket handler for real-time multiplayer state sync.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};
use slither_core::{ControlKind, DeathReason, InputAction, SnakeId};
use tokio::sync::broadcast::error::RecvError;

use crate::protocol::{
    decode_client_message, encode_death, encode_pong, encode_snapshot, encode_welcome,
    ClientMessage,
};
use crate::state::AppState;

pub async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

async fn handle_socket(socket: WebSocket, state: Arc<AppState>) {
    state.metrics.ws_clients.fetch_add(1, Ordering::Relaxed);
    let (mut ws_tx, mut ws_rx) = socket.split();
    let mut tick_rx = state.tick_tx.subscribe();

    let mut snake_id: Option<SnakeId> = None;
    let mut spectating = false;
    let mut follow_snake_id: SnakeId = 0;
    let mut free_cam: (f32, f32) = (0.0, 0.0);
    let mut debug_enabled = false;
    let mut alive_notified = false;

    loop {
        tokio::select! {
            incoming = ws_rx.next() => {
                match incoming {
                    Some(Ok(Message::Binary(bytes))) => {
                        if let Some(msg) = decode_client_message(&bytes) {
                            match msg {
                                ClientMessage::Join { name, skin_id, debug } => {
                                    debug_enabled = debug;
                                    spectating = false;
                                    follow_snake_id = 0;
                                    // If re-joining after death, remove previous snake if still present.
                                    let mut world = state.world.write().await;
                                    if let Some(old_id) = snake_id.take() {
                                        world.remove_snake(old_id);
                                    }
                                    // Maintain max_players cap: when a human joins a full arena,
                                    // eliminate a bot as though it died (bursting into pellets),
                                    // keeping HeuristicBot and NeuralBot populations balanced.
                                    if world.snakes.len() >= world.config.max_players {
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
                                    if let Some(new_id) = world.spawn_snake(name, skin_id, ControlKind::Human) {
                                        world.rebuild_spatial_grids();
                                        snake_id = Some(new_id);
                                        alive_notified = true;
                                        let welcome = encode_welcome(
                                            new_id,
                                            world.config.arena_radius,
                                            state.config.tick_rate_hz,
                                        );
                                        drop(world);
                                        if ws_tx.send(Message::Binary(welcome.into())).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                                ClientMessage::Spectate {
                                    debug,
                                    follow_snake_id: target_id,
                                    cam_x,
                                    cam_y,
                                } => {
                                    debug_enabled = debug;
                                    let was_spectating = spectating;
                                    spectating = true;
                                    follow_snake_id = target_id;
                                    free_cam = (cam_x, cam_y);
                                    alive_notified = false;

                                    let mut world = state.world.write().await;
                                    if let Some(old_id) = snake_id.take() {
                                        world.remove_snake(old_id);
                                        world.rebuild_spatial_grids();
                                    }
                                    let arena_radius = world.config.arena_radius;
                                    drop(world);

                                    if !was_spectating {
                                        let welcome = encode_welcome(
                                            0,
                                            arena_radius,
                                            state.config.tick_rate_hz,
                                        );
                                        if ws_tx.send(Message::Binary(welcome.into())).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                                ClientMessage::Input { target_angle, boost } => {
                                    if let Some(id) = snake_id {
                                        let mut world = state.world.write().await;
                                        world.set_input(id, InputAction::new(target_angle, boost));
                                    }
                                }
                                ClientMessage::Ping { client_time_ms } => {
                                    let tick = state.metrics.ticks_total.load(Ordering::Relaxed);
                                    let pong = encode_pong(client_time_ms, tick);
                                    if ws_tx.send(Message::Binary(pong.into())).await.is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Err(_)) => break,
                    _ => {}
                }
            }
            tick_res = tick_rx.recv() => {
                let broadcast = match tick_res {
                    Ok(b) => b,
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => break,
                };

                if snake_id.is_none() && !spectating {
                    continue;
                }

                // Send explicit Death frame if this client's snake died on this tick.
                if let Some(viewer_id) = snake_id {
                    if alive_notified {
                        if let Some(death) = broadcast.deaths.iter().find(|d| d.victim_id == viewer_id) {
                            alive_notified = false;
                            let reason_code = match death.reason {
                                DeathReason::ArenaBoundary => 0,
                                DeathReason::SnakeCollision { .. } => 1,
                            };
                            let death_frame = encode_death(death.final_mass, 0, reason_code);
                            if ws_tx.send(Message::Binary(death_frame.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                }

                // Encode and send binary StateSnapshot.
                let snapshot = {
                    let world = state.world.read().await;
                    let (effective_viewer, cam_override) = if let Some(id) = snake_id {
                        (id, None)
                    } else if follow_snake_id == 0 {
                        // Free-roam observer: no focused snake, cull pellets around observer camera.
                        (0, Some(free_cam))
                    } else if follow_snake_id == u32::MAX {
                        // Auto-pick best ONNX bot if present, else #1 snake on leaderboard.
                        let best_onnx = world
                            .snakes
                            .iter()
                            .filter(|s| s.alive && s.control == ControlKind::NeuralBot)
                            .max_by(|a, b| a.mass.partial_cmp(&b.mass).unwrap_or(std::cmp::Ordering::Equal))
                            .map(|s| s.id);
                        let picked = best_onnx
                            .or_else(|| world.leaderboard(1).first().map(|(id, _)| *id))
                            .unwrap_or(0);
                        (picked, Some(free_cam))
                    } else if world.get_snake(follow_snake_id).is_some() {
                        (follow_snake_id, None)
                    } else {
                        // Followed snake died: stay in free-roam at last known camera position.
                        (0, Some(free_cam))
                    };

                    if debug_enabled {
                        let overlay = state.debug_overlay.read().await;
                        encode_snapshot(&world, effective_viewer, cam_override, Some(&overlay))
                    } else {
                        encode_snapshot(&world, effective_viewer, cam_override, None)
                    }
                };

                if ws_tx.send(Message::Binary(snapshot.into())).await.is_err() {
                    break;
                }
            }
        }
    }

    // Clean up snake on disconnect.
    if let Some(id) = snake_id {
        let mut world = state.world.write().await;
        world.remove_snake(id);
    }
    state.metrics.ws_clients.fetch_sub(1, Ordering::Relaxed);
}
