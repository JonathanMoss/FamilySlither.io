//! Binary WebSocket handler for real-time multiplayer state sync.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};
use slither_core::{ControlKind, DeathReason, InputAction, SnakeId};
use tokio::sync::broadcast::error::RecvError;

use crate::protocol::{
    decode_client_message, encode_death_rich, encode_kill_feed, encode_pong, encode_snapshot,
    encode_welcome, ClientMessage,
};
use crate::state::{evict_bot_if_full, AppState};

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
    let mut debug_counted = false;
    let mut alive_notified = false;

    // Per-run human stats for rich death recap & Family Hall of Fame
    let mut player_name = String::new();
    let mut joined_at: Option<Instant> = None;
    let mut peak_rank: u16 = u16::MAX;
    let mut peak_mass: f32 = 0.0;
    let mut last_kills: u32 = 0;

    let sync_debug_counter = |enabled: bool, counted: &mut bool| {
        if enabled && !*counted {
            state.metrics.debug_clients.fetch_add(1, Ordering::Relaxed);
            *counted = true;
        } else if !enabled && *counted {
            state.metrics.debug_clients.fetch_sub(1, Ordering::Relaxed);
            *counted = false;
        }
    };

    loop {
        tokio::select! {
            incoming = ws_rx.next() => {
                match incoming {
                    Some(Ok(Message::Binary(bytes))) => {
                        if let Some(msg) = decode_client_message(&bytes) {
                            match msg {
                                ClientMessage::Join { name, skin_id, debug } => {
                                    debug_enabled = debug;
                                    sync_debug_counter(debug_enabled, &mut debug_counted);
                                    spectating = false;
                                    follow_snake_id = 0;
                                    // If re-joining while still alive, remove previous snake.
                                    let mut world = state.world.write().await;
                                    if let Some(old_id) = snake_id.take() {
                                        if alive_notified {
                                            world.remove_snake(old_id);
                                        }
                                    }
                                    alive_notified = false;
                                    // If no other humans are currently in the arena, reset the
                                    // match fresh so the human starts on a level playing field.
                                    let other_humans = world
                                        .snakes
                                        .iter()
                                        .filter(|s| s.alive && s.control == ControlKind::Human)
                                        .count();
                                    if other_humans == 0 {
                                        state.reset_arena_for_first_human(&mut world);
                                    } else {
                                        // Maintain max_players cap by eliminating a bot as though it died.
                                        evict_bot_if_full(&mut world);
                                    }
                                    let join_name = name.clone();
                                    if let Some(new_id) = world.spawn_snake(name, skin_id, ControlKind::Human) {
                                        world.rebuild_spatial_grids();
                                        snake_id = Some(new_id);
                                        alive_notified = true;
                                        player_name = join_name;
                                        joined_at = Some(Instant::now());
                                        peak_rank = world.snakes.len().max(1) as u16;
                                        peak_mass = world.config.initial_mass;
                                        last_kills = 0;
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
                                    sync_debug_counter(debug_enabled, &mut debug_counted);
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
                                    if alive_notified {
                                        if let Some(id) = snake_id {
                                            let mut world = state.world.write().await;
                                            world.set_input(id, InputAction::new(target_angle, boost));
                                        }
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

                // Broadcast live kill-feed & death-burst events to client.
                for kf in &broadcast.kill_feed {
                    let frame = encode_kill_feed(
                        kf.final_mass,
                        kf.x,
                        kf.y,
                        kf.killer_name.as_deref().unwrap_or(""),
                        &kf.victim_name,
                    );
                    if ws_tx.send(Message::Binary(frame.into())).await.is_err() {
                        break;
                    }
                }

                // Send explicit rich Death frame & record Hall of Fame if this client's snake died.
                if let Some(viewer_id) = snake_id {
                    if alive_notified {
                        if let Some(death) = broadcast.deaths.iter().find(|d| d.victim_id == viewer_id) {
                            alive_notified = false;
                            snake_id = None;
                            let reason_code = match death.reason {
                                DeathReason::ArenaBoundary => 0,
                                DeathReason::SnakeCollision { .. } => 1,
                            };
                            let survived_secs = joined_at
                                .map(|t| t.elapsed().as_secs() as u32)
                                .unwrap_or(0);
                            let killer_name = broadcast
                                .kill_feed
                                .iter()
                                .find(|kf| kf.victim_id == viewer_id)
                                .and_then(|kf| kf.killer_name.as_deref())
                                .unwrap_or("");
                            let best_mass = peak_mass.max(death.final_mass);
                            let best_rank = if peak_rank == u16::MAX { 1 } else { peak_rank };
                            state.highscores.lock().unwrap().record(
                                &player_name,
                                best_mass,
                                last_kills,
                                survived_secs,
                            );
                            let death_frame = encode_death_rich(
                                death.final_mass,
                                last_kills,
                                reason_code,
                                best_rank,
                                survived_secs,
                                killer_name,
                            );
                            if ws_tx.send(Message::Binary(death_frame.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                }

                // Fallback: if this client's snake vanished (e.g. client lagged past its death tick),
                // immediately clear snake_id and notify death so the client never gets stuck.
                if alive_notified {
                    if let Some(id) = snake_id {
                        let missing = {
                            let world = state.world.read().await;
                            world.get_snake(id).is_none()
                        };
                        if missing {
                            alive_notified = false;
                            snake_id = None;
                            let survived_secs = joined_at
                                .map(|t| t.elapsed().as_secs() as u32)
                                .unwrap_or(0);
                            let best_rank = if peak_rank == u16::MAX { 1 } else { peak_rank };
                            let death_frame = encode_death_rich(
                                peak_mass,
                                last_kills,
                                1,
                                best_rank,
                                survived_secs,
                                "",
                            );
                            if ws_tx.send(Message::Binary(death_frame.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                }

                if snake_id.is_none() && !spectating {
                    continue;
                }

                // Encode and send binary StateSnapshot (and update human peak stats while alive).
                let snapshot = {
                    let world = state.world.read().await;
                    if let Some(id) = snake_id {
                        if alive_notified {
                            if let Some(idx) = world.snakes.iter().position(|s| s.id == id) {
                                let s = &world.snakes[idx];
                                if s.mass > peak_mass {
                                    peak_mass = s.mass;
                                }
                                last_kills = s.kills;
                                let (rank0, _) = world.compute_rank(idx);
                                let rank1 = (rank0 + 1) as u16;
                                if rank1 < peak_rank {
                                    peak_rank = rank1;
                                }
                            }
                        }
                    }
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

    // Clean up snake & debug counter on disconnect (and save Hall of Fame if alive >= 5s).
    sync_debug_counter(false, &mut debug_counted);
    if let Some(id) = snake_id {
        if alive_notified {
            let survived_secs = joined_at.map(|t| t.elapsed().as_secs() as u32).unwrap_or(0);
            if survived_secs >= 5 {
                state.highscores.lock().unwrap().record(
                    &player_name,
                    peak_mass,
                    last_kills,
                    survived_secs,
                );
            }
        }
        let mut world = state.world.write().await;
        world.remove_snake(id);
    }
    state.metrics.ws_clients.fetch_sub(1, Ordering::Relaxed);
}
