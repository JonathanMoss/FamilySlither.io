//! Compact little-endian binary WebSocket protocol for real-time state sync.
//!
//! Avoids JSON overhead on the 30Hz game loop hot path and maps directly to
//! `DataView` reads in the TypeScript HTML5 Canvas client.

use slither_core::{Pellet, Snake, SnakeId, World, NUM_RAYS};

// Client -> Server message opcodes
pub const C2S_JOIN: u8 = 0x01;
pub const C2S_INPUT: u8 = 0x02;
pub const C2S_PING: u8 = 0x03;
pub const C2S_SPECTATE: u8 = 0x04;

// Server -> Client message opcodes
pub const S2C_WELCOME: u8 = 0x81;
pub const S2C_SNAPSHOT: u8 = 0x82;
pub const S2C_PONG: u8 = 0x83;
pub const S2C_DEATH: u8 = 0x84;
pub const S2C_KILL_FEED: u8 = 0x85;

/// Decoded client-to-server binary message.
#[derive(Debug, Clone, PartialEq)]
pub enum ClientMessage {
    Join {
        name: String,
        skin_id: u8,
        debug: bool,
    },
    Input {
        target_angle: f32,
        boost: bool,
    },
    Ping {
        client_time_ms: u64,
    },
    Spectate {
        debug: bool,
        follow_snake_id: SnakeId,
        cam_x: f32,
        cam_y: f32,
    },
}

/// Optional per-snake debug telemetry included in snapshots when `?debug=1`.
#[derive(Debug, Clone, Copy)]
pub struct SnakeDebugInfo {
    pub snake_id: SnakeId,
    pub target_angle: f32,
    /// Quantized ray danger distances (`0..=255` mapping `0.0..=1.0`).
    pub ray_dangers: [u8; NUM_RAYS],
    /// Optional neural-network action outputs `[steer_norm, boost_prob, confidence]`.
    pub nn_outputs: [f32; 3],
}

/// Decodes a binary WebSocket frame from a client.
pub fn decode_client_message(bytes: &[u8]) -> Option<ClientMessage> {
    let &opcode = bytes.first()?;
    match opcode {
        C2S_JOIN => {
            if bytes.len() < 4 {
                return None;
            }
            let skin_id = bytes[1];
            let debug = bytes[2] != 0;
            let name_len = bytes[3] as usize;
            if bytes.len() < 4 + name_len {
                return None;
            }
            let raw_name = std::str::from_utf8(&bytes[4..4 + name_len]).ok()?;
            let trimmed = raw_name.trim();
            let name = if trimmed.is_empty() {
                "Player".to_string()
            } else {
                trimmed.chars().take(24).collect()
            };
            Some(ClientMessage::Join {
                name,
                skin_id,
                debug,
            })
        }
        C2S_INPUT => {
            if bytes.len() < 6 {
                return None;
            }
            let angle = f32::from_le_bytes(bytes[1..5].try_into().ok()?);
            let boost = bytes[5] != 0;
            Some(ClientMessage::Input {
                target_angle: angle,
                boost,
            })
        }
        C2S_PING => {
            if bytes.len() < 9 {
                return None;
            }
            let client_time_ms = u64::from_le_bytes(bytes[1..9].try_into().ok()?);
            Some(ClientMessage::Ping { client_time_ms })
        }
        C2S_SPECTATE => {
            if bytes.len() < 6 {
                return None;
            }
            let debug = bytes[1] != 0;
            let follow_snake_id = u32::from_le_bytes(bytes[2..6].try_into().ok()?);
            let (cam_x, cam_y) = if bytes.len() >= 14 {
                let x = f32::from_le_bytes(bytes[6..10].try_into().ok()?);
                let y = f32::from_le_bytes(bytes[10..14].try_into().ok()?);
                (
                    if x.is_finite() { x } else { 0.0 },
                    if y.is_finite() { y } else { 0.0 },
                )
            } else {
                (0.0, 0.0)
            };
            Some(ClientMessage::Spectate {
                debug,
                follow_snake_id,
                cam_x,
                cam_y,
            })
        }
        _ => None,
    }
}

/// Encodes a `C2S_JOIN` frame (handy for integration tests).
pub fn encode_join(name: &str, skin_id: u8, debug: bool) -> Vec<u8> {
    let name_bytes = name.as_bytes();
    let len = name_bytes.len().min(64);
    let mut buf = Vec::with_capacity(4 + len);
    buf.push(C2S_JOIN);
    buf.push(skin_id);
    buf.push(u8::from(debug));
    buf.push(len as u8);
    buf.extend_from_slice(&name_bytes[..len]);
    buf
}

/// Encodes a `C2S_INPUT` frame.
pub fn encode_input(target_angle: f32, boost: bool) -> Vec<u8> {
    let mut buf = Vec::with_capacity(6);
    buf.push(C2S_INPUT);
    buf.extend_from_slice(&target_angle.to_le_bytes());
    buf.push(u8::from(boost));
    buf
}

/// Encodes a `C2S_PING` frame.
pub fn encode_ping(client_time_ms: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(9);
    buf.push(C2S_PING);
    buf.extend_from_slice(&client_time_ms.to_le_bytes());
    buf
}

/// Encodes `S2C_WELCOME`.
pub fn encode_welcome(snake_id: SnakeId, arena_radius: f32, tick_rate_hz: u16) -> Vec<u8> {
    let mut buf = Vec::with_capacity(11);
    buf.push(S2C_WELCOME);
    buf.extend_from_slice(&snake_id.to_le_bytes());
    buf.extend_from_slice(&arena_radius.to_le_bytes());
    buf.extend_from_slice(&tick_rate_hz.to_le_bytes());
    buf
}

/// Encodes `S2C_PONG`.
pub fn encode_pong(client_time_ms: u64, server_tick: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(17);
    buf.push(S2C_PONG);
    buf.extend_from_slice(&client_time_ms.to_le_bytes());
    buf.extend_from_slice(&server_tick.to_le_bytes());
    buf
}

/// Encodes `S2C_DEATH` with rich recap stats (peak rank, survival seconds, killer name).
pub fn encode_death_rich(
    final_mass: f32,
    kills: u32,
    reason_code: u8,
    peak_rank: u16,
    survived_secs: u32,
    killer_name: &str,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(20 + killer_name.len().min(64));
    buf.push(S2C_DEATH);
    buf.extend_from_slice(&final_mass.to_le_bytes());
    buf.extend_from_slice(&kills.to_le_bytes());
    buf.push(reason_code);
    buf.extend_from_slice(&peak_rank.to_le_bytes());
    buf.extend_from_slice(&survived_secs.to_le_bytes());
    write_str_u8(&mut buf, killer_name);
    buf
}

/// Encodes legacy `S2C_DEATH` (delegates to `encode_death_rich`).
pub fn encode_death(final_mass: f32, kills: u32, reason_code: u8) -> Vec<u8> {
    encode_death_rich(final_mass, kills, reason_code, 0, 0, "")
}

/// Encodes `S2C_KILL_FEED` for live kill-feed toasts and death particle bursts.
pub fn encode_kill_feed(
    victim_mass: f32,
    x: f32,
    y: f32,
    killer_name: &str,
    victim_name: &str,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(16 + killer_name.len() + victim_name.len());
    buf.push(S2C_KILL_FEED);
    buf.extend_from_slice(&victim_mass.to_le_bytes());
    buf.extend_from_slice(&x.to_le_bytes());
    buf.extend_from_slice(&y.to_le_bytes());
    write_str_u8(&mut buf, killer_name);
    write_str_u8(&mut buf, victim_name);
    buf
}

/// Encodes a full `S2C_SNAPSHOT` frame tailored to `viewer_snake_id`.
///
/// Pellets are interest-culled to a radius around the viewer's head (or `free_cam`
/// / arena center if spectating in free-roam) to keep bandwidth tiny.
pub fn encode_snapshot(
    world: &World,
    viewer_snake_id: SnakeId,
    free_cam: Option<(f32, f32)>,
    debug_info: Option<&[SnakeDebugInfo]>,
) -> Vec<u8> {
    let viewer = world.get_snake(viewer_snake_id);
    let alive = viewer.map(|s| s.alive).unwrap_or(false);
    let (cam_x, cam_y) = viewer
        .map(|s| (s.head_x(), s.head_y()))
        .or(free_cam)
        .unwrap_or((0.0, 0.0));

    // Pre-size buffer generously to avoid reallocations.
    let mut buf = Vec::with_capacity(4096);

    // Header
    buf.push(S2C_SNAPSHOT);
    buf.extend_from_slice(&world.tick.to_le_bytes());
    buf.extend_from_slice(&viewer_snake_id.to_le_bytes());
    buf.push(u8::from(alive));
    buf.extend_from_slice(&world.config.arena_radius.to_le_bytes());
    buf.extend_from_slice(&(world.snakes.len() as u16).to_le_bytes());

    // Leaderboard (top 10)
    let lb = world.leaderboard(10);
    buf.push(lb.len() as u8);
    for (id, mass) in lb {
        if let Some(s) = world.get_snake(id) {
            buf.extend_from_slice(&id.to_le_bytes());
            buf.extend_from_slice(&mass.to_le_bytes());
            buf.extend_from_slice(&s.kills.to_le_bytes());
            write_str_u8(&mut buf, &s.name);
        }
    }

    // Snakes (all alive snakes, with segments)
    let alive_snakes: Vec<&Snake> = world.snakes.iter().filter(|s| s.alive).collect();
    buf.extend_from_slice(&(alive_snakes.len() as u16).to_le_bytes());
    for s in alive_snakes {
        buf.extend_from_slice(&s.id.to_le_bytes());
        buf.push(s.control as u8);
        buf.push(s.skin_id);
        let flags = u8::from(s.is_boosting) | (u8::from(s.spawn_shield_secs > 0.0) << 1);
        buf.push(flags);
        buf.extend_from_slice(&s.heading.to_le_bytes());
        buf.extend_from_slice(&s.target_angle.to_le_bytes());
        buf.extend_from_slice(&s.radius.to_le_bytes());
        buf.extend_from_slice(&s.mass.to_le_bytes());
        write_str_u8(&mut buf, &s.name);

        let seg_count = s.len().min(u16::MAX as usize);
        buf.extend_from_slice(&(seg_count as u16).to_le_bytes());
        for i in 0..seg_count {
            buf.extend_from_slice(&s.seg_x[i].to_le_bytes());
            buf.extend_from_slice(&s.seg_y[i].to_le_bytes());
        }
    }

    // Pellets (viewport-culled within 2000 world units of camera to support zoomed-out views)
    let cull_r = 2000.0f32;
    let cull_r_sq = cull_r * cull_r;
    let visible_pellets: Vec<&Pellet> = world
        .pellets
        .iter()
        .filter(|p| {
            let dx = p.x - cam_x;
            let dy = p.y - cam_y;
            dx * dx + dy * dy <= cull_r_sq
        })
        .take(u16::MAX as usize)
        .collect();

    buf.extend_from_slice(&(visible_pellets.len() as u16).to_le_bytes());
    for p in visible_pellets {
        buf.extend_from_slice(&p.id.to_le_bytes());
        buf.extend_from_slice(&p.x.to_le_bytes());
        buf.extend_from_slice(&p.y.to_le_bytes());
        buf.extend_from_slice(&p.radius.to_le_bytes());
        buf.push(p.color_id);
        buf.push(p.kind as u8);
    }

    // Optional debug overlay payload
    if let Some(entries) = debug_info {
        let count = entries.len().min(u16::MAX as usize);
        buf.extend_from_slice(&(count as u16).to_le_bytes());
        for d in &entries[..count] {
            buf.extend_from_slice(&d.snake_id.to_le_bytes());
            buf.extend_from_slice(&d.target_angle.to_le_bytes());
            buf.extend_from_slice(&d.ray_dangers);
            for v in d.nn_outputs {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    } else {
        buf.extend_from_slice(&0u16.to_le_bytes());
    }

    // Recent random big pellet cluster drop ping (active for 180 ticks = 6s at 30 Hz)
    if let Some((bx, by, drop_tick)) = world.last_big_drop {
        let age = world.tick.saturating_sub(drop_tick);
        if age <= 180 {
            buf.push(1u8);
            buf.extend_from_slice(&bx.to_le_bytes());
            buf.extend_from_slice(&by.to_le_bytes());
            buf.extend_from_slice(&(age as u16).to_le_bytes());
        } else {
            buf.push(0u8);
        }
    } else {
        buf.push(0u8);
    }

    buf
}

#[inline]
fn write_str_u8(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(64);
    buf.push(len as u8);
    buf.extend_from_slice(&bytes[..len]);
}
