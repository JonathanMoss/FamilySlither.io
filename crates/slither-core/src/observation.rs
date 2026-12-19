//! Egocentric raycast observation extraction (`[f32; OBS_DIM]`) for RL policies,
//! heuristic bots, and `?debug=1` visualization.

use std::f32::consts::{PI, TAU};

use crate::config::ArenaConfig;
use crate::pellet::{Pellet, PelletKind};
use crate::snake::Snake;
use crate::spatial::SpatialGrid;

/// Number of evenly spaced egocentric rays around the snake's heading.
/// Ray 0 points straight ahead (`rel_angle = 0.0`), increasing counter-clockwise.
pub const NUM_RAYS: usize = 24;

/// Channels per ray: `[danger_dist, food_dist, food_value]`.
pub const RAY_CHANNELS: usize = 3;

/// Number of scalar self-state features appended after the ray channels.
pub const SELF_FEATURES: usize = 8;

/// Number of closest enemy heads tracked explicitly in egocentric coordinates.
pub const MAX_TRACKED_ENEMIES: usize = 3;

/// Features per tracked enemy head:
/// `[norm_dist, bearing_cos, bearing_sin, rel_heading_cos, rel_heading_sin, is_boosting]`.
pub const ENEMY_HEAD_FEATURES: usize = 6;

/// Total observation tensor dimension (`24 * 3 + 8 + 3 * 6 = 98`).
pub const OBS_DIM: usize =
    NUM_RAYS * RAY_CHANNELS + SELF_FEATURES + MAX_TRACKED_ENEMIES * ENEMY_HEAD_FEATURES;

/// Fixed-size egocentric observation tensor ready for zero-copy RL / ONNX inference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservationTensor {
    pub data: [f32; OBS_DIM],
}

impl Default for ObservationTensor {
    fn default() -> Self {
        Self {
            data: [0.0; OBS_DIM],
        }
    }
}

impl ObservationTensor {
    #[inline]
    pub fn as_slice(&self) -> &[f32; OBS_DIM] {
        &self.data
    }

    /// Relative angle (in radians, `[0, TAU)`) of ray `i` from the snake's heading.
    #[inline]
    pub fn ray_rel_angle(i: usize) -> f32 {
        (i as f32) * (TAU / (NUM_RAYS as f32))
    }

    /// Normalized danger distance in `[0.0, 1.0]` (`1.0` = clear up to `ray_max_dist`).
    #[inline]
    pub fn ray_danger(&self, i: usize) -> f32 {
        self.data[i * RAY_CHANNELS]
    }

    /// Normalized nearest food distance in `[0.0, 1.0]` (`1.0` = no food in sector).
    #[inline]
    pub fn ray_food_dist(&self, i: usize) -> f32 {
        self.data[i * RAY_CHANNELS + 1]
    }

    /// Normalized food value in `[0.0, 1.0]` for the best/nearest pellet in ray `i`'s sector.
    #[inline]
    pub fn ray_food_value(&self, i: usize) -> f32 {
        self.data[i * RAY_CHANNELS + 2]
    }

    /// Scalar self-state slice of length `SELF_FEATURES`.
    #[inline]
    pub fn self_features(&self) -> &[f32] {
        &self.data[NUM_RAYS * RAY_CHANNELS..]
    }

    /// Normalized distance from head to arena boundary in `[0.0, 1.0]`.
    #[inline]
    pub fn norm_wall_dist(&self) -> f32 {
        self.data[NUM_RAYS * RAY_CHANNELS + 3]
    }

    /// Cosine of angle between heading and vector toward arena center.
    #[inline]
    pub fn center_dir_cos(&self) -> f32 {
        self.data[NUM_RAYS * RAY_CHANNELS + 4]
    }

    /// Sine of angle between heading and vector toward arena center.
    #[inline]
    pub fn center_dir_sin(&self) -> f32 {
        self.data[NUM_RAYS * RAY_CHANNELS + 5]
    }
}

/// Extracts the egocentric `ObservationTensor` for `snakes[snake_idx]` using the
/// spatial hash grids for O(local) raycast intersection and food sector scanning.
pub fn extract_observation(
    snake_idx: usize,
    snakes: &[Snake],
    pellets: &[Pellet],
    segment_grid: &SpatialGrid,
    pellet_grid: &SpatialGrid,
    cfg: &ArenaConfig,
    rank: usize,
    alive_count: usize,
) -> ObservationTensor {
    let mut obs = ObservationTensor::default();
    let snake = &snakes[snake_idx];
    if !snake.alive {
        return obs;
    }

    let hx = snake.head_x();
    let hy = snake.head_y();
    let heading = snake.heading;
    let head_r = snake.radius;
    let max_dist = cfg.ray_max_dist.max(1.0);
    let inv_max_dist = 1.0 / max_dist;
    let effective_arena_r = (cfg.arena_radius - head_r).max(1.0);

    // Precompute world-space ray unit directions and initialize ray distances.
    let mut ray_dx = [0.0f32; NUM_RAYS];
    let mut ray_dy = [0.0f32; NUM_RAYS];
    let mut danger_dist = [max_dist; NUM_RAYS];
    let mut food_dist = [max_dist; NUM_RAYS];
    let mut food_val = [0.0f32; NUM_RAYS];

    let h_sq = hx * hx + hy * hy;
    let wall_c = h_sq - effective_arena_r * effective_arena_r;

    for i in 0..NUM_RAYS {
        let world_angle = heading + ObservationTensor::ray_rel_angle(i);
        let dx = world_angle.cos();
        let dy = world_angle.sin();
        ray_dx[i] = dx;
        ray_dy[i] = dy;

        // Analytical ray-circle intersection against the circular arena boundary.
        if wall_c >= 0.0 {
            danger_dist[i] = 0.0;
        } else {
            let b = hx * dx + hy * dy;
            let disc = (b * b - wall_c).max(0.0);
            let t_wall = (-b + disc.sqrt()).max(0.0);
            if t_wall < danger_dist[i] {
                danger_dist[i] = t_wall;
            }
        }
    }

    // 1. Enemy snake segments via a single spatial-grid AABB query.
    let owner_self = snake_idx as u32;
    let ray_step = TAU / (NUM_RAYS as f32);
    let seg_query_extent = max_dist + cfg.max_radius + head_r;

    segment_grid.query_aabb(hx, hy, seg_query_extent, |entry| {
        if entry.owner_idx == owner_self {
            return;
        }
        let rx = entry.x - hx;
        let ry = entry.y - hy;
        let eff_r = entry.radius + head_r;
        let dist_sq = rx * rx + ry * ry;
        let max_reach = max_dist + eff_r;
        if dist_sq > max_reach * max_reach {
            return;
        }

        let eff_r_sq = eff_r * eff_r;
        if dist_sq <= eff_r_sq {
            // Overlapping right now: zero out nearest ray(s).
            let rel = (ry.atan2(rx) - heading).rem_euclid(TAU);
            let center_ray = ((rel / ray_step).round() as usize) % NUM_RAYS;
            danger_dist[center_ray] = 0.0;
            return;
        }

        let dist = dist_sq.sqrt();
        let rel_angle = (ry.atan2(rx) - heading).rem_euclid(TAU);
        let half_span = (eff_r / dist).min(1.0).asin();
        let rays_each_side = (half_span / ray_step).ceil() as isize;
        let center_ray = ((rel_angle / ray_step).round() as isize).rem_euclid(NUM_RAYS as isize);

        for offset in -rays_each_side..=rays_each_side {
            let i = (center_ray + offset).rem_euclid(NUM_RAYS as isize) as usize;
            let proj = rx * ray_dx[i] + ry * ray_dy[i];
            if proj <= 0.0 {
                continue;
            }
            let perp_sq = dist_sq - proj * proj;
            if perp_sq <= eff_r_sq {
                let hit_t = (proj - (eff_r_sq - perp_sq).max(0.0).sqrt()).max(0.0);
                if hit_t < danger_dist[i] {
                    danger_dist[i] = hit_t;
                }
            }
        }
    });

    // 2. Food pellets via a single spatial-grid AABB query.
    //    Ignore self-dropped boost trails and strongly prioritize pellets dropped by
    //    other snakes (death drops & rival boost trails) over ambient food.
    let my_snake_id = snake.id;
    let mut best_food_score = [0.0f32; NUM_RAYS];
    pellet_grid.query_aabb(hx, hy, max_dist, |entry| {
        let pellet = &pellets[entry.owner_idx as usize];
        if pellet.kind == PelletKind::BoostTrail && pellet.owner_id == Some(my_snake_id) {
            return;
        }
        let rx = entry.x - hx;
        let ry = entry.y - hy;
        let dist_sq = rx * rx + ry * ry;
        if dist_sq > max_dist * max_dist {
            return;
        }
        let dist = dist_sq.sqrt();
        let rel = (ry.atan2(rx) - heading).rem_euclid(TAU);
        let i = ((rel / ray_step).round() as usize) % NUM_RAYS;

        let (kind_weight, norm_val) = match pellet.kind {
            PelletKind::DeathDrop => (2.8, ((pellet.value / 10.0) + 0.35).clamp(0.0, 1.0)),
            PelletKind::BoostTrail => (1.8, ((pellet.value / 12.0) + 0.25).clamp(0.0, 1.0)),
            PelletKind::Ambient => (1.0, (pellet.value / 15.0).clamp(0.0, 1.0)),
        };
        // Superlinear value^1.4 priority strongly favors the biggest pellets in each ray sector.
        let size_weight = pellet.value.max(0.1).powf(1.4);
        let score = kind_weight * size_weight / (dist * inv_max_dist + 0.15);
        if score > best_food_score[i] {
            best_food_score[i] = score;
            food_dist[i] = dist;
            food_val[i] = norm_val;
        }
    });

    // Pack ray channels into tensor.
    for i in 0..NUM_RAYS {
        let base = i * RAY_CHANNELS;
        obs.data[base] = (danger_dist[i] * inv_max_dist).clamp(0.0, 1.0);
        obs.data[base + 1] = (food_dist[i] * inv_max_dist).clamp(0.0, 1.0);
        obs.data[base + 2] = food_val[i];
    }

    // Pack 8 egocentric scalar self-state features.
    let s_base = NUM_RAYS * RAY_CHANNELS;
    let speed_span = (cfg.boost_speed - cfg.base_speed).max(1.0);
    let norm_speed = ((snake.speed - cfg.base_speed) / speed_span).clamp(0.0, 1.0);
    let norm_mass = (snake.mass / 500.0).clamp(0.0, 1.0);
    let can_boost = if snake.can_boost(cfg) { 1.0 } else { 0.0 };

    let dist_from_center = h_sq.sqrt();
    let norm_wall_dist = ((effective_arena_r - dist_from_center) / effective_arena_r).clamp(0.0, 1.0);

    let (center_cos, center_sin) = if dist_from_center > 1e-4 {
        let to_center_angle = (-hy).atan2(-hx);
        let rel = to_center_angle - heading;
        (rel.cos(), rel.sin())
    } else {
        (1.0, 0.0)
    };

    let is_boosting = if snake.is_boosting { 1.0 } else { 0.0 };
    let norm_rank = if alive_count <= 1 {
        1.0
    } else {
        (1.0 - (rank as f32) / ((alive_count - 1) as f32)).clamp(0.0, 1.0)
    };

    obs.data[s_base] = norm_speed;
    obs.data[s_base + 1] = norm_mass;
    obs.data[s_base + 2] = can_boost;
    obs.data[s_base + 3] = norm_wall_dist;
    obs.data[s_base + 4] = center_cos.clamp(-1.0, 1.0);
    obs.data[s_base + 5] = center_sin.clamp(-1.0, 1.0);
    obs.data[s_base + 6] = is_boosting;
    obs.data[s_base + 7] = norm_rank;

    // 3. Track the `MAX_TRACKED_ENEMIES` closest enemy heads (distance, egocentric bearing,
    //    relative heading vector, and boost state) so policies can anticipate rival turns & cutoffs.
    let e_base = s_base + SELF_FEATURES;
    let enemy_range = 600.0f32;
    let inv_enemy_range = 1.0 / enemy_range;
    let mut closest: [(f32, usize); MAX_TRACKED_ENEMIES] = [(f32::INFINITY, usize::MAX); MAX_TRACKED_ENEMIES];

    for (other_idx, other) in snakes.iter().enumerate() {
        if other_idx == snake_idx || !other.alive {
            continue;
        }
        let rx = other.head_x() - hx;
        let ry = other.head_y() - hy;
        let d2 = rx * rx + ry * ry;
        if d2 < closest[MAX_TRACKED_ENEMIES - 1].0 {
            closest[MAX_TRACKED_ENEMIES - 1] = (d2, other_idx);
            // Small insertion sort (3 elements).
            let mut k = MAX_TRACKED_ENEMIES - 1;
            while k > 0 && closest[k].0 < closest[k - 1].0 {
                closest.swap(k, k - 1);
                k -= 1;
            }
        }
    }

    for (slot, &(d2, other_idx)) in closest.iter().enumerate() {
        let off = e_base + slot * ENEMY_HEAD_FEATURES;
        if other_idx == usize::MAX {
            obs.data[off] = 1.0; // max distance (no enemy)
            obs.data[off + 1] = 0.0;
            obs.data[off + 2] = 0.0;
            obs.data[off + 3] = 0.0;
            obs.data[off + 4] = 0.0;
            obs.data[off + 5] = 0.0;
            continue;
        }
        let other = &snakes[other_idx];
        let rx = other.head_x() - hx;
        let ry = other.head_y() - hy;
        let dist = d2.sqrt();
        let bearing = ry.atan2(rx) - heading;
        let rel_heading = other.heading - heading;

        obs.data[off] = (dist * inv_enemy_range).clamp(0.0, 1.0);
        obs.data[off + 1] = bearing.cos().clamp(-1.0, 1.0);
        obs.data[off + 2] = bearing.sin().clamp(-1.0, 1.0);
        obs.data[off + 3] = rel_heading.cos().clamp(-1.0, 1.0);
        obs.data[off + 4] = rel_heading.sin().clamp(-1.0, 1.0);
        obs.data[off + 5] = if other.is_boosting { 1.0 } else { 0.0 };
    }

    // Sanity guarantee: no NaN/Inf ever leaks into RL observations.
    debug_assert!(obs.data.iter().all(|v| v.is_finite()));
    let _ = PI; // keep import clean if needed
    obs
}
