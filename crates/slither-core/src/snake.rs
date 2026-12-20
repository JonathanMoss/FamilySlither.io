//! Snake entity, control inputs, and smooth segment-following kinematics.

use std::f32::consts::{PI, TAU};

use crate::config::ArenaConfig;

/// Unique identifier for a snake in the arena.
pub type SnakeId = u32;

/// Who controls this snake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ControlKind {
    /// Human player connected over WebSocket.
    Human = 0,
    /// Built-in heuristic bot inside `slither-core`.
    HeuristicBot = 1,
    /// Neural network bot (ONNX runtime or Python RL policy).
    NeuralBot = 2,
    /// External AI agent via REST / MCP.
    ExternalAgent = 3,
}

/// Steering and boost command submitted for a snake on a tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InputAction {
    /// Desired absolute world heading in radians.
    pub target_angle: f32,
    /// Whether the snake wants to boost this tick.
    pub boost: bool,
}

impl InputAction {
    #[inline]
    pub fn new(target_angle: f32, boost: bool) -> Self {
        Self {
            target_angle,
            boost,
        }
    }
}

/// A snake entity with flat contiguous segment coordinate buffers (`Vec<f32>`).
///
/// Index `0` in `seg_x` / `seg_y` is always the head; subsequent indices follow
/// smoothly along the body toward the tail.
#[derive(Debug, Clone)]
pub struct Snake {
    pub id: SnakeId,
    pub name: String,
    pub skin_id: u8,
    pub control: ControlKind,

    /// Current heading angle in radians (`[-PI, PI]`).
    pub heading: f32,
    /// Desired heading angle in radians.
    pub target_angle: f32,
    /// Whether the controller is requesting boost.
    pub wants_boost: bool,
    /// Whether the snake is actively boosting this tick (requires sufficient mass).
    pub is_boosting: bool,
    /// Current forward speed in world units per second.
    pub speed: f32,

    /// Current snake mass (determines segment count, radius, and score).
    pub mass: f32,
    /// Accumulated drained mass waiting to emit the next trailing boost pellet.
    pub boost_drain_accum: f32,
    /// Current body/head collision radius.
    pub radius: f32,
    /// Cumulative pellets/kills score (tracks mass or peak score).
    pub score: f32,
    /// Number of kills credited to this snake.
    pub kills: u32,
    /// Whether the snake is currently alive.
    pub alive: bool,
    /// Remaining spawn invulnerability time in seconds (`> 0.0` = shielded from snake collisions).
    pub spawn_shield_secs: f32,

    /// Per-tick nutritional breakdown by pellet source (reset every `World::tick()`).
    pub eaten_ambient_mass: f32,
    pub eaten_enemy_trail_mass: f32,
    pub eaten_death_drop_mass: f32,
    pub eaten_self_trail_mass: f32,
    /// Superlinear (`value^1.4`) big-pellet score accumulated this tick for non-self pellets.
    pub eaten_big_pellet_score: f32,

    /// Flat contiguous X coordinates of segments (`0` = head).
    pub seg_x: Vec<f32>,
    /// Flat contiguous Y coordinates of segments (`0` = head).
    pub seg_y: Vec<f32>,

    /// Immutable head-path history (oldest at index 0, newest head at the back)
    /// with cumulative arc length in `trail_dist`. Eliminates chord-shrinkage on tight curls.
    trail_x: Vec<f32>,
    trail_y: Vec<f32>,
    trail_dist: Vec<f32>,
}

impl Snake {
    /// Spawns a new snake at `(head_x, head_y)` facing `heading`, with its initial
    /// body trailing straight behind the head.
    pub fn spawn(
        id: SnakeId,
        name: impl Into<String>,
        skin_id: u8,
        control: ControlKind,
        head_x: f32,
        head_y: f32,
        heading: f32,
        cfg: &ArenaConfig,
    ) -> Self {
        let heading = normalize_angle(heading);
        let mass = cfg.initial_mass;
        let radius = Self::compute_radius(mass, cfg);
        let seg_count = Self::compute_target_segments(mass, cfg);

        let mut seg_x = Vec::with_capacity(seg_count.max(32));
        let mut seg_y = Vec::with_capacity(seg_count.max(32));
        let mut trail_x = Vec::with_capacity(seg_count * 2 + 32);
        let mut trail_y = Vec::with_capacity(seg_count * 2 + 32);
        let mut trail_dist = Vec::with_capacity(seg_count * 2 + 32);

        let dx = heading.cos() * cfg.segment_spacing;
        let dy = heading.sin() * cfg.segment_spacing;
        for i in 0..seg_count {
            let fi = i as f32;
            seg_x.push(head_x - dx * fi);
            seg_y.push(head_y - dy * fi);
        }
        // Populate trail from tail (index 0) to head (last index) with exact cumulative arc length.
        for i in (0..seg_count).rev() {
            trail_x.push(seg_x[i]);
            trail_y.push(seg_y[i]);
            trail_dist.push(((seg_count - 1 - i) as f32) * cfg.segment_spacing);
        }

        Self {
            id,
            name: name.into(),
            skin_id,
            control,
            heading,
            target_angle: heading,
            wants_boost: false,
            is_boosting: false,
            speed: cfg.base_speed,
            mass,
            boost_drain_accum: 0.0,
            radius,
            score: mass,
            kills: 0,
            alive: true,
            spawn_shield_secs: 0.0,
            eaten_ambient_mass: 0.0,
            eaten_enemy_trail_mass: 0.0,
            eaten_death_drop_mass: 0.0,
            eaten_self_trail_mass: 0.0,
            eaten_big_pellet_score: 0.0,
            seg_x,
            seg_y,
            trail_x,
            trail_y,
            trail_dist,
        }
    }

    #[inline]
    pub fn head_x(&self) -> f32 {
        self.seg_x[0]
    }

    #[inline]
    pub fn head_y(&self) -> f32 {
        self.seg_y[0]
    }

    #[inline]
    pub fn tail_x(&self) -> f32 {
        *self.seg_x.last().unwrap_or(&0.0)
    }

    #[inline]
    pub fn tail_y(&self) -> f32 {
        *self.seg_y.last().unwrap_or(&0.0)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.seg_x.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.seg_x.is_empty()
    }

    #[inline]
    pub fn can_boost(&self, cfg: &ArenaConfig) -> bool {
        self.mass > cfg.min_boost_mass
    }

    #[inline]
    pub fn compute_radius(mass: f32, cfg: &ArenaConfig) -> f32 {
        (cfg.base_radius + cfg.radius_growth * mass.max(0.0).sqrt()).min(cfg.max_radius)
    }

    #[inline]
    pub fn compute_target_segments(mass: f32, cfg: &ArenaConfig) -> usize {
        let extra = (mass.max(0.0) * cfg.segments_per_mass).floor() as usize;
        (cfg.base_segments + extra).clamp(cfg.base_segments, cfg.max_segments)
    }

    /// Applies an `InputAction` to this snake.
    #[inline]
    pub fn apply_input(&mut self, action: InputAction) {
        if action.target_angle.is_finite() {
            self.target_angle = normalize_angle(action.target_angle);
        }
        self.wants_boost = action.boost;
    }

    /// Advances the snake's heading, boost state, mass drain, head position, and
    /// smooth segment-following chain for one fixed tick `dt`.
    ///
    /// Returns the number of trailing boost pellets to emit behind the tail this tick.
    pub fn step(&mut self, cfg: &ArenaConfig, dt: f32) -> u32 {
        if !self.alive {
            return 0;
        }
        if self.spawn_shield_secs > 0.0 {
            self.spawn_shield_secs = (self.spawn_shield_secs - dt).max(0.0);
        }

        // 1. Boost resolution & mass drain.
        let mut pellets_to_drop = 0u32;
        if self.wants_boost && self.mass > cfg.min_boost_mass {
            self.is_boosting = true;
            self.speed = cfg.boost_speed;
            let drain = (cfg.boost_mass_drain_per_sec * dt).min(self.mass - cfg.min_boost_mass);
            self.mass -= drain;
            self.boost_drain_accum += drain;
            while self.boost_drain_accum >= cfg.boost_pellet_value {
                self.boost_drain_accum -= cfg.boost_pellet_value;
                pellets_to_drop += 1;
            }
        } else {
            self.is_boosting = false;
            self.speed = cfg.base_speed;
        }

        // 2. Turn-rate-limited steering (slightly tighter turn rate when smaller, smoother when huge).
        let size_turn_scale = (cfg.base_radius / self.radius).clamp(0.65, 1.0);
        let max_delta = cfg.max_turn_rate * size_turn_scale * dt;
        let diff = shortest_angle_diff(self.heading, self.target_angle);
        let clamped_diff = diff.clamp(-max_delta, max_delta);
        self.heading = normalize_angle(self.heading + clamped_diff);

        // 3. Advance head forward, record immutable trail point, and sample every segment
        //    at exact arc length behind the head (zero chord-shrinkage, zero tail freezing).
        let step_dist = self.speed * dt;
        let new_hx = self.seg_x[0] + self.heading.cos() * step_dist;
        let new_hy = self.seg_y[0] + self.heading.sin() * step_dist;

        let last_dist = *self.trail_dist.last().unwrap_or(&0.0);
        let head_dist = last_dist + step_dist;
        self.trail_x.push(new_hx);
        self.trail_y.push(new_hy);
        self.trail_dist.push(head_dist);

        let n = self.seg_x.len();
        let spacing = cfg.segment_spacing;
        self.seg_x[0] = new_hx;
        self.seg_y[0] = new_hy;

        let mut j = self.trail_dist.len() - 1;
        for k in 1..n {
            let target_d = head_dist - (k as f32) * spacing;
            while j > 0 && self.trail_dist[j - 1] > target_d {
                j -= 1;
            }
            if j == 0 {
                self.seg_x[k] = self.trail_x[0];
                self.seg_y[k] = self.trail_y[0];
            } else {
                let d0 = self.trail_dist[j - 1];
                let d1 = self.trail_dist[j];
                let span = d1 - d0;
                let t = if span > 1e-6 {
                    ((target_d - d0) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                self.seg_x[k] = self.trail_x[j - 1] + (self.trail_x[j] - self.trail_x[j - 1]) * t;
                self.seg_y[k] = self.trail_y[j - 1] + (self.trail_y[j] - self.trail_y[j - 1]) * t;
            }
        }

        // Trim ancient trail points well past the tail (amortized O(1) memory bound).
        if j > 64 {
            let drop_count = j - 16;
            self.trail_x.drain(0..drop_count);
            self.trail_y.drain(0..drop_count);
            self.trail_dist.drain(0..drop_count);
        }

        // 5. Update body radius and synchronize segment count to current mass.
        self.sync_size(cfg);

        pellets_to_drop
    }

    /// Synchronizes `radius` and `seg_x`/`seg_y` length to the snake's current `mass`.
    pub fn sync_size(&mut self, cfg: &ArenaConfig) {
        self.radius = Self::compute_radius(self.mass, cfg);
        let target_len = Self::compute_target_segments(self.mass, cfg);

        while self.seg_x.len() < target_len {
            let tx = self.tail_x();
            let ty = self.tail_y();
            self.seg_x.push(tx);
            self.seg_y.push(ty);
        }
        while self.seg_x.len() > target_len {
            self.seg_x.pop();
            self.seg_y.pop();
        }
    }
}

/// Normalizes an angle in radians to `[-PI, PI]`.
#[inline]
pub fn normalize_angle(mut angle: f32) -> f32 {
    angle = (angle + PI).rem_euclid(TAU) - PI;
    angle
}

/// Returns the shortest signed angular difference from `from` to `to` in `[-PI, PI]`.
#[inline]
pub fn shortest_angle_diff(from: f32, to: f32) -> f32 {
    normalize_angle(to - from)
}
