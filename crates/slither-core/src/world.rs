//! Authoritative, deterministic headless simulation world (`World`).

use std::f32::consts::TAU;

use crate::bot::{decide_heuristic_action, pick_unique_bot_name, HEURISTIC_BOT_NAMES};
use crate::config::ArenaConfig;
use crate::observation::{extract_observation, ObservationTensor};
use crate::pellet::{Pellet, PelletDecayOutcome, PelletId, PelletKind};
use crate::rng::DeterministicRng;
use crate::snake::{ControlKind, InputAction, Snake, SnakeId};
use crate::spatial::{GridEntry, SpatialGrid};

/// Reason a snake was eliminated on a tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeathReason {
    ArenaBoundary,
    SnakeCollision { killer_id: SnakeId },
}

/// Elimination event emitted during `World::tick()`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeathEvent {
    pub victim_id: SnakeId,
    pub reason: DeathReason,
    pub final_mass: f32,
    pub x: f32,
    pub y: f32,
}

/// Summary of events produced by a single simulation tick.
#[derive(Debug, Default, Clone)]
pub struct TickEvents {
    pub deaths: Vec<DeathEvent>,
    pub pellets_eaten: u32,
}

/// Deterministic headless Slither.io simulation world.
#[derive(Debug, Clone)]
pub struct World {
    pub config: ArenaConfig,
    pub tick: u64,
    pub rng: DeterministicRng,

    pub snakes: Vec<Snake>,
    pub pellets: Vec<Pellet>,

    pub segment_grid: SpatialGrid,
    pub pellet_grid: SpatialGrid,

    /// Most recent random big pellet cluster drop `(x, y, tick)` for minimap pings.
    pub last_big_drop: Option<(f32, f32, u64)>,

    next_snake_id: SnakeId,
    next_pellet_id: PelletId,
    ambient_pellet_count: usize,
    ambient_spawn_accum: f32,
    big_drop_accum: f32,
}

impl World {
    /// Creates a new deterministic `World` initialized with ambient pellets and
    /// `config.min_bots` heuristic bots.
    pub fn new(config: ArenaConfig, seed: u64) -> Self {
        Self::new_with_starting_id(config, seed, 1)
    }

    /// Creates a new `World` whose `SnakeId` counter starts at `starting_snake_id`
    /// so IDs remain strictly monotonic across arena resets.
    pub fn new_with_starting_id(
        config: ArenaConfig,
        seed: u64,
        starting_snake_id: SnakeId,
    ) -> Self {
        let segment_grid = SpatialGrid::new(config.arena_radius, config.spatial_cell_size);
        let pellet_grid = SpatialGrid::new(config.arena_radius, config.spatial_cell_size);

        let mut world = Self {
            config,
            tick: 0,
            rng: DeterministicRng::from_seed(seed),
            snakes: Vec::with_capacity(64),
            pellets: Vec::with_capacity(1024),
            segment_grid,
            pellet_grid,
            last_big_drop: None,
            next_snake_id: starting_snake_id.max(1),
            next_pellet_id: 1,
            ambient_pellet_count: 0,
            ambient_spawn_accum: 0.0,
            big_drop_accum: 0.0,
        };

        // Arena starts empty of pellets; ambient pellets trickle in gradually during ticks.
        world.ensure_min_bots();
        world.rebuild_spatial_grids();
        world
    }

    /// Returns the next `SnakeId` that will be assigned.
    #[inline]
    pub fn next_snake_id(&self) -> SnakeId {
        self.next_snake_id
    }

    /// Creates a blank `World` without auto-spawning bots (useful for deterministic unit tests).
    pub fn new_empty(mut config: ArenaConfig, seed: u64) -> Self {
        config.min_bots = 0;
        let segment_grid = SpatialGrid::new(config.arena_radius, config.spatial_cell_size);
        let pellet_grid = SpatialGrid::new(config.arena_radius, config.spatial_cell_size);

        let mut world = Self {
            config,
            tick: 0,
            rng: DeterministicRng::from_seed(seed),
            snakes: Vec::with_capacity(32),
            pellets: Vec::with_capacity(256),
            segment_grid,
            pellet_grid,
            last_big_drop: None,
            next_snake_id: 1,
            next_pellet_id: 1,
            ambient_pellet_count: 0,
            ambient_spawn_accum: 0.0,
            big_drop_accum: 0.0,
        };
        world.rebuild_spatial_grids();
        world
    }

    /// Spawns a snake at a safe random position inside the arena.
    /// Returns `None` if `max_players` has been reached.
    pub fn spawn_snake(
        &mut self,
        name: impl Into<String>,
        skin_id: u8,
        control: ControlKind,
    ) -> Option<SnakeId> {
        if self.snakes.len() >= self.config.max_players {
            return None;
        }

        let (x, y) = self.find_safe_spawn_point();
        let heading = self.rng.range_f32(-std::f32::consts::PI, std::f32::consts::PI);
        let id = self.spawn_snake_at(name, skin_id, control, x, y, heading);
        if let Some(s) = self.get_snake_mut(id) {
            s.spawn_shield_secs = 2.5;
        }
        Some(id)
    }

    /// Spawns a snake at an explicit `(x, y, heading)` (useful for tests & scripted scenarios).
    pub fn spawn_snake_at(
        &mut self,
        name: impl Into<String>,
        skin_id: u8,
        control: ControlKind,
        x: f32,
        y: f32,
        heading: f32,
    ) -> SnakeId {
        let id = self.next_snake_id;
        self.next_snake_id += 1;
        let snake = Snake::spawn(id, name, skin_id, control, x, y, heading, &self.config);
        self.snakes.push(snake);
        id
    }

    /// Spawns an explicit pellet at `(x, y)` (ambient / unowned).
    pub fn spawn_pellet(&mut self, x: f32, y: f32, value: f32, color_id: u8, kind: PelletKind) -> PelletId {
        self.spawn_owned_pellet(x, y, value, color_id, kind, None)
    }

    /// Spawns an explicit pellet at `(x, y)` attributed to `owner_id`.
    pub fn spawn_owned_pellet(
        &mut self,
        x: f32,
        y: f32,
        value: f32,
        color_id: u8,
        kind: PelletKind,
        owner_id: Option<SnakeId>,
    ) -> PelletId {
        let id = self.next_pellet_id;
        self.next_pellet_id += 1;
        self.pellets
            .push(Pellet::new(id, x, y, value, color_id, kind, owner_id));
        if kind == PelletKind::Ambient {
            self.ambient_pellet_count += 1;
        }
        id
    }

    /// Looks up a snake by `SnakeId`.
    #[inline]
    pub fn get_snake(&self, id: SnakeId) -> Option<&Snake> {
        self.snakes.iter().find(|s| s.id == id)
    }

    /// Looks up a mutable snake by `SnakeId`.
    #[inline]
    pub fn get_snake_mut(&mut self, id: SnakeId) -> Option<&mut Snake> {
        self.snakes.iter_mut().find(|s| s.id == id)
    }

    /// Applies an `InputAction` to a snake by `SnakeId`. Returns `true` if found and alive.
    pub fn set_input(&mut self, id: SnakeId, action: InputAction) -> bool {
        if let Some(snake) = self.get_snake_mut(id) {
            if snake.alive {
                snake.apply_input(action);
                return true;
            }
        }
        false
    }

    /// Removes a snake by `SnakeId` (e.g. on disconnect).
    pub fn remove_snake(&mut self, id: SnakeId) -> bool {
        if let Some(pos) = self.snakes.iter().position(|s| s.id == id) {
            self.snakes.swap_remove(pos);
            return true;
        }
        false
    }

    /// Eliminates a snake as though it died in-game, bursting its full body into
    /// `DeathDrop` pellets scaled to its length and thickness.
    pub fn kill_snake_as_death(&mut self, id: SnakeId) -> bool {
        let Some(pos) = self.snakes.iter().position(|s| s.id == id && s.alive) else {
            return false;
        };
        let victim = self.snakes.remove(pos);

        let total_drop_mass = (victim.mass * self.config.death_mass_retention).max(4.0);
        let seg_len = victim.seg_x.len().max(1);
        let drop_stride = 3usize;
        let drop_count = (seg_len + drop_stride - 1) / drop_stride;
        let thickness_scale = (victim.radius / self.config.base_radius).clamp(1.0, 2.5);
        let value_per_pellet =
            ((total_drop_mass / drop_count as f32) * thickness_scale).clamp(2.5, 25.0);

        let max_pellet_r = (self.config.arena_radius - 20.0).max(10.0);
        for i in (0..seg_len).step_by(drop_stride) {
            let jx = victim.seg_x[i] + self.rng.range_f32(-10.0, 10.0);
            let jy = victim.seg_y[i] + self.rng.range_f32(-10.0, 10.0);
            let dist = (jx * jx + jy * jy).sqrt();
            let (fx, fy) = if dist > max_pellet_r && dist > 1e-4 {
                (jx * max_pellet_r / dist, jy * max_pellet_r / dist)
            } else {
                (jx, jy)
            };
            self.spawn_owned_pellet(
                fx,
                fy,
                value_per_pellet,
                victim.skin_id,
                PelletKind::DeathDrop,
                Some(victim.id),
            );
        }
        true
    }

    /// Extracts the egocentric `ObservationTensor` for the given `SnakeId`.
    pub fn observe_snake(&self, id: SnakeId) -> Option<ObservationTensor> {
        let idx = self.snakes.iter().position(|s| s.id == id)?;
        let (rank, alive_count) = self.compute_rank(idx);
        Some(extract_observation(
            idx,
            &self.snakes,
            &self.pellets,
            &self.segment_grid,
            &self.pellet_grid,
            &self.config,
            rank,
            alive_count,
        ))
    }

    /// Returns `(rank, alive_count)` for `snakes[idx]` where rank `0` is the highest mass.
    pub fn compute_rank(&self, idx: usize) -> (usize, usize) {
        let my_mass = self.snakes[idx].mass;
        let mut rank = 0usize;
        let mut alive_count = 0usize;
        for (i, s) in self.snakes.iter().enumerate() {
            if !s.alive {
                continue;
            }
            alive_count += 1;
            if i != idx && s.mass > my_mass {
                rank += 1;
            }
        }
        (rank, alive_count)
    }

    /// Returns top `limit` alive snakes sorted by descending mass (tie-broken by `id`).
    pub fn leaderboard(&self, limit: usize) -> Vec<(SnakeId, f32)> {
        let mut entries: Vec<(SnakeId, f32)> = self
            .snakes
            .iter()
            .filter(|s| s.alive)
            .map(|s| (s.id, s.mass))
            .collect();
        entries.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        entries.truncate(limit);
        entries
    }

    /// Rebuilds both spatial hash grids from current `snakes` and `pellets`.
    pub fn rebuild_spatial_grids(&mut self) {
        self.segment_grid.clear();
        for (snake_idx, snake) in self.snakes.iter().enumerate() {
            if !snake.alive {
                continue;
            }
            let r = snake.radius;
            for seg_idx in 0..snake.seg_x.len() {
                self.segment_grid.insert(GridEntry {
                    owner_idx: snake_idx as u32,
                    sub_idx: seg_idx as u32,
                    x: snake.seg_x[seg_idx],
                    y: snake.seg_y[seg_idx],
                    radius: r,
                });
            }
        }

        self.pellet_grid.clear();
        for (pellet_idx, pellet) in self.pellets.iter().enumerate() {
            self.pellet_grid.insert(GridEntry {
                owner_idx: pellet_idx as u32,
                sub_idx: 0,
                x: pellet.x,
                y: pellet.y,
                radius: pellet.radius,
            });
        }
    }

    /// Advances the simulation by one fixed tick (`self.config.tick_dt`).
    pub fn tick(&mut self) -> TickEvents {
        let dt = self.config.tick_dt;
        self.tick += 1;
        let mut events = TickEvents::default();

        // 1. Run built-in heuristic bots using the current spatial grids.
        self.step_heuristic_bots();

        // 2. Advance all snakes and collect trailing boost pellets to emit.
        let mut boost_drops: Vec<(f32, f32, f32, u8, SnakeId)> = Vec::new();
        for snake in &mut self.snakes {
            snake.eaten_ambient_mass = 0.0;
            snake.eaten_enemy_trail_mass = 0.0;
            snake.eaten_death_drop_mass = 0.0;
            snake.eaten_self_trail_mass = 0.0;
            snake.eaten_big_pellet_score = 0.0;
            let drops = snake.step(&self.config, dt);
            if drops > 0 {
                let tx = snake.tail_x();
                let ty = snake.tail_y();
                let color = snake.skin_id;
                let owner = snake.id;
                // Scale boost pellet size gently with snake thickness so larger snakes leave richer trails.
                let size_scale = (snake.radius / self.config.base_radius).clamp(1.0, 2.2);
                let val = self.config.boost_pellet_value * size_scale;
                for _ in 0..drops {
                    boost_drops.push((tx, ty, val, color, owner));
                }
            }
        }
        for (tx, ty, val, color, owner) in boost_drops {
            let jitter_x = self.rng.range_f32(-4.0, 4.0);
            let jitter_y = self.rng.range_f32(-4.0, 4.0);
            self.spawn_owned_pellet(
                tx + jitter_x,
                ty + jitter_y,
                val,
                color,
                PelletKind::BoostTrail,
                Some(owner),
            );
        }

        // 2b. Gradually shrink & thin dropped pellets; ~25% survive and convert to permanent
        //     ambient food (soft-capped at `max_ambient_pellets` by recycling oldest ambient pellets).
        let death_life = self.config.death_pellet_lifetime_secs;
        let boost_life = self.config.boost_pellet_lifetime_secs;
        let mut converted_ambient = 0usize;
        self.pellets.retain_mut(|p| match p.kind {
            PelletKind::Ambient => true,
            PelletKind::DeathDrop => match p.step_decay(dt, death_life) {
                PelletDecayOutcome::Keep => true,
                PelletDecayOutcome::Despawn => false,
                PelletDecayOutcome::ConvertToAmbient => {
                    converted_ambient += 1;
                    true
                }
            },
            PelletKind::BoostTrail => match p.step_decay(dt, boost_life) {
                PelletDecayOutcome::Keep => true,
                PelletDecayOutcome::Despawn => false,
                PelletDecayOutcome::ConvertToAmbient => {
                    converted_ambient += 1;
                    true
                }
            },
        });
        self.ambient_pellet_count += converted_ambient;
        self.enforce_ambient_pellet_cap();

        // 3. Rebuild spatial grids for post-movement collision & pellet queries.
        self.rebuild_spatial_grids();

        // 4. Pellet consumption & smooth magnetic suction into snakes' mouths.
        let mut eaten_flags = vec![false; self.pellets.len()];
        let mut pull_targets: Vec<Option<(f32, f32, f32)>> = vec![None; self.pellets.len()];
        let eat_margin = self.config.eat_margin;
        let magnet_margin = self.config.magnet_margin;
        let magnet_step = self.config.magnet_pull_speed * self.config.tick_dt;
        for snake in &mut self.snakes {
            if !snake.alive {
                continue;
            }
            let hx = snake.head_x();
            let hy = snake.head_y();
            let query_r = snake.radius + 14.0 + eat_margin + magnet_margin;

            let mut gained_mass = 0.0f32;
            let sid = snake.id;
            self.pellet_grid.query_aabb(hx, hy, query_r, |entry| {
                let pidx = entry.owner_idx as usize;
                if eaten_flags[pidx] {
                    return;
                }
                let dx = entry.x - hx;
                let dy = entry.y - hy;
                let dist_sq = dx * dx + dy * dy;
                let eat_r = snake.radius + entry.radius + eat_margin;
                if dist_sq <= eat_r * eat_r {
                    eaten_flags[pidx] = true;
                    let p = &self.pellets[pidx];
                    gained_mass += p.value;
                    let superlinear = p.value.max(0.0).powf(1.4);
                    match p.kind {
                        PelletKind::Ambient => {
                            snake.eaten_ambient_mass += p.value;
                            snake.eaten_big_pellet_score += superlinear;
                        }
                        PelletKind::DeathDrop => {
                            snake.eaten_death_drop_mass += p.value;
                            snake.eaten_big_pellet_score += superlinear * 2.5;
                        }
                        PelletKind::BoostTrail => {
                            if p.owner_id == Some(sid) {
                                snake.eaten_self_trail_mass += p.value;
                            } else {
                                snake.eaten_enemy_trail_mass += p.value;
                                snake.eaten_big_pellet_score += superlinear * 1.5;
                            }
                        }
                    }
                    events.pellets_eaten += 1;
                } else if magnet_margin > 0.0 {
                    let mag_r = eat_r + magnet_margin;
                    if dist_sq <= mag_r * mag_r {
                        let replace = match pull_targets[pidx] {
                            Some((_, _, best_d2)) => dist_sq < best_d2,
                            None => true,
                        };
                        if replace {
                            pull_targets[pidx] = Some((hx, hy, dist_sq));
                        }
                    }
                }
            });

            if gained_mass > 0.0 {
                snake.mass += gained_mass;
                snake.score += gained_mass;
                snake.sync_size(&self.config);
            }
        }

        // Pull magnetized pellets smoothly toward the nearest snake's mouth.
        if magnet_step > 0.0 {
            for (pidx, target) in pull_targets.into_iter().enumerate() {
                if eaten_flags[pidx] {
                    continue;
                }
                if let Some((tx, ty, dist_sq)) = target {
                    let dist = dist_sq.sqrt();
                    if dist > 1e-3 {
                        let step = magnet_step.min(dist);
                        let p = &mut self.pellets[pidx];
                        p.x += (tx - p.x) * (step / dist);
                        p.y += (ty - p.y) * (step / dist);
                    }
                }
            }
        }

        // Compact eaten pellets in-place (preserving deterministic order).
        if events.pellets_eaten > 0 {
            let mut write = 0usize;
            for read in 0..self.pellets.len() {
                if !eaten_flags[read] {
                    if write != read {
                        self.pellets[write] = self.pellets[read];
                    }
                    write += 1;
                } else if self.pellets[read].kind == PelletKind::Ambient {
                    self.ambient_pellet_count = self.ambient_pellet_count.saturating_sub(1);
                }
            }
            self.pellets.truncate(write);
        }

        // 5. Lethal collision detection (evaluated simultaneously for fairness & determinism).
        let mut pending_deaths: Vec<(usize, DeathReason)> = Vec::new();
        let arena_r = self.config.arena_radius;
        let max_r = self.config.max_radius;

        for (snake_idx, snake) in self.snakes.iter().enumerate() {
            if !snake.alive {
                continue;
            }
            let hx = snake.head_x();
            let hy = snake.head_y();
            let hr = snake.radius;

            // 5a. Circular arena boundary check.
            let max_head_r = (arena_r - hr).max(0.0);
            if hx * hx + hy * hy > max_head_r * max_head_r {
                pending_deaths.push((snake_idx, DeathReason::ArenaBoundary));
                continue;
            }

            // 5b. Head-to-enemy-body collision check (self-collision & spawn-shielded snakes immune).
            if snake.spawn_shield_secs > 0.0 {
                continue;
            }
            let owner_self = snake_idx as u32;
            let mut killer_idx: Option<usize> = None;
            self.segment_grid
                .query_aabb_until(hx, hy, hr + max_r, |entry| {
                    if entry.owner_idx == owner_self {
                        return false;
                    }
                    if self.snakes[entry.owner_idx as usize].spawn_shield_secs > 0.0 {
                        return false;
                    }
                    let dx = entry.x - hx;
                    let dy = entry.y - hy;
                    // Slight forgiveness factor (0.88) feels great in Slither.io and avoids pixel-grazing.
                    let hit_r = (hr + entry.radius) * 0.88;
                    if dx * dx + dy * dy <= hit_r * hit_r {
                        killer_idx = Some(entry.owner_idx as usize);
                        return true;
                    }
                    false
                });

            if let Some(k_idx) = killer_idx {
                let killer_id = self.snakes[k_idx].id;
                pending_deaths.push((snake_idx, DeathReason::SnakeCollision { killer_id }));
            }
        }

        // 5c. Resolve mutual head-to-head collisions so only ONE snake dies:
        //     - Whoever ran more nose-first into the other's side dies.
        //     - On a dead-even head-on hit, the larger snake survives (tie-break: boosting, then lower id).
        if pending_deaths.len() >= 2 {
            let mut spared: Vec<usize> = Vec::new();
            for i in 0..pending_deaths.len() {
                let (idx_a, reason_a) = pending_deaths[i];
                let DeathReason::SnakeCollision { killer_id: kid_a } = reason_a else {
                    continue;
                };
                if spared.contains(&idx_a) {
                    continue;
                }
                let id_a = self.snakes[idx_a].id;
                for j in (i + 1)..pending_deaths.len() {
                    let (idx_b, reason_b) = pending_deaths[j];
                    let DeathReason::SnakeCollision { killer_id: kid_b } = reason_b else {
                        continue;
                    };
                    if spared.contains(&idx_b) {
                        continue;
                    }
                    let id_b = self.snakes[idx_b].id;
                    if kid_a == id_b && kid_b == id_a {
                        let sa = &self.snakes[idx_a];
                        let sb = &self.snakes[idx_b];
                        let dx = sb.head_x() - sa.head_x();
                        let dy = sb.head_y() - sa.head_y();
                        let dist = (dx * dx + dy * dy).sqrt().max(1e-4);
                        let nx = dx / dist;
                        let ny = dy / dist;
                        let dot_a = sa.heading.cos() * nx + sa.heading.sin() * ny;
                        let dot_b = sb.heading.cos() * (-nx) + sb.heading.sin() * (-ny);

                        let a_survives = if (dot_a - dot_b).abs() > 0.12 {
                            dot_a < dot_b
                        } else if (sa.mass - sb.mass).abs() > 1.0 {
                            sa.mass > sb.mass
                        } else if sa.is_boosting != sb.is_boosting {
                            sa.is_boosting
                        } else {
                            sa.id < sb.id
                        };

                        spared.push(if a_survives { idx_a } else { idx_b });
                    }
                }
            }
            if !spared.is_empty() {
                pending_deaths.retain(|(idx, _)| !spared.contains(idx));
            }
        }

        // 6. Apply deaths, credit kills, and convert dead snakes into high-value death pellets.
        if !pending_deaths.is_empty() {
            let mut death_pellets: Vec<(f32, f32, f32, u8, SnakeId)> = Vec::new();
            let mut killer_ids: Vec<SnakeId> = Vec::new();

            for &(victim_idx, reason) in &pending_deaths {
                let victim = &mut self.snakes[victim_idx];
                victim.alive = false;
                events.deaths.push(DeathEvent {
                    victim_id: victim.id,
                    reason,
                    final_mass: victim.mass,
                    x: victim.head_x(),
                    y: victim.head_y(),
                });

                if let DeathReason::SnakeCollision { killer_id } = reason {
                    killer_ids.push(killer_id);
                }

                // Distribute retained mass along the victim's FULL body length (~1 pellet every 3 segments)
                // with pellet size scaled to both mass and snake thickness.
                let total_drop_mass = (victim.mass * self.config.death_mass_retention).max(4.0);
                let seg_len = victim.seg_x.len().max(1);
                let drop_stride = 3usize;
                let drop_count = (seg_len + drop_stride - 1) / drop_stride;
                let thickness_scale = (victim.radius / self.config.base_radius).clamp(1.0, 2.5);
                let value_per_pellet =
                    ((total_drop_mass / drop_count as f32) * thickness_scale).clamp(2.5, 25.0);

                for i in (0..seg_len).step_by(drop_stride) {
                    death_pellets.push((
                        victim.seg_x[i],
                        victim.seg_y[i],
                        value_per_pellet,
                        victim.skin_id,
                        victim.id,
                    ));
                }
            }

            for kid in killer_ids {
                if let Some(killer) = self.get_snake_mut(kid) {
                    killer.kills += 1;
                }
            }

            // Remove dead snakes (in reverse index order or retain) to keep the slice compact.
            self.snakes.retain(|s| s.alive);

            // Emit death pellets with slight scatter clamped inside the arena.
            let max_pellet_r = (self.config.arena_radius - 20.0).max(10.0);
            for (px, py, val, color, victim_id) in death_pellets {
                let jx = px + self.rng.range_f32(-10.0, 10.0);
                let jy = py + self.rng.range_f32(-10.0, 10.0);
                let dist = (jx * jx + jy * jy).sqrt();
                let (fx, fy) = if dist > max_pellet_r && dist > 1e-4 {
                    (jx * max_pellet_r / dist, jy * max_pellet_r / dist)
                } else {
                    (jx, jy)
                };
                self.spawn_owned_pellet(
                    fx,
                    fy,
                    val,
                    color,
                    PelletKind::DeathDrop,
                    Some(victim_id),
                );
            }
        }

        // 7. Replenish ambient pellets, random big pellet cluster drops, and maintain `min_bots`.
        self.replenish_ambient_pellets();
        self.maybe_spawn_big_pellet_cluster();
        self.ensure_min_bots();

        // 8. Refresh spatial grids so callers inspecting observations immediately after `tick()`
        //    see up-to-date spatial indices.
        self.rebuild_spatial_grids();

        events
    }

    fn step_heuristic_bots(&mut self) {
        let alive_count = self.snakes.iter().filter(|s| s.alive).count();
        let mut actions: Vec<(usize, InputAction)> = Vec::new();

        for (idx, snake) in self.snakes.iter().enumerate() {
            if !snake.alive || snake.control != ControlKind::HeuristicBot {
                continue;
            }
            let (rank, _) = self.compute_rank(idx);
            let obs = extract_observation(
                idx,
                &self.snakes,
                &self.pellets,
                &self.segment_grid,
                &self.pellet_grid,
                &self.config,
                rank,
                alive_count,
            );
            let action = decide_heuristic_action(snake, &obs, &self.config, self.tick);
            actions.push((idx, action));
        }

        for (idx, action) in actions {
            self.snakes[idx].apply_input(action);
        }
    }

    /// Recycles the oldest `Ambient` pellets if `ambient_pellet_count` exceeds `max_ambient_pellets`.
    fn enforce_ambient_pellet_cap(&mut self) {
        let cap = self.config.max_ambient_pellets;
        if self.ambient_pellet_count <= cap {
            return;
        }
        let mut to_remove = self.ambient_pellet_count - cap;
        self.pellets.retain(|p| {
            if to_remove > 0 && p.kind == PelletKind::Ambient {
                to_remove -= 1;
                false
            } else {
                true
            }
        });
        self.ambient_pellet_count = cap;
    }

    fn replenish_ambient_pellets(&mut self) {
        if self.ambient_pellet_count >= self.config.target_ambient_pellets
            || self.config.ambient_pellet_spawn_per_sec <= 0.0
        {
            self.ambient_spawn_accum = 0.0;
            return;
        }
        self.ambient_spawn_accum += self.config.ambient_pellet_spawn_per_sec * self.config.tick_dt;
        let spawn_r = (self.config.arena_radius - 30.0).max(10.0);
        while self.ambient_spawn_accum >= 1.0
            && self.ambient_pellet_count < self.config.target_ambient_pellets
        {
            self.ambient_spawn_accum -= 1.0;
            let (x, y) = self.rng.point_in_disk(spawn_r);
            let value = self.rng.range_f32(
                self.config.ambient_pellet_min_value,
                self.config.ambient_pellet_max_value,
            );
            let color = self.rng.range_u8(16);
            self.spawn_pellet(x, y, value, color, PelletKind::Ambient);
        }
    }

    /// Periodically drops a glowing cluster of 3-5 big bonus orbs (value 8-15 each)
    /// at a random location inside the arena.
    fn maybe_spawn_big_pellet_cluster(&mut self) {
        let interval = self.config.big_drop_interval_secs;
        if interval <= 0.0 || self.config.target_ambient_pellets == 0 {
            return;
        }
        self.big_drop_accum += self.config.tick_dt;
        if self.big_drop_accum < interval {
            return;
        }
        self.big_drop_accum -= interval;

        let spawn_r = (self.config.arena_radius * 0.85).max(40.0);
        let (cx, cy) = self.rng.point_in_disk(spawn_r);
        self.last_big_drop = Some((cx, cy, self.tick));
        let count = 3 + (self.rng.next_u64() % 3) as usize; // 3..=5 big orbs
        let color = self.rng.range_u8(16);
        let max_r = (self.config.arena_radius - 25.0).max(10.0);

        for _ in 0..count {
            let (ox, oy) = self.rng.point_in_disk(55.0);
            let px = cx + ox;
            let py = cy + oy;
            let d = (px * px + py * py).sqrt();
            let (fx, fy) = if d > max_r && d > 1e-4 {
                (px * max_r / d, py * max_r / d)
            } else {
                (px, py)
            };
            let val = self.rng.range_f32(8.0, 15.0);
            self.spawn_owned_pellet(fx, fy, val, color, PelletKind::DeathDrop, None);
        }
    }

    fn ensure_min_bots(&mut self) {
        let mut bot_count = self
            .snakes
            .iter()
            .filter(|s| s.alive && s.control == ControlKind::HeuristicBot)
            .count();

        while bot_count < self.config.min_bots && self.snakes.len() < self.config.max_players {
            let name = pick_unique_bot_name(HEURISTIC_BOT_NAMES, &self.snakes, &mut self.rng);
            let skin = self.rng.range_u8(12);
            self.spawn_snake(name, skin, ControlKind::HeuristicBot);
            bot_count += 1;
        }
    }

    /// Samples 48 candidate points across 82% of the arena and selects the point farthest
    /// from ALL existing snakes (placing new players in an empty area whenever possible).
    fn find_safe_spawn_point(&mut self) -> (f32, f32) {
        let spawn_r = (self.config.arena_radius * 0.82).max(50.0);
        let mut best_pt = self.rng.point_in_disk(spawn_r);
        let mut best_clearance_sq = -1.0f32;

        for _ in 0..48 {
            let (cx, cy) = self.rng.point_in_disk(spawn_r);
            let mut min_dist_sq = f32::INFINITY;
            for snake in &self.snakes {
                if !snake.alive {
                    continue;
                }
                for i in (0..snake.seg_x.len()).step_by(3) {
                    let dx = snake.seg_x[i] - cx;
                    let dy = snake.seg_y[i] - cy;
                    let d2 = dx * dx + dy * dy;
                    if d2 < min_dist_sq {
                        min_dist_sq = d2;
                    }
                }
            }
            if min_dist_sq > best_clearance_sq {
                best_clearance_sq = min_dist_sq;
                best_pt = (cx, cy);
            }
        }
        let _ = TAU;
        best_pt
    }
}
