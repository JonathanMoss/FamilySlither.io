//! `slither-py`: High-throughput vectorized RL environment with Self-Play rival support
//! and expert demo collection, backed by `slither-core`, `rayon`, and zero-copy `numpy`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use slither_core::{
    decide_heuristic_action, normalize_angle, shortest_angle_diff, ArenaConfig, ControlKind,
    DeathReason, InputAction, SnakeId, World, OBS_DIM,
};

/// Single headless arena instance owned by `NativeSlitherVecEnv`.
struct EnvInstance {
    world: World,
    agent_id: SnakeId,
    rival_ids: Vec<SnakeId>,
    num_rivals: usize,
    prev_mass: f32,
    prev_kills: u32,
    step_count: u32,
    max_steps: u32,
    next_seed: u64,
    arena_cfg: ArenaConfig,
}

struct StepOutcome {
    obs: [f32; OBS_DIM],
    rival_obs: Vec<[f32; OBS_DIM]>,
    reward: f32,
    terminated: bool,
    truncated: bool,
    final_mass: f32,
}

impl EnvInstance {
    fn new(arena_cfg: ArenaConfig, num_rivals: usize, seed: u64, max_steps: u32) -> Self {
        let mut inst = Self {
            world: World::new(arena_cfg.clone(), seed),
            agent_id: 0,
            rival_ids: Vec::with_capacity(num_rivals),
            num_rivals,
            prev_mass: arena_cfg.initial_mass,
            prev_kills: 0,
            step_count: 0,
            max_steps,
            next_seed: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            arena_cfg,
        };
        inst.reset_in_place(Some(seed));
        inst
    }

    fn ensure_rivals(&mut self) {
        for slot in 0..self.num_rivals {
            let alive = slot < self.rival_ids.len()
                && self.world.get_snake(self.rival_ids[slot]).is_some();
            if !alive {
                if let Some(new_id) = self.world.spawn_snake(
                    format!("SelfPlay-{}", slot + 1),
                    ((slot + 3) % 12) as u8,
                    ControlKind::NeuralBot,
                ) {
                    if slot < self.rival_ids.len() {
                        self.rival_ids[slot] = new_id;
                    } else {
                        self.rival_ids.push(new_id);
                    }
                }
            }
        }
    }

    fn observe_rivals(&self) -> Vec<[f32; OBS_DIM]> {
        let mut out = Vec::with_capacity(self.num_rivals);
        for &rid in &self.rival_ids {
            out.push(
                self.world
                    .observe_snake(rid)
                    .map(|o| o.data)
                    .unwrap_or([0.0; OBS_DIM]),
            );
        }
        while out.len() < self.num_rivals {
            out.push([0.0; OBS_DIM]);
        }
        out
    }

    fn reset_in_place(&mut self, seed_override: Option<u64>) -> ([f32; OBS_DIM], Vec<[f32; OBS_DIM]>) {
        let seed = match seed_override {
            Some(s) => {
                self.next_seed = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                s
            }
            None => {
                let s = self.next_seed;
                self.next_seed = self.next_seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
                s
            }
        };

        self.world = World::new(self.arena_cfg.clone(), seed);
        self.agent_id = self
            .world
            .spawn_snake("RL-Agent", 0, ControlKind::NeuralBot)
            .expect("RL agent spawn must succeed when max_players > min_bots + num_rivals");
        self.rival_ids.clear();
        self.ensure_rivals();
        self.world.rebuild_spatial_grids();

        self.prev_mass = self.arena_cfg.initial_mass;
        self.prev_kills = 0;
        self.step_count = 0;

        let obs = self
            .world
            .observe_snake(self.agent_id)
            .map(|o| o.data)
            .unwrap_or([0.0; OBS_DIM]);
        let r_obs = self.observe_rivals();
        (obs, r_obs)
    }

    /// Executes one RL step for the learner (and optional self-play rivals).
    fn step(&mut self, steer_raw: f32, boost_logit: f32, rival_acts: &[(f32, f32)]) -> StepOutcome {
        let steer_norm = steer_raw.clamp(-1.0, 1.0);
        let boost = boost_logit > 0.0;

        if let Some(snake) = self.world.get_snake(self.agent_id) {
            let target_angle = normalize_angle(snake.heading + steer_norm * 0.18);
            self.world
                .set_input(self.agent_id, InputAction::new(target_angle, boost));
        }

        for (&rid, &(r_steer, r_boost)) in self.rival_ids.iter().zip(rival_acts.iter()) {
            if let Some(rs) = self.world.get_snake(rid) {
                let target_angle = normalize_angle(rs.heading + r_steer.clamp(-1.0, 1.0) * 0.18);
                self.world
                    .set_input(rid, InputAction::new(target_angle, r_boost > 0.0));
            }
        }

        let events = self.world.tick();
        self.step_count += 1;

        let died = events.deaths.iter().any(|d| d.victim_id == self.agent_id)
            || self.world.get_snake(self.agent_id).is_none();

        if died {
            let final_mass = events
                .deaths
                .iter()
                .find(|d| d.victim_id == self.agent_id)
                .map(|d| d.final_mass)
                .unwrap_or(self.prev_mass);
            // Mass-scaled death penalty: eliminates kamikaze dives into enemy bodies
            // for freshly dropped pellets and makes protecting a big lead essential.
            let death_penalty = -(25.0 + 0.15 * final_mass);
            let (obs, rival_obs) = self.reset_in_place(None);
            return StepOutcome {
                obs,
                rival_obs,
                reward: death_penalty,
                terminated: true,
                truncated: false,
                final_mass,
            };
        }

        // Respawn any self-play rivals that died this tick so opponent pressure stays constant.
        if self.num_rivals > 0 && !events.deaths.is_empty() {
            self.ensure_rivals();
            self.world.rebuild_spatial_grids();
        }

        let (mass, kills, big_pellet_score, rank) = {
            let idx = self
                .world
                .snakes
                .iter()
                .position(|s| s.id == self.agent_id)
                .unwrap();
            let s = &self.world.snakes[idx];
            let (rank, _) = self.world.compute_rank(idx);
            (s.mass, s.kills, s.eaten_big_pellet_score, rank)
        };

        let mass_delta = mass - self.prev_mass;
        let kills_delta = kills.saturating_sub(self.prev_kills);
        self.prev_mass = mass;
        self.prev_kills = kills;

        // 1. Non-self food (`value^1.4`) minus natural boost mass loss.
        let food_reward = big_pellet_score * 0.12;
        let drain_cost = if mass_delta < 0.0 {
            mass_delta * 0.10
        } else {
            0.0
        };

        // 2. Opponent killed by colliding with any part of our snake.
        let mut kill_reward = 0.0f32;
        for death in &events.deaths {
            if let DeathReason::SnakeCollision { killer_id } = death.reason {
                if killer_id == self.agent_id && death.victim_id != self.agent_id {
                    let mass_bounty = (death.final_mass * 0.25).min(60.0);
                    kill_reward += 25.0 + mass_bounty;
                }
            }
        }
        if kill_reward == 0.0 && kills_delta > 0 {
            kill_reward = (kills_delta as f32) * 25.0;
        }

        // 3. Top-3 leaderboard holding reward (once above starting mass).
        let rank_reward = if mass > self.arena_cfg.initial_mass + 5.0 {
            match rank {
                0 => 0.05,
                1 => 0.03,
                2 => 0.015,
                _ => 0.0,
            }
        } else {
            0.0
        };

        let truncated = self.step_count >= self.max_steps;

        // 4. Full-match no-death completion bonus (extra for finishing Top 3).
        let survival_bonus = if truncated {
            match rank {
                0 => 80.0,
                1 => 55.0,
                2 => 35.0,
                _ => 20.0,
            }
        } else {
            0.0
        };

        let reward = food_reward + drain_cost + kill_reward + rank_reward + survival_bonus;

        let (obs, rival_obs) = if truncated {
            self.reset_in_place(None)
        } else {
            let o = self
                .world
                .observe_snake(self.agent_id)
                .map(|o| o.data)
                .unwrap_or([0.0; OBS_DIM]);
            (o, self.observe_rivals())
        };

        StepOutcome {
            obs,
            rival_obs,
            reward,
            terminated: false,
            truncated,
            final_mass: mass,
        }
    }
}

/// Vectorized parallel headless Slither.io environment exposed to Python via PyO3.
#[pyclass]
pub struct NativeSlitherVecEnv {
    envs: Vec<EnvInstance>,
    num_rivals: usize,
}

#[pymethods]
impl NativeSlitherVecEnv {
    /// Creates `num_envs` parallel headless arenas (optionally with `num_rivals` self-play slots each).
    #[new]
    #[pyo3(signature = (num_envs=16, seed=42, max_steps=9000, arena_radius=2000.0, min_bots=3, target_pellets=220, num_rivals=0))]
    fn new(
        num_envs: usize,
        seed: u64,
        max_steps: u32,
        arena_radius: f32,
        min_bots: usize,
        target_pellets: usize,
        num_rivals: usize,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let cfg = ArenaConfig {
            arena_radius,
            min_bots,
            max_players: min_bots + num_rivals + 1,
            target_ambient_pellets: target_pellets,
            max_ambient_pellets: (target_pellets * 17 / 10).max(target_pellets + 80),
            ambient_pellet_spawn_per_sec: 8.0,
            ..ArenaConfig::default()
        };

        let envs = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let env_seed = seed.wrapping_add((i as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
                EnvInstance::new(cfg.clone(), num_rivals, env_seed, max_steps)
            })
            .collect();

        Ok(Self { envs, num_rivals })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[getter]
    fn num_rivals(&self) -> usize {
        self.num_rivals
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        OBS_DIM
    }

    /// Resets all parallel environments and returns an `f32` NumPy array of shape `(num_envs, OBS_DIM)`.
    #[pyo3(signature = (seed=None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let num_envs = self.envs.len();
        let flat_obs: Vec<f32> = py.allow_threads(|| {
            let per_env: Vec<[f32; OBS_DIM]> = self
                .envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let s = seed.map(|base| {
                        base.wrapping_add((i as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
                    });
                    env.reset_in_place(s).0
                })
                .collect();
            let mut out = Vec::with_capacity(num_envs * OBS_DIM);
            for arr in per_env {
                out.extend_from_slice(&arr);
            }
            out
        });

        let arr = PyArray1::from_vec(py, flat_obs).reshape([num_envs, OBS_DIM])?;
        Ok(arr)
    }

    /// Resets all parallel environments and returns `(learner_obs, rival_obs)` with shapes
    /// `(num_envs, OBS_DIM)` and `(num_envs, num_rivals, OBS_DIM)`.
    #[pyo3(signature = (seed=None))]
    fn reset_selfplay<'py>(
        &mut self,
        py: Python<'py>,
        seed: Option<u64>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray3<f32>>)> {
        let num_envs = self.envs.len();
        let num_rivals = self.num_rivals;
        let (flat_obs, flat_rival) = py.allow_threads(|| {
            let per_env: Vec<([f32; OBS_DIM], Vec<[f32; OBS_DIM]>)> = self
                .envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let s = seed.map(|base| {
                        base.wrapping_add((i as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
                    });
                    env.reset_in_place(s)
                })
                .collect();
            let mut out_l = Vec::with_capacity(num_envs * OBS_DIM);
            let mut out_r = Vec::with_capacity(num_envs * num_rivals * OBS_DIM);
            for (lo, ros) in per_env {
                out_l.extend_from_slice(&lo);
                for ro in ros {
                    out_r.extend_from_slice(&ro);
                }
            }
            (out_l, out_r)
        });

        let l_arr = PyArray1::from_vec(py, flat_obs).reshape([num_envs, OBS_DIM])?;
        let r_arr = PyArray1::from_vec(py, flat_rival).reshape([num_envs, num_rivals, OBS_DIM])?;
        Ok((l_arr, r_arr))
    }

    /// Steps all environments in parallel (standard non-self-play interface).
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<f32>>,
    )> {
        let shape = actions.shape();
        let num_envs = self.envs.len();
        if shape.len() != 2 || shape[0] != num_envs || shape[1] != 2 {
            return Err(PyValueError::new_err(format!(
                "expected actions shape ({num_envs}, 2), got {shape:?}"
            )));
        }

        let act_slice = actions.as_slice().map_err(|_| {
            PyValueError::new_err("actions array must be contiguous C-order float32")
        })?;
        let pairs: Vec<(f32, f32)> = (0..num_envs)
            .map(|i| (act_slice[i * 2], act_slice[i * 2 + 1]))
            .collect();

        let (flat_obs, rewards, terminated, truncated, masses) = py.allow_threads(|| {
            let outcomes: Vec<StepOutcome> = self
                .envs
                .par_iter_mut()
                .zip(pairs.par_iter())
                .map(|(env, &(steer, boost))| env.step(steer, boost, &[]))
                .collect();

            let mut flat_obs = Vec::with_capacity(num_envs * OBS_DIM);
            let mut rewards = Vec::with_capacity(num_envs);
            let mut terminated = Vec::with_capacity(num_envs);
            let mut truncated = Vec::with_capacity(num_envs);
            let mut masses = Vec::with_capacity(num_envs);

            for o in outcomes {
                flat_obs.extend_from_slice(&o.obs);
                rewards.push(o.reward);
                terminated.push(o.terminated);
                truncated.push(o.truncated);
                masses.push(o.final_mass);
            }
            (flat_obs, rewards, terminated, truncated, masses)
        });

        let obs_arr = PyArray1::from_vec(py, flat_obs).reshape([num_envs, OBS_DIM])?;
        Ok((
            obs_arr,
            rewards.into_pyarray(py),
            terminated.into_pyarray(py),
            truncated.into_pyarray(py),
            masses.into_pyarray(py),
        ))
    }

    /// Steps all environments in parallel with both learner actions `(num_envs, 2)` and
    /// self-play rival actions `(num_envs, num_rivals, 2)`.
    fn step_selfplay<'py>(
        &mut self,
        py: Python<'py>,
        learner_actions: PyReadonlyArray2<'py, f32>,
        rival_actions: PyReadonlyArray3<'py, f32>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<f32>>,
    )> {
        let num_envs = self.envs.len();
        let num_rivals = self.num_rivals;
        let l_shape = learner_actions.shape();
        let r_shape = rival_actions.shape();
        if l_shape != [num_envs, 2] {
            return Err(PyValueError::new_err(format!(
                "expected learner_actions shape ({num_envs}, 2), got {l_shape:?}"
            )));
        }
        if r_shape != [num_envs, num_rivals, 2] {
            return Err(PyValueError::new_err(format!(
                "expected rival_actions shape ({num_envs}, {num_rivals}, 2), got {r_shape:?}"
            )));
        }

        let l_slice = learner_actions.as_slice().map_err(|_| {
            PyValueError::new_err("learner_actions must be contiguous C-order float32")
        })?;
        let r_slice = rival_actions.as_slice().map_err(|_| {
            PyValueError::new_err("rival_actions must be contiguous C-order float32")
        })?;

        let l_pairs: Vec<(f32, f32)> = (0..num_envs)
            .map(|i| (l_slice[i * 2], l_slice[i * 2 + 1]))
            .collect();
        let r_pairs: Vec<Vec<(f32, f32)>> = (0..num_envs)
            .map(|i| {
                let base = i * num_rivals * 2;
                (0..num_rivals)
                    .map(|j| (r_slice[base + j * 2], r_slice[base + j * 2 + 1]))
                    .collect()
            })
            .collect();

        let (flat_obs, flat_rival, rewards, terminated, truncated, masses) = py.allow_threads(|| {
            let outcomes: Vec<StepOutcome> = self
                .envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| env.step(l_pairs[i].0, l_pairs[i].1, &r_pairs[i]))
                .collect();

            let mut flat_obs = Vec::with_capacity(num_envs * OBS_DIM);
            let mut flat_rival = Vec::with_capacity(num_envs * num_rivals * OBS_DIM);
            let mut rewards = Vec::with_capacity(num_envs);
            let mut terminated = Vec::with_capacity(num_envs);
            let mut truncated = Vec::with_capacity(num_envs);
            let mut masses = Vec::with_capacity(num_envs);

            for o in outcomes {
                flat_obs.extend_from_slice(&o.obs);
                for ro in o.rival_obs {
                    flat_rival.extend_from_slice(&ro);
                }
                rewards.push(o.reward);
                terminated.push(o.terminated);
                truncated.push(o.truncated);
                masses.push(o.final_mass);
            }
            (flat_obs, flat_rival, rewards, terminated, truncated, masses)
        });

        let l_arr = PyArray1::from_vec(py, flat_obs).reshape([num_envs, OBS_DIM])?;
        let r_arr = PyArray1::from_vec(py, flat_rival).reshape([num_envs, num_rivals, OBS_DIM])?;
        Ok((
            l_arr,
            r_arr,
            rewards.into_pyarray(py),
            terminated.into_pyarray(py),
            truncated.into_pyarray(py),
            masses.into_pyarray(py),
        ))
    }
}

/// Collects `num_samples` expert `(obs, [steer_norm, boost_01])` pairs from built-in heuristic
/// bots running across parallel headless arenas for fast Behavior Cloning warm-start.
#[pyfunction]
#[pyo3(signature = (num_samples=200000, num_worlds=16, seed=42))]
fn collect_heuristic_demos<'py>(
    py: Python<'py>,
    num_samples: usize,
    num_worlds: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let num_worlds = num_worlds.max(1);
    let per_world = (num_samples + num_worlds - 1) / num_worlds;

    let (flat_obs, flat_act, total) = py.allow_threads(|| {
        let chunks: Vec<(Vec<f32>, Vec<f32>)> = (0..num_worlds)
            .into_par_iter()
            .map(|w_idx| {
                let cfg = ArenaConfig {
                    arena_radius: 1200.0,
                    min_bots: 10,
                    max_players: 12,
                    target_ambient_pellets: 150,
                    ambient_pellet_spawn_per_sec: 10.0,
                    ..ArenaConfig::default()
                };
                let w_seed = seed.wrapping_add((w_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                let mut world = World::new(cfg, w_seed);

                let mut obs_buf = Vec::with_capacity(per_world * OBS_DIM);
                let mut act_buf = Vec::with_capacity(per_world * 2);
                let mut collected = 0usize;

                while collected < per_world {
                    for snake in &world.snakes {
                        if collected >= per_world {
                            break;
                        }
                        if !snake.alive {
                            continue;
                        }
                        if let Some(obs) = world.observe_snake(snake.id) {
                            let act = decide_heuristic_action(snake, &obs, &world.config, world.tick);
                            let rel = shortest_angle_diff(snake.heading, act.target_angle);
                            let steer_norm = (rel / 0.18).clamp(-1.0, 1.0);
                            let boost_target = if act.boost { 1.0f32 } else { 0.0f32 };

                            obs_buf.extend_from_slice(&obs.data);
                            act_buf.push(steer_norm);
                            act_buf.push(boost_target);
                            collected += 1;
                        }
                    }
                    world.tick();
                }
                (obs_buf, act_buf)
            })
            .collect();

        let mut all_obs = Vec::with_capacity(num_samples * OBS_DIM);
        let mut all_act = Vec::with_capacity(num_samples * 2);
        let mut count = 0usize;
        for (ob, ac) in chunks {
            let n = ac.len() / 2;
            let take = n.min(num_samples.saturating_sub(count));
            if take == 0 {
                break;
            }
            all_obs.extend_from_slice(&ob[..take * OBS_DIM]);
            all_act.extend_from_slice(&ac[..take * 2]);
            count += take;
        }
        (all_obs, all_act, count)
    });

    let obs_arr = PyArray1::from_vec(py, flat_obs).reshape([total, OBS_DIM])?;
    let act_arr = PyArray1::from_vec(py, flat_act).reshape([total, 2])?;
    Ok((obs_arr, act_arr))
}

/// Python module `slither_py` exposing `NativeSlitherVecEnv`, `collect_heuristic_demos`, and `OBS_DIM`.
#[pymodule]
fn slither_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("OBS_DIM", OBS_DIM)?;
    m.add_class::<NativeSlitherVecEnv>()?;
    m.add_function(wrap_pyfunction!(collect_heuristic_demos, m)?)?;
    Ok(())
}
