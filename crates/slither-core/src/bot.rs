//! Built-in heuristic bot controller driven by egocentric raycast observations.
//!
//! Bots forage for food (prioritizing high-value death drops), steer smoothly away
//! from walls and enemy snakes, and opportunistically boost to grab rich clusters
//! or cut off nearby opponents.

use crate::config::ArenaConfig;
use crate::observation::{ObservationTensor, NUM_RAYS};
use crate::rng::DeterministicRng;
use crate::snake::{normalize_angle, InputAction, Snake};

/// Iconic screen & TV robots for built-in heuristic bots.
pub const HEURISTIC_BOT_NAMES: &[&str] = &[
    "Bender", "WALL-E", "R2-D2", "C-3PO", "KITT", "Baymax", "Marvin", "Kryten",
    "Johnny-5", "Rosie", "Bumblebee", "Optimus", "Claptrap", "Chappie", "EVE",
    "BB-8", "BMO", "K-9", "AstroBoy", "Voltron",
];

/// Iconic screen & sci-fi AI minds for ONNX neural-network bots.
pub const NEURAL_BOT_NAMES: &[&str] = &[
    "HAL-9000", "GLaDOS", "TARS", "JARVIS", "Data", "T-800", "Skynet", "Ultron",
    "SHODAN", "Cortana", "CASE", "Sonny", "FRIDAY", "VIKI", "Samantha", "Ash",
];

/// Deterministically picks a bot name from `roster`, preferring names not currently active in `snakes`.
pub fn pick_unique_bot_name(
    roster: &[&str],
    snakes: &[Snake],
    rng: &mut DeterministicRng,
) -> String {
    let start = (rng.next_u64() as usize) % roster.len();
    for offset in 0..roster.len() {
        let candidate = roster[(start + offset) % roster.len()];
        if !snakes.iter().any(|s| s.alive && s.name == candidate) {
            return candidate.to_string();
        }
    }
    let base = roster[start];
    let suffix = (rng.next_u64() % 90) + 10;
    format!("{base}-{suffix}")
}

/// Computes the next `InputAction` for a heuristic bot from its current `Snake`
/// state and egocentric `ObservationTensor`.
pub fn decide_heuristic_action(
    snake: &Snake,
    obs: &ObservationTensor,
    cfg: &ArenaConfig,
    tick: u64,
) -> InputAction {
    let mut best_ray = 0usize;
    let mut best_score = f32::NEG_INFINITY;

    let wall_dist = obs.norm_wall_dist();
    let center_cos = obs.center_dir_cos();
    let center_sin = obs.center_dir_sin();

    // Small deterministic per-bot exploration phase and handedness tie-breaker
    // so symmetric head-on obstacles (like a wall straight ahead) never cause 180° oscillation.
    let phase = ((tick / 30).wrapping_add(snake.id as u64 * 17) % NUM_RAYS as u64) as usize;
    let handedness = if snake.id % 2 == 0 { 1.0f32 } else { -1.0f32 };

    for i in 0..NUM_RAYS {
        let rel_angle = ObservationTensor::ray_rel_angle(i);
        let prev = (i + NUM_RAYS - 1) % NUM_RAYS;
        let next = (i + 1) % NUM_RAYS;

        let d_center = obs.ray_danger(i);
        let d_left = obs.ray_danger(prev);
        let d_right = obs.ray_danger(next);
        // Corridor clearance considers immediate neighbor rays to prevent threading tiny gaps.
        let clearance = d_center.min(d_left * 0.92 + 0.08).min(d_right * 0.92 + 0.08);

        // 1. Survival / obstacle avoidance score.
        let mut score = if clearance < 0.22 {
            -14.0 * (0.22 - clearance) - 5.0
        } else if clearance < 0.45 {
            -4.5 * (0.45 - clearance)
        } else {
            0.9 * clearance
        };

        // 2. Foraging score (only chase food when the ray has safe clearance).
        let food_dist = obs.ray_food_dist(i);
        let food_val = obs.ray_food_value(i);
        if food_dist < 0.99 && clearance > 0.28 {
            let proximity = 1.0 - food_dist;
            let value_boost = 0.6 + 2.4 * food_val;
            score += proximity * value_boost * 2.0;
        }

        // 3. Smoothness preference (mildly prefer rays closer to current heading).
        let fwd_align = rel_angle.cos();
        score += 0.35 * fwd_align;

        // 4. Arena-center pull when approaching the outer boundary.
        if wall_dist < 0.30 {
            let ray_to_center = rel_angle.cos() * center_cos + rel_angle.sin() * center_sin;
            let urgency = (0.30 - wall_dist) / 0.30;
            score += ray_to_center * (2.0 + 6.0 * urgency);
        }

        // 5. Consistent handedness tie-breaker (prevents left/right dithering on symmetric threats).
        score += 0.08 * handedness * rel_angle.sin();

        // 6. Tiny deterministic roam bias.
        if i == phase {
            score += 0.04;
        }

        if score > best_score {
            best_score = score;
            best_ray = i;
        }
    }

    // If the best ray is nearly 180 degrees behind us, clamp the turn direction using handedness
    // so the snake commits to a clean U-turn instead of oscillating across +-PI.
    let mut chosen_rel = ObservationTensor::ray_rel_angle(best_ray);
    if chosen_rel.cos() < -0.92 {
        chosen_rel = handedness * 2.2; // ~126 deg clean commitment turn
    }
    let target_angle = normalize_angle(snake.heading + chosen_rel);

    // Opportunistic boost logic:
    // Only boost if we have comfortable mass and clear forward corridor.
    let fwd_clear = obs
        .ray_danger(0)
        .min(obs.ray_danger(1))
        .min(obs.ray_danger(NUM_RAYS - 1));

    let mut want_boost = false;
    if snake.can_boost(cfg) && fwd_clear > 0.38 {
        // Case A: Sprint for a high-value food cluster (e.g., death drops) right ahead.
        let best_fwd_food_val = obs
            .ray_food_value(0)
            .max(obs.ray_food_value(1))
            .max(obs.ray_food_value(NUM_RAYS - 1));
        let best_fwd_food_dist = obs
            .ray_food_dist(0)
            .min(obs.ray_food_dist(1))
            .min(obs.ray_food_dist(NUM_RAYS - 1));

        if best_fwd_food_val >= 0.40
            && best_fwd_food_dist < 0.65
            && snake.mass > cfg.min_boost_mass + 8.0
        {
            want_boost = true;
        }

        // Case B: Opportunistic cutoff boost when a rival is flanking ahead-left or ahead-right
        // while our straight-ahead path is wide open and we have plenty of mass.
        let flank_threat = obs
            .ray_danger(2)
            .min(obs.ray_danger(3))
            .min(obs.ray_danger(NUM_RAYS - 2))
            .min(obs.ray_danger(NUM_RAYS - 3));
        if flank_threat < 0.35 && fwd_clear > 0.55 && snake.mass > cfg.min_boost_mass + 25.0 {
            want_boost = true;
        }
    }

    InputAction::new(target_angle, want_boost)
}
