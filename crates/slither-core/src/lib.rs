//! `slither-core`: Pure, deterministic headless Slither.io simulation engine.
//!
//! Designed to run headless at thousands of ticks per second for RL training,
//! and to power the authoritative `slither-server` with zero GC pauses.

pub mod bot;
pub mod config;
pub mod observation;
pub mod pellet;
pub mod rng;
pub mod snake;
pub mod spatial;
pub mod world;

pub use bot::{
    decide_heuristic_action, pick_unique_bot_name, HEURISTIC_BOT_NAMES, NEURAL_BOT_NAMES,
};
pub use config::ArenaConfig;
pub use observation::{extract_observation, ObservationTensor, NUM_RAYS, OBS_DIM, RAY_CHANNELS, SELF_FEATURES};
pub use pellet::{Pellet, PelletId, PelletKind};
pub use rng::DeterministicRng;
pub use snake::{normalize_angle, shortest_angle_diff, ControlKind, InputAction, Snake, SnakeId};
pub use spatial::{GridEntry, SpatialGrid};
pub use world::{DeathEvent, DeathReason, TickEvents, World};
