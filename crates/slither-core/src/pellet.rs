//! Pellet representation and spawning helpers.

use crate::snake::SnakeId;

/// Unique identifier for a pellet in the arena.
pub type PelletId = u32;

/// Origin category of a pellet (useful for rendering glow/size and RL/bot prioritization).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PelletKind {
    /// Naturally spawned ambient food pellet.
    Ambient = 0,
    /// Trailing pellet dropped by a boosting snake.
    BoostTrail = 1,
    /// High-value pellet dropped when a snake dies.
    DeathDrop = 2,
}

/// Outcome of stepping a dropped pellet's fade/thinning timer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PelletDecayOutcome {
    /// Pellet continues existing as a dropped pellet (shrinking smoothly).
    Keep,
    /// Pellet thinned out and disappeared.
    Despawn,
    /// Lingering survivor finished shrinking and converts into a permanent `Ambient` pellet.
    ConvertToAmbient,
}

/// A collectible food pellet in the circular arena.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pellet {
    pub id: PelletId,
    pub x: f32,
    pub y: f32,
    /// Mass/score gained when eaten (shrinks over time for dropped pellets).
    pub value: f32,
    /// Starting value at spawn (used to shrink dropped pellets smoothly over their fade window).
    pub initial_value: f32,
    /// Elapsed lifetime in seconds (used for `BoostTrail` and `DeathDrop` decay).
    pub age_secs: f32,
    /// Collision/visual radius derived from value.
    pub radius: f32,
    /// Visual color index (0..16).
    pub color_id: u8,
    pub kind: PelletKind,
    /// Snake that dropped this pellet (`Some(id)` for boost trails & death drops, `None` for ambient).
    pub owner_id: Option<SnakeId>,
    /// Whether this dropped pellet survives thinning (~25%) and converts to an ambient pellet.
    pub lingers: bool,
    /// Per-pellet fade fraction (`0.45..=1.0`) so non-lingering trails thin out gradually instead of all at once.
    pub fade_scale: f32,
}

impl Pellet {
    /// Computes pellet collision radius from its nutritional value.
    #[inline]
    pub fn radius_for_value(value: f32) -> f32 {
        (3.5 + value.max(0.0).sqrt() * 2.2).clamp(2.5, 14.0)
    }

    /// Creates a new pellet with radius derived from its value.
    #[inline]
    pub fn new(
        id: PelletId,
        x: f32,
        y: f32,
        value: f32,
        color_id: u8,
        kind: PelletKind,
        owner_id: Option<SnakeId>,
    ) -> Self {
        // Deterministically mark ~25% of dropped pellets as lingering survivors,
        // and stagger non-lingering lifetimes across [0.45, 1.0] for smooth thinning.
        let lingers = kind != PelletKind::Ambient && (id % 4 == 0);
        let hash_frac = ((id.wrapping_mul(2654435761) >> 24) as f32) / 255.0;
        let fade_scale = if lingers { 1.0 } else { 0.45 + 0.55 * hash_frac };

        Self {
            id,
            x,
            y,
            value,
            initial_value: value,
            age_secs: 0.0,
            radius: Self::radius_for_value(value),
            color_id,
            kind,
            owner_id,
            lingers,
            fade_scale,
        }
    }

    /// Advances gradual size fade and thinning for dropped pellets (`BoostTrail` / `DeathDrop`).
    #[inline]
    pub fn step_decay(&mut self, dt: f32, max_lifetime_secs: f32) -> PelletDecayOutcome {
        if max_lifetime_secs <= 0.0 {
            return PelletDecayOutcome::Despawn;
        }
        self.age_secs += dt;
        let effective_life = max_lifetime_secs * self.fade_scale;

        if self.lingers {
            let target_val = 2.0f32.min(self.initial_value);
            if self.age_secs >= effective_life {
                self.kind = PelletKind::Ambient;
                self.owner_id = None;
                self.value = target_val;
                self.initial_value = target_val;
                self.radius = Self::radius_for_value(target_val);
                return PelletDecayOutcome::ConvertToAmbient;
            }
            let frac = (self.age_secs / effective_life).clamp(0.0, 1.0);
            self.value = self.initial_value + (target_val - self.initial_value) * frac;
            self.radius = Self::radius_for_value(self.value);
            PelletDecayOutcome::Keep
        } else {
            if self.age_secs >= effective_life {
                return PelletDecayOutcome::Despawn;
            }
            let frac = (1.0 - self.age_secs / effective_life).clamp(0.0, 1.0);
            self.value = self.initial_value * frac;
            self.radius = Self::radius_for_value(self.value);
            if self.value > 0.08 {
                PelletDecayOutcome::Keep
            } else {
                PelletDecayOutcome::Despawn
            }
        }
    }
}
