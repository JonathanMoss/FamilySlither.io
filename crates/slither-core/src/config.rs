//! Configuration constants and tunable arena/physics parameters.

/// Fixed simulation configuration for a Slither arena.
#[derive(Debug, Clone)]
pub struct ArenaConfig {
    /// Circular arena radius in world units.
    pub arena_radius: f32,
    /// Fixed simulation timestep in seconds (default: 1/30 s).
    pub tick_dt: f32,

    /// Base forward speed in world units per second.
    pub base_speed: f32,
    /// Forward speed while boosting in world units per second.
    pub boost_speed: f32,
    /// Maximum turn rate in radians per second at base size.
    pub max_turn_rate: f32,

    /// Starting mass for a newly spawned snake.
    pub initial_mass: f32,
    /// Minimum mass required to activate or sustain boost.
    pub min_boost_mass: f32,
    /// Mass drained per second while boosting.
    pub boost_mass_drain_per_sec: f32,
    /// Accumulated drained mass required to drop one trailing boost pellet.
    pub boost_pellet_value: f32,

    /// Base number of body segments (including head) at zero extra mass.
    pub base_segments: usize,
    /// Additional segments per unit of mass.
    pub segments_per_mass: f32,
    /// Maximum number of segments a snake can grow to.
    pub max_segments: usize,
    /// Distance maintained between consecutive segments.
    pub segment_spacing: f32,

    /// Base body/head radius in world units.
    pub base_radius: f32,
    /// Sublinear radius growth coefficient (`base_radius + radius_growth * mass.sqrt()`).
    pub radius_growth: f32,
    /// Maximum body/head radius in world units.
    pub max_radius: f32,

    /// Extra magnetic pickup margin added to `head_radius + pellet.radius`.
    pub eat_margin: f32,
    /// Extra distance beyond `eat_margin` where pellets are magnetically pulled toward the mouth.
    pub magnet_margin: f32,
    /// Speed (world units/sec) at which magnetized pellets zip into the snake's mouth.
    pub magnet_pull_speed: f32,
    /// Target cap of ambient pellets trickled in naturally (trickles in from 0).
    pub target_ambient_pellets: usize,
    /// Soft cap on total ambient + lingered-drop pellets (oldest ambient recycled above this).
    pub max_ambient_pellets: usize,
    /// Rate at which ambient pellets trickle into the arena (pellets per second).
    pub ambient_pellet_spawn_per_sec: f32,
    /// Interval in seconds between random big pellet cluster drops (`0.0` disables).
    pub big_drop_interval_secs: f32,
    /// Minimum value of an ambient pellet.
    pub ambient_pellet_min_value: f32,
    /// Maximum value of an ambient pellet.
    pub ambient_pellet_max_value: f32,
    /// Fraction of a dead snake's mass converted into death pellets.
    pub death_mass_retention: f32,
    /// Seconds before a `DeathDrop` pellet shrinks to zero and disappears.
    pub death_pellet_lifetime_secs: f32,
    /// Seconds before a `BoostTrail` pellet shrinks to zero and disappears.
    pub boost_pellet_lifetime_secs: f32,

    /// Cell size of the fixed-grid spatial hash in world units.
    pub spatial_cell_size: f32,
    /// Maximum range of egocentric observation raycasts in world units.
    pub ray_max_dist: f32,

    /// Minimum number of built-in heuristic bots to maintain in the arena.
    pub min_bots: usize,
    /// Maximum total snakes (players + bots + agents) allowed in the arena.
    pub max_players: usize,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            arena_radius: 2000.0,
            tick_dt: 1.0 / 30.0,

            base_speed: 180.0,
            boost_speed: 330.0,
            max_turn_rate: 6.5,

            initial_mass: 30.0,
            min_boost_mass: 18.0,
            boost_mass_drain_per_sec: 12.0,
            boost_pellet_value: 2.0,

            base_segments: 12,
            segments_per_mass: 0.45,
            max_segments: 400,
            segment_spacing: 9.0,

            base_radius: 10.0,
            radius_growth: 0.55,
            max_radius: 32.0,

            eat_margin: 8.0,
            magnet_margin: 35.0,
            magnet_pull_speed: 340.0,
            target_ambient_pellets: 220,
            max_ambient_pellets: 380,
            ambient_pellet_spawn_per_sec: 8.0,
            big_drop_interval_secs: 8.0,
            ambient_pellet_min_value: 1.0,
            ambient_pellet_max_value: 3.0,
            death_mass_retention: 0.75,
            death_pellet_lifetime_secs: 20.0,
            boost_pellet_lifetime_secs: 8.0,

            spatial_cell_size: 80.0,
            ray_max_dist: 420.0,

            min_bots: 6,
            max_players: 12,
        }
    }
}
