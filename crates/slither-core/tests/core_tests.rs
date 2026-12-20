use std::f32::consts::{FRAC_PI_2, PI};

use slither_core::{
    ArenaConfig, ControlKind, DeathReason, GridEntry, InputAction, PelletKind, SpatialGrid, World,
    NUM_RAYS, OBS_DIM,
};

fn test_config() -> ArenaConfig {
    ArenaConfig {
        arena_radius: 1000.0,
        target_ambient_pellets: 0,
        min_bots: 0,
        ..ArenaConfig::default()
    }
}

#[test]
fn snake_movement_turn_rate_and_segment_following() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg.clone(), 42);
    let id = world.spawn_snake_at("Hero", 0, ControlKind::Human, 0.0, 0.0, 0.0);

    // Request an immediate 90-degree turn; turn-rate limiting should prevent instant snap.
    world.set_input(id, InputAction::new(FRAC_PI_2, false));
    world.tick();

    let s = world.get_snake(id).unwrap();
    assert!(s.heading > 0.0 && s.heading < FRAC_PI_2);
    assert!(s.head_x() > 0.0);

    // Run 60 more ticks turning toward PI/2; heading should converge and segment spacing hold.
    for _ in 0..60 {
        world.tick();
    }
    let s = world.get_snake(id).unwrap();
    assert!((s.heading - FRAC_PI_2).abs() < 1e-3);

    for i in 1..s.len() {
        let dx = s.seg_x[i] - s.seg_x[i - 1];
        let dy = s.seg_y[i] - s.seg_y[i - 1];
        let dist = (dx * dx + dy * dy).sqrt();
        assert!(
            dist <= cfg.segment_spacing + 1e-3,
            "segment {i} exceeded spacing: {dist}"
        );
    }
}

#[test]
fn boost_increases_speed_drains_mass_drops_pellets_and_stops_at_min_mass() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg.clone(), 7);
    let id = world.spawn_snake_at("Booster", 2, ControlKind::Human, -300.0, 0.0, 0.0);

    let initial_mass = world.get_snake(id).unwrap().mass;
    assert!(initial_mass > cfg.min_boost_mass);

    world.set_input(id, InputAction::new(0.0, true));
    world.tick();

    let s = world.get_snake(id).unwrap();
    assert!(s.is_boosting);
    assert!((s.speed - cfg.boost_speed).abs() < 1e-4);
    assert!(s.mass < initial_mass);

    // Keep boosting until mass drains down to min_boost_mass.
    for _ in 0..90 {
        world.tick();
    }

    let s = world.get_snake(id).unwrap();
    assert!(
        (s.mass - cfg.min_boost_mass).abs() < 1e-3,
        "mass should stop at min_boost_mass, got {}",
        s.mass
    );
    assert!(!s.is_boosting, "boost should disengage once at min_boost_mass");
    assert!((s.speed - cfg.base_speed).abs() < 1e-4);

    // Trailing boost pellets should have been spawned behind the snake.
    let boost_pellets = world
        .pellets
        .iter()
        .filter(|p| p.kind == PelletKind::BoostTrail)
        .count();
    assert!(
        boost_pellets >= 4,
        "expected trailing boost pellets, found {boost_pellets}"
    );
}

#[test]
fn pellet_eating_grows_mass_and_segments() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg.clone(), 99);
    let id = world.spawn_snake_at("Eater", 1, ControlKind::Human, 0.0, 0.0, 0.0);
    let start_mass = world.get_snake(id).unwrap().mass;
    let start_len = world.get_snake(id).unwrap().len();

    // Place high-value ambient pellets directly along the snake's forward path.
    for step in 1..=5 {
        world.spawn_pellet(step as f32 * 18.0, 0.0, 10.0, 3, PelletKind::Ambient);
    }
    world.rebuild_spatial_grids();

    let mut total_eaten = 0;
    for _ in 0..25 {
        total_eaten += world.tick().pellets_eaten;
    }

    assert_eq!(total_eaten, 5);
    let s = world.get_snake(id).unwrap();
    assert!((s.mass - (start_mass + 50.0)).abs() < 1e-3);
    assert!(s.len() > start_len);
}

#[test]
fn self_collision_is_disabled() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg, 123);
    let id = world.spawn_snake_at("Looper", 0, ControlKind::Human, 0.0, 0.0, 0.0);

    // Give extra mass so the body is long enough to cross itself when turning tightly.
    {
        let cfg_clone = world.config.clone();
        let s = world.get_snake_mut(id).unwrap();
        s.mass = 180.0;
        s.sync_size(&cfg_clone);
    }

    // Steer in a tight continuous circle for 120 ticks.
    for _ in 0..120 {
        let h = world.get_snake(id).unwrap().heading;
        world.set_input(id, InputAction::new(h + FRAC_PI_2, false));
        let ev = world.tick();
        assert!(ev.deaths.is_empty(), "snake died from self-collision!");
    }
    assert!(world.get_snake(id).is_some());
}

#[test]
fn tight_curl_keeps_entire_body_and_tail_moving() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg.clone(), 321);
    let id = world.spawn_snake_at("Curler", 0, ControlKind::Human, 0.0, 0.0, 0.0);

    // Grow to a long snake so the tail is far behind the head.
    {
        let cfg_clone = world.config.clone();
        let s = world.get_snake_mut(id).unwrap();
        s.mass = 150.0;
        s.sync_size(&cfg_clone);
    }

    // First move straight for 90 ticks (540 units) so all 54 newly added tail segments unfurl completely.
    for _ in 0..90 {
        world.set_input(id, InputAction::new(0.0, false));
        world.tick();
    }

    // Now perform a continuous tight curl for 40 ticks; the tail must move every single tick.
    let expected_step = cfg.base_speed * cfg.tick_dt;
    for t in 0..40 {
        let s_before = world.get_snake(id).unwrap();
        let prev_tx = s_before.tail_x();
        let prev_ty = s_before.tail_y();
        let h = s_before.heading;

        world.set_input(id, InputAction::new(h + FRAC_PI_2, false));
        world.tick();

        let s_after = world.get_snake(id).unwrap();
        let tail_move = ((s_after.tail_x() - prev_tx).powi(2)
            + (s_after.tail_y() - prev_ty).powi(2))
        .sqrt();
        assert!(
            tail_move > expected_step * 0.5,
            "tail froze during tight curl at tick {t}: moved only {tail_move} (expected ~{expected_step})"
        );
    }
}

#[test]
fn arena_boundary_kills_snake_and_drops_death_pellets() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg.clone(), 55);
    // Spawn close to the +X boundary heading directly outward.
    let id = world.spawn_snake_at("WallRunner", 4, ControlKind::Human, cfg.arena_radius - 30.0, 0.0, 0.0);

    let mut died = false;
    for _ in 0..20 {
        let ev = world.tick();
        if let Some(death) = ev.deaths.first() {
            assert_eq!(death.victim_id, id);
            assert_eq!(death.reason, DeathReason::ArenaBoundary);
            died = true;
            break;
        }
    }
    assert!(died, "expected snake to die at arena boundary");
    assert!(world.get_snake(id).is_none());

    let death_pellets: Vec<_> = world
        .pellets
        .iter()
        .filter(|p| p.kind == PelletKind::DeathDrop)
        .collect();
    assert!(!death_pellets.is_empty(), "expected death pellets to spawn");
}

#[test]
fn head_to_body_collision_kills_attacker_credits_killer_and_drops_pellets() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg, 77);

    // Blocker snake stretched vertically along x = 60, heading +Y.
    let blocker_id = world.spawn_snake_at("Blocker", 1, ControlKind::Human, 60.0, 60.0, FRAC_PI_2);
    // Attacker snake heading +X directly into Blocker's body.
    let attacker_id = world.spawn_snake_at("Attacker", 2, ControlKind::Human, 0.0, 0.0, 0.0);

    let mut killed_by_blocker = false;
    for _ in 0..30 {
        let ev = world.tick();
        for d in &ev.deaths {
            if d.victim_id == attacker_id {
                assert_eq!(
                    d.reason,
                    DeathReason::SnakeCollision {
                        killer_id: blocker_id
                    }
                );
                killed_by_blocker = true;
            }
        }
        if killed_by_blocker {
            break;
        }
    }

    assert!(killed_by_blocker, "expected attacker to collide with blocker");
    assert!(world.get_snake(attacker_id).is_none());
    let blocker = world.get_snake(blocker_id).unwrap();
    assert_eq!(blocker.kills, 1);

    let death_pellets = world
        .pellets
        .iter()
        .filter(|p| p.kind == PelletKind::DeathDrop)
        .count();
    assert!(death_pellets > 0);
}

#[test]
fn spatial_grid_matches_brute_force_queries() {
    let mut grid = SpatialGrid::new(1000.0, 80.0);
    let mut entries = Vec::new();
    for i in 0..250u32 {
        let angle = i as f32 * 0.37;
        let r = (i as f32 * 3.8).min(950.0);
        let entry = GridEntry {
            owner_idx: i,
            sub_idx: 0,
            x: r * angle.cos(),
            y: r * angle.sin(),
            radius: 12.0,
        };
        entries.push(entry);
        grid.insert(entry);
    }

    let query_pts = [(0.0f32, 0.0f32), (250.0, -180.0), (-600.0, 400.0), (800.0, 100.0)];
    let search_r = 110.0f32;

    for (qx, qy) in query_pts {
        let mut grid_hits = Vec::new();
        grid.query_aabb(qx, qy, search_r, |e| {
            let dx = e.x - qx;
            let dy = e.y - qy;
            if dx * dx + dy * dy <= search_r * search_r {
                grid_hits.push(e.owner_idx);
            }
        });
        grid_hits.sort_unstable();

        let mut brute_hits: Vec<u32> = entries
            .iter()
            .filter(|e| {
                let dx = e.x - qx;
                let dy = e.y - qy;
                dx * dx + dy * dy <= search_r * search_r
            })
            .map(|e| e.owner_idx)
            .collect();
        brute_hits.sort_unstable();

        assert_eq!(grid_hits, brute_hits);
    }
}

#[test]
fn raycast_observations_detect_enemy_food_wall_and_are_rotation_invariant() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg.clone(), 101);

    let me = world.spawn_snake_at("Me", 0, ControlKind::Human, 0.0, 0.0, 0.0);
    // Enemy directly ahead (+X) at distance 150.
    world.spawn_snake_at("Enemy", 1, ControlKind::Human, 150.0, 0.0, FRAC_PI_2);
    // High-value food directly to the left (+Y, ray 6 of 24) at distance 100.
    world.spawn_pellet(0.0, 100.0, 12.0, 5, PelletKind::DeathDrop);
    world.rebuild_spatial_grids();

    let obs = world.observe_snake(me).unwrap();
    assert_eq!(obs.as_slice().len(), OBS_DIM);
    assert!(obs.as_slice().iter().all(|v| v.is_finite()));

    // Ray 0 (straight ahead) should see the enemy much closer than max_dist.
    assert!(
        obs.ray_danger(0) < 0.45,
        "expected enemy on ray 0, got {}",
        obs.ray_danger(0)
    );
    // Ray 12 (straight behind) should be completely clear (1.0).
    assert!(
        obs.ray_danger(12) > 0.99,
        "expected clear ray 12, got {}",
        obs.ray_danger(12)
    );

    // Ray 6 (90 degrees CCW = +Y) should detect the food pellet at ~100 / ray_max_dist.
    let expected_food_dist = 100.0 / cfg.ray_max_dist;
    assert!(
        (obs.ray_food_dist(6) - expected_food_dist).abs() < 0.02,
        "expected food on ray 6 at ~{expected_food_dist}, got {}",
        obs.ray_food_dist(6)
    );
    assert!(obs.ray_food_value(6) > 0.5);

    // Rotation invariance check: rotate the entire scene by +90 deg (+PI/2).
    let mut world_rot = World::new_empty(cfg, 101);
    let me_rot = world_rot.spawn_snake_at("Me", 0, ControlKind::Human, 0.0, 0.0, FRAC_PI_2);
    world_rot.spawn_snake_at("Enemy", 1, ControlKind::Human, 0.0, 150.0, PI);
    world_rot.spawn_pellet(-100.0, 0.0, 12.0, 5, PelletKind::DeathDrop);
    world_rot.rebuild_spatial_grids();

    let obs_rot = world_rot.observe_snake(me_rot).unwrap();
    for i in 0..NUM_RAYS {
        assert!(
            (obs.ray_danger(i) - obs_rot.ray_danger(i)).abs() < 1e-3,
            "ray {i} danger mismatch after rotation"
        );
        assert!(
            (obs.ray_food_dist(i) - obs_rot.ray_food_dist(i)).abs() < 1e-3,
            "ray {i} food_dist mismatch after rotation"
        );
        assert!(
            (obs.ray_food_value(i) - obs_rot.ray_food_value(i)).abs() < 1e-3,
            "ray {i} food_value mismatch after rotation"
        );
    }
}

#[test]
fn heuristic_bots_avoid_wall_and_survive() {
    let mut cfg = ArenaConfig::default();
    cfg.arena_radius = 800.0;
    cfg.min_bots = 1;
    cfg.target_ambient_pellets = 150;

    let mut world = World::new_empty(cfg, 2026);
    // Spawn a single heuristic bot near the right wall pointing straight at it!
    let bot_id = world.spawn_snake_at("SmartBot", 0, ControlKind::HeuristicBot, 600.0, 0.0, 0.0);
    world.rebuild_spatial_grids();

    // Bot should steer away from the wall and survive 200 ticks.
    for _ in 0..200 {
        let ev = world.tick();
        assert!(
            ev.deaths.is_empty(),
            "heuristic bot hit wall or died unexpectedly at tick {}",
            world.tick
        );
    }
    assert!(world.get_snake(bot_id).is_some());
}

#[test]
fn headless_multi_tick_determinism() {
    let cfg = ArenaConfig {
        arena_radius: 1200.0,
        min_bots: 6,
        target_ambient_pellets: 250,
        ..ArenaConfig::default()
    };

    let mut world_a = World::new(cfg.clone(), 0xDEAD_BEEF_1337);
    let mut world_b = World::new(cfg, 0xDEAD_BEEF_1337);

    let p_a = world_a
        .spawn_snake("Player1", 3, ControlKind::Human)
        .unwrap();
    let p_b = world_b
        .spawn_snake("Player1", 3, ControlKind::Human)
        .unwrap();
    assert_eq!(p_a, p_b);

    for t in 0..500u64 {
        let angle = (t as f32 * 0.07).sin() * 2.5;
        let boost = (t % 45) < 10;
        let act = InputAction::new(angle, boost);
        world_a.set_input(p_a, act);
        world_b.set_input(p_b, act);

        let ev_a = world_a.tick();
        let ev_b = world_b.tick();
        assert_eq!(ev_a.deaths, ev_b.deaths, "death mismatch at tick {t}");
        assert_eq!(
            ev_a.pellets_eaten, ev_b.pellets_eaten,
            "pellet mismatch at tick {t}"
        );
    }

    assert_eq!(world_a.snakes.len(), world_b.snakes.len());
    for (sa, sb) in world_a.snakes.iter().zip(world_b.snakes.iter()) {
        assert_eq!(sa.id, sb.id);
        assert_eq!(sa.heading.to_bits(), sb.heading.to_bits());
        assert_eq!(sa.mass.to_bits(), sb.mass.to_bits());
        assert_eq!(sa.seg_x.len(), sb.seg_x.len());
        for (xa, xb) in sa.seg_x.iter().zip(sb.seg_x.iter()) {
            assert_eq!(xa.to_bits(), xb.to_bits());
        }
        for (ya, yb) in sa.seg_y.iter().zip(sb.seg_y.iter()) {
            assert_eq!(ya.to_bits(), yb.to_bits());
        }
    }

    assert_eq!(world_a.pellets.len(), world_b.pellets.len());
    for (pa, pb) in world_a.pellets.iter().zip(world_b.pellets.iter()) {
        assert_eq!(pa.id, pb.id);
        assert_eq!(pa.x.to_bits(), pb.x.to_bits());
        assert_eq!(pa.y.to_bits(), pb.y.to_bits());
        assert_eq!(pa.value.to_bits(), pb.value.to_bits());
    }
}

#[test]
fn dropped_pellets_shrink_thin_out_and_linger_as_ambient() {
    let mut cfg = test_config();
    cfg.boost_pellet_lifetime_secs = 2.0;
    cfg.death_pellet_lifetime_secs = 4.0;
    let mut world = World::new_empty(cfg, 555);

    // Spawn 8 death-drop pellets (ids 1..=8: 25% = 2 should linger and convert to Ambient, 6 vanish).
    for i in 0..8 {
        world.spawn_pellet(i as f32 * 20.0, 0.0, 12.0, 2, PelletKind::DeathDrop);
    }
    assert_eq!(world.pellets.len(), 8);

    // After 2.5 seconds (75 ticks), some pellets should have thinned out and remaining shrunk.
    for _ in 0..75 {
        world.tick();
    }
    assert!(world.pellets.len() < 8 && world.pellets.len() >= 2);

    // After 5 seconds total (75 more ticks), all non-lingering pellets are gone and the ~25%
    // survivors have shrunk to ambient size (~2.0) and converted to PelletKind::Ambient.
    for _ in 0..75 {
        world.tick();
    }
    assert_eq!(world.pellets.len(), 2, "expected 25% (2/8) lingering pellets");
    for p in &world.pellets {
        assert_eq!(p.kind, PelletKind::Ambient);
        assert!((p.value - 2.0).abs() < 1e-3);
    }
}

#[test]
fn head_to_head_collision_kills_only_one_snake() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg.clone(), 777);

    // Two snakes heading directly into each other; snake A is larger and should survive.
    let big_id = world.spawn_snake_at("Big", 0, ControlKind::Human, -24.0, 0.0, 0.0);
    let small_id = world.spawn_snake_at("Small", 1, ControlKind::Human, 24.0, 0.0, std::f32::consts::PI);
    world.get_snake_mut(big_id).unwrap().mass = 120.0;
    world.get_snake_mut(big_id).unwrap().sync_size(&cfg);
    world.rebuild_spatial_grids();

    let mut total_deaths = 0usize;
    for _ in 0..8 {
        let ev = world.tick();
        total_deaths += ev.deaths.len();
        if total_deaths > 0 {
            break;
        }
    }

    assert_eq!(total_deaths, 1, "exactly one snake should die in a head-to-head hit");
    assert!(world.get_snake(big_id).is_some(), "larger snake should survive");
    assert!(world.get_snake(small_id).is_none(), "smaller snake should die");
}

#[test]
fn pellet_magnet_pulls_nearby_pellets_into_mouth() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg, 888);

    // Snake stationary-ish heading +Y, pellet placed to the side (+X) within magnet range (~45u).
    let sid = world.spawn_snake_at("Magnet", 0, ControlKind::Human, 0.0, 0.0, FRAC_PI_2);
    world.spawn_pellet(42.0, 0.0, 2.0, 1, PelletKind::Ambient);
    world.rebuild_spatial_grids();

    let start_x = world.pellets[0].x;
    world.tick();
    // Pellet should have been pulled closer toward x=0 (or already eaten).
    if let Some(p) = world.pellets.first() {
        assert!(p.x < start_x - 3.0, "expected pellet to be pulled toward snake head");
    } else {
        assert!(world.get_snake(sid).unwrap().mass > 30.0);
    }
}

#[test]
fn spawn_shield_protects_newly_spawned_snake_then_expires() {
    let cfg = test_config();
    let mut world = World::new_empty(cfg, 999);

    let a = world.spawn_snake_at("Shielded", 0, ControlKind::Human, -10.0, 0.0, 0.0);
    let b = world.spawn_snake_at("Blocker", 1, ControlKind::Human, 10.0, 0.0, std::f32::consts::PI);
    world.get_snake_mut(a).unwrap().spawn_shield_secs = 2.5;
    world.rebuild_spatial_grids();

    // Passing right through each other while shielded causes zero deaths.
    for _ in 0..5 {
        let ev = world.tick();
        assert!(ev.deaths.is_empty(), "shielded snake should not collide");
    }
    assert!(world.get_snake(a).unwrap().spawn_shield_secs < 2.5);
    assert!(world.get_snake(a).is_some() && world.get_snake(b).is_some());
}
