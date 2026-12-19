"""Natural Selection (Neuroevolution) trainer for FamilySlither.io.

Evolves a population of distinct neural-network brains in parallel using `SlitherVecEnv`
(Rust + rayon). Every generation:
  1. All `pop_size` brains are evaluated simultaneously across parallel arenas on a shared seed.
  2. Fitness rewards real game performance (kills, big-pellet eating, peak mass, survival)
     while directly culling brains that spin in circles in empty space.
  3. Top elites survive; the rest are culled and replaced by crossed-over & mutated offspring.
  4. The #1 fittest champion is exported atomically to `models/slither_ppo.onnx` for live
     hot-reload into `slither-server` and stats are streamed to `models/rl_stats.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from policy import ActorCritic, export_policy_to_onnx
from slither_env import SlitherVecEnv


def _make_empty_space_obs(obs_dim: int = 80) -> torch.Tensor:
    """Synthetic open-space observation (no food, no enemies) used to detect empty-space circlers."""
    obs = np.zeros((1, obs_dim), dtype=np.float32)
    obs[0, 0:72:3] = 1.0  # all 24 danger rays clear
    obs[0, 1:72:3] = 1.0  # all 24 food rays empty
    obs[0, 72:] = [0.0, 0.06, 1.0, 0.7, 1.0, 0.0, 0.0, 0.5]
    return torch.from_numpy(obs)


def _crossover_and_mutate(
    parent_a: ActorCritic,
    parent_b: ActorCritic,
    mutation_std: float,
    rng: np.random.Generator,
) -> ActorCritic:
    child = copy.deepcopy(parent_a)
    with torch.no_grad():
        for p_child, p_b in zip(child.actor.parameters(), parent_b.actor.parameters()):
            if rng.random() < 0.5:
                mask = torch.from_numpy(rng.random(p_child.shape) < 0.5)
                p_child.data[mask] = p_b.data[mask]
            noise = torch.randn_like(p_child) * mutation_std
            p_child.data.add_(noise)
    return child


@torch.no_grad()
def _batch_forward(population: list[ActorCritic], obs_np: np.ndarray) -> np.ndarray:
    """Runs each individual's actor on its corresponding environment's observation."""
    pop_size = len(population)
    actions = np.empty((pop_size, 2), dtype=np.float32)
    obs_t = torch.from_numpy(obs_np)
    for i, model in enumerate(population):
        raw = model.actor(obs_t[i : i + 1])
        steer = torch.tanh(raw[0, 0]).item()
        boost_logit = raw[0, 1].item()
        actions[i, 0] = steer
        actions[i, 1] = boost_logit
    return actions


def evolve(
    pop_size: int = 32,
    generations: int = 120,
    eval_steps: int = 450,
    eval_trials: int = 3,
    elite_frac: float = 0.25,
    mutation_std: float = 0.05,
    seed: int = 42,
    export_onnx: str | Path = "models/slither_ppo.onnx",
    resume: bool = True,
) -> ActorCritic:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    env = SlitherVecEnv(
        num_envs=pop_size,
        seed=seed,
        max_steps=eval_steps,
        arena_radius=1200.0,
        min_bots=8,
        target_pellets=120,
    )
    obs_dim = env.single_observation_space.shape[0]
    empty_obs = _make_empty_space_obs(obs_dim)

    out_onnx = Path(export_onnx)
    evo_pt = out_onnx.with_name("slither_evo.pt")
    stats_path = out_onnx.with_name("rl_stats.json")

    elite_count = max(2, int(round(pop_size * elite_frac)))
    start_gen = 1
    total_steps = 0
    checkpoint_version = 0
    history: list[dict[str, float | int]] = []

    if resume and evo_pt.exists():
        ckpt = torch.load(evo_pt, map_location="cpu", weights_only=False)
        population: list[ActorCritic] = []
        for sd in ckpt["population_states"]:
            m = ActorCritic(obs_dim=obs_dim, act_dim=2).eval()
            m.load_state_dict(sd)
            population.append(m)
        while len(population) < pop_size:
            population.append(
                _crossover_and_mutate(population[0], population[1 % len(population)], mutation_std, rng)
            )
        population = population[:pop_size]
        start_gen = int(ckpt.get("generation", 0)) + 1
        total_steps = int(ckpt.get("total_steps", 0))
        checkpoint_version = int(ckpt.get("checkpoint_version", 0))
        history = list(ckpt.get("history", []))[-80:]
        print(
            f"[evolve-resume] loaded {evo_pt} (gen={start_gen - 1}, total_steps={total_steps:,})",
            flush=True,
        )
    else:
        population = [ActorCritic(obs_dim=obs_dim, act_dim=2).eval() for _ in range(pop_size)]

    t_start = time.perf_counter()
    run_steps = 0
    steps_per_gen = pop_size * eval_steps * eval_trials
    target_total_steps = total_steps + generations * steps_per_gen

    def write_stats(status: str, gen: int, sps: int, best_fit: float, best_mass: float) -> None:
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": status,
            "mode": "natural_selection",
            "update": gen,
            "num_updates": start_gen - 1 + generations,
            "global_step": total_steps,
            "total_timesteps": target_total_steps,
            "sps": sps,
            "mean_reward": round(best_fit / max(1, eval_steps), 5),
            "mean_mass": round(best_mass, 2),
            "episodes_completed": gen * pop_size * eval_trials,
            "checkpoint_version": checkpoint_version,
            "updated_at": time.time(),
            "history": history[-80:],
        }
        tmp = stats_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, stats_path)

    def save_evo_checkpoint(gen: int) -> None:
        evo_pt.parent.mkdir(parents=True, exist_ok=True)
        tmp = evo_pt.with_suffix(".pt.tmp")
        torch.save(
            {
                "generation": gen,
                "total_steps": total_steps,
                "checkpoint_version": checkpoint_version,
                "history": history[-80:],
                "population_states": [m.state_dict() for m in population],
            },
            tmp,
        )
        os.replace(tmp, evo_pt)

    best_model = population[0]
    best_fit = 0.0
    best_mass = 30.0

    for gen_offset in range(generations):
        gen = start_gen + gen_offset

        fitness = np.zeros(pop_size, dtype=np.float32)
        peak_mass = np.zeros(pop_size, dtype=np.float32)
        deaths = np.zeros(pop_size, dtype=np.int32)
        boost_ticks = np.zeros(pop_size, dtype=np.int32)
        steer_sum = np.zeros(pop_size, dtype=np.float32)
        total_eval_ticks = eval_steps * eval_trials

        # Multi-seed evaluation across `eval_trials` independent arenas per generation.
        for trial in range(eval_trials):
            trial_seed = int(seed + gen * 104729 + trial * 7919)
            obs, _ = env.reset(seed=trial_seed)
            trial_peak = np.full(pop_size, 30.0, dtype=np.float32)

            for _ in range(eval_steps):
                actions = _batch_forward(population, obs)
                steer_sum += actions[:, 0]
                boost_ticks += (actions[:, 1] > 0.0).astype(np.int32)
                obs, rewards, terminated, truncated, infos = env.step(actions)
                fitness += rewards
                trial_peak = np.maximum(trial_peak, infos["final_mass"])
                deaths += terminated.astype(np.int32)
                run_steps += pop_size
                total_steps += pop_size

            peak_mass += trial_peak

        # Average fitness and peak mass across all trials.
        fitness /= float(eval_trials)
        peak_mass /= float(eval_trials)
        mean_abs_net_steer = np.abs(steer_sum / float(total_eval_ticks))
        boost_frac = boost_ticks / float(total_eval_ticks)

        # Hard-cull circlers and empty-space boost-spammers!
        clean_mask = np.ones(pop_size, dtype=bool)
        with torch.no_grad():
            for i, m in enumerate(population):
                raw_empty = m.actor(empty_obs)
                empty_steer = abs(torch.tanh(raw_empty[0, 0]).item())
                empty_boost = raw_empty[0, 1].item()

                fitness[i] += (peak_mass[i] - 30.0) * 0.45

                is_circler = empty_steer > 0.15 or mean_abs_net_steer[i] > 0.32
                is_boost_spammer = empty_boost > 0.0 or boost_frac[i] > 0.45
                if is_circler or is_boost_spammer:
                    clean_mask[i] = False
                    # Hard penalty proportional to how badly it violates the gate so evolution
                    # still has a smooth gradient back into the clean zone in early generations.
                    fitness[i] -= (
                        500.0
                        + empty_steer * 200.0
                        + max(0.0, mean_abs_net_steer[i] - 0.32) * 200.0
                        + max(0.0, empty_boost) * 100.0
                        + max(0.0, boost_frac[i] - 0.45) * 200.0
                    )

        order = np.argsort(-fitness)
        elites = [population[int(idx)] for idx in order[:elite_count]]
        best_idx = int(order[0])
        best_model = elites[0]
        best_fit = float(fitness[best_idx])
        best_mass = float(peak_mass[best_idx])
        mean_mass = float(np.mean(peak_mass))
        best_boost_pct = 100.0 * float(boost_frac[best_idx])
        clean_count = int(np.sum(clean_mask))

        # Only export to live Docker when the champion passes the non-circling gate (or on gen 1).
        if clean_mask[best_idx] or gen == start_gen:
            export_policy_to_onnx(best_model, out_onnx)
            checkpoint_version += 1

        elapsed = max(1e-6, time.perf_counter() - t_start)
        sps = int(run_steps / elapsed)
        history.append(
            {
                "step": total_steps,
                "reward": round(best_fit / max(1, eval_steps), 5),
                "mass": round(best_mass, 2),
                "sps": sps,
            }
        )

        print(
            f"[gen {gen:3d}] clean={clean_count:2d}/{pop_size} best_fit={best_fit:+7.2f} "
            f"best_mass={best_mass:5.1f} mean_mass={mean_mass:5.1f} "
            f"boost={best_boost_pct:4.1f}% deaths={int(deaths[best_idx])} sps={sps:,}",
            flush=True,
        )

        # Natural selection: keep elites, cull bottom 75%, breed mutated offspring.
        next_pop: list[ActorCritic] = [copy.deepcopy(e) for e in elites]
        while len(next_pop) < pop_size:
            pa = elites[int(rng.integers(0, elite_count))]
            pb = elites[int(rng.integers(0, elite_count))]
            # Mix fine-grained mutations (70%) and bolder exploratory mutations (30%).
            std = mutation_std if rng.random() < 0.7 else mutation_std * 2.5
            next_pop.append(_crossover_and_mutate(pa, pb, std, rng))
        population = next_pop

        write_stats("training", gen, sps, best_fit, best_mass)
        if gen % 5 == 0 or gen_offset == generations - 1:
            save_evo_checkpoint(gen)

    elapsed = max(1e-6, time.perf_counter() - t_start)
    write_stats("completed", start_gen + generations - 1, int(run_steps / elapsed), best_fit, best_mass)
    print(f"Evolution complete! Champion exported to {out_onnx} (population saved to {evo_pt})")
    return best_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evolve Slither.io bots via Natural Selection")
    parser.add_argument("--pop-size", type=int, default=32)
    parser.add_argument("--generations", type=int, default=120)
    parser.add_argument("--eval-steps", type=int, default=450)
    parser.add_argument("--eval-trials", type=int, default=3)
    parser.add_argument("--elite-frac", type=float, default=0.25)
    parser.add_argument("--mutation-std", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-onnx", type=str, default="models/slither_ppo.onnx")
    parser.add_argument("--fresh", action="store_true", help="Start a brand-new random population")
    args = parser.parse_args()

    evolve(
        pop_size=args.pop_size,
        generations=args.generations,
        eval_steps=args.eval_steps,
        eval_trials=args.eval_trials,
        elite_frac=args.elite_frac,
        mutation_std=args.mutation_std,
        seed=args.seed,
        export_onnx=args.export_onnx,
        resume=not args.fresh,
    )


if __name__ == "__main__":
    main()
