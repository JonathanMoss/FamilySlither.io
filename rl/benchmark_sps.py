"""Benchmark steps-per-second (SPS) of `SlitherVecEnv` across parallel headless arenas."""

from __future__ import annotations

import argparse
import time

import numpy as np

from slither_env import SlitherVecEnv


def benchmark(num_envs: int = 32, steps: int = 500, seed: int = 42) -> float:
    env = SlitherVecEnv(num_envs=num_envs, seed=seed)
    env.reset(seed=seed)

    rng = np.random.default_rng(seed)
    actions = rng.uniform(-1.0, 1.0, size=(num_envs, 2)).astype(np.float32)

    # Warmup
    for _ in range(10):
        env.step(actions)

    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(actions)
    elapsed = time.perf_counter() - t0

    total_env_steps = num_envs * steps
    sps = total_env_steps / elapsed
    print(
        f"Benchmark: num_envs={num_envs}, steps={steps}, "
        f"total_env_steps={total_env_steps}, elapsed={elapsed:.3f}s, SPS={sps:,.0f}"
    )
    return sps


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    benchmark(num_envs=args.num_envs, steps=args.steps)
