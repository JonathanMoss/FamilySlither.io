"""Gymnasium-compatible vectorized Slither.io environment backed by Rust (`slither_py`)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
from gymnasium.vector import VectorEnv

import slither_py


class SlitherVecEnv(VectorEnv):
    """High-throughput vectorized Slither.io environment powered by `slither-core` + `rayon`.

    Observation space: `Box(low=-1.0, high=1.0, shape=(80,), dtype=float32)`
        - 24 egocentric rays x 3 channels `[danger_dist, food_dist, food_value]`
        - 8 scalar self-state features
    Action space: `Box(low=-1.0, high=1.0, shape=(2,), dtype=float32)`
        - `action[0]`: normalized relative steering angle in `[-1.0, 1.0]` (`±1.2 rad`)
        - `action[1]`: boost logit (`> 0.0` activates boost)
    """

    def __init__(
        self,
        num_envs: int = 16,
        seed: int = 42,
        max_steps: int = 1800,
        arena_radius: float = 1200.0,
        min_bots: int = 5,
        target_pellets: int = 120,
        num_rivals: int = 0,
    ) -> None:
        self._native = slither_py.NativeSlitherVecEnv(
            num_envs=num_envs,
            seed=seed,
            max_steps=max_steps,
            arena_radius=arena_radius,
            min_bots=min_bots,
            target_pellets=target_pellets,
            num_rivals=num_rivals,
        )
        obs_dim = int(self._native.obs_dim)
        self.num_envs = num_envs
        self.num_rivals = num_rivals
        self.single_observation_space = Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.single_action_space = Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, num_envs
        )
        self.action_space = gym.vector.utils.batch_space(
            self.single_action_space, num_envs
        )
        self.metadata = {"render_modes": []}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs = self._native.reset(seed)
        return obs, {}

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        act = np.ascontiguousarray(actions, dtype=np.float32)
        obs, rewards, terminated, truncated, final_masses = self._native.step(act)
        infos: dict[str, Any] = {"final_mass": final_masses}
        return obs, rewards, terminated, truncated, infos

    def reset_selfplay(
        self, *, seed: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._native.reset_selfplay(seed)

    def step_selfplay(
        self, learner_actions: np.ndarray, rival_actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        l_act = np.ascontiguousarray(learner_actions, dtype=np.float32)
        r_act = np.ascontiguousarray(rival_actions, dtype=np.float32)
        l_obs, r_obs, rewards, terminated, truncated, final_masses = self._native.step_selfplay(
            l_act, r_act
        )
        return l_obs, r_obs, rewards, terminated, truncated, {"final_mass": final_masses}

    def close(self, **kwargs: Any) -> None:
        pass
