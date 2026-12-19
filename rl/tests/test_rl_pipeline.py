"""Pytest suite verifying `slither_py`, `SlitherVecEnv`, PPO updates, and ONNX export compatibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import slither_py
import torch

from policy import ActorCritic, OnnxActorWrapper, export_policy_to_onnx
from slither_env import SlitherVecEnv
from train_ppo import train_ppo

OBS_DIM = int(slither_py.OBS_DIM)


def test_observation_shapes_dtypes_and_bounds() -> None:
    env = SlitherVecEnv(num_envs=8, seed=123, max_steps=100)
    obs, info = env.reset(seed=123)

    assert isinstance(info, dict)
    assert obs.shape == (8, OBS_DIM)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all(obs >= -1.0001) and np.all(obs <= 1.0001)


def test_step_rewards_and_truncation_auto_reset() -> None:
    env = SlitherVecEnv(num_envs=4, seed=7, max_steps=10, min_bots=2, target_pellets=100)
    env.reset(seed=7)

    actions = np.zeros((4, 2), dtype=np.float32)
    actions[:, 1] = -1.0  # no boost

    saw_truncation = False
    for _ in range(12):
        obs, rewards, terminated, truncated, infos = env.step(actions)
        assert obs.shape == (4, OBS_DIM)
        assert rewards.shape == (4,)
        assert terminated.shape == (4,)
        assert truncated.shape == (4,)
        assert infos["final_mass"].shape == (4,)
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(rewards))
        if np.any(truncated):
            saw_truncation = True

    assert saw_truncation, "expected episode truncation auto-reset after max_steps=10"


def test_determinism_across_identical_seeds() -> None:
    env_a = SlitherVecEnv(num_envs=4, seed=999, max_steps=200)
    env_b = SlitherVecEnv(num_envs=4, seed=999, max_steps=200)

    obs_a, _ = env_a.reset(seed=999)
    obs_b, _ = env_b.reset(seed=999)
    np.testing.assert_array_equal(obs_a, obs_b)

    rng = np.random.default_rng(11)
    for _ in range(30):
        act = rng.uniform(-1.0, 1.0, size=(4, 2)).astype(np.float32)
        obs_a, rew_a, term_a, trunc_a, _ = env_a.step(act)
        obs_b, rew_b, term_b, trunc_b, _ = env_b.step(act)
        np.testing.assert_array_equal(obs_a, obs_b)
        np.testing.assert_array_equal(rew_a, rew_b)
        np.testing.assert_array_equal(term_a, term_b)
        np.testing.assert_array_equal(trunc_a, trunc_b)


def test_ppo_training_and_onnx_export_compatibility(tmp_path: Path) -> None:
    onnx_path = tmp_path / "slither_policy.onnx"
    agent = train_ppo(
        num_envs=8,
        num_steps=32,
        total_timesteps=512,
        update_epochs=2,
        num_minibatches=2,
        seed=42,
        export_onnx=onnx_path,
    )
    assert onnx_path.exists()

    # Validate ONNX graph structure.
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Verify ONNX Runtime output matches PyTorch OnnxActorWrapper numerically.
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_obs = np.random.default_rng(0).uniform(-1.0, 1.0, size=(1, OBS_DIM)).astype(np.float32)

    ort_out = session.run(None, {"obs": test_obs})[0]
    assert ort_out.shape == (1, 2)
    assert ort_out.dtype == np.float32
    assert -1.0 <= float(ort_out[0, 0]) <= 1.0

    wrapper = OnnxActorWrapper(agent.actor).eval()
    with torch.no_grad():
        torch_out = wrapper(torch.from_numpy(test_obs)).numpy()

    np.testing.assert_allclose(ort_out, torch_out, atol=1e-5)
