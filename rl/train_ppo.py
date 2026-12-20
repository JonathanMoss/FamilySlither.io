"""CleanRL-style PPO trainer for FamilySlither.io with direct `.onnx` export."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from policy import ActorCritic, export_policy_to_onnx
from slither_env import SlitherVecEnv


def train_ppo(
    num_envs: int = 32,
    num_steps: int = 256,
    total_timesteps: int = 100_000,
    learning_rate: float = 1.5e-4,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    ent_coef: float = 0.006,
    vf_coef: float = 0.5,
    update_epochs: int = 4,
    num_minibatches: int = 4,
    seed: int = 42,
    export_onnx: str | Path | None = None,
    checkpoint_every: int = 10,
    resume: bool = True,
    reset_optimizer: bool = False,
    selfplay_rivals: int = 8,
    min_bots: int = 3,
    max_steps: int = 9000,
    arena_radius: float = 2000.0,
    target_pellets: int = 220,
    pool_size: int = 8,
    pool_update_every: int = 20,
) -> ActorCritic:
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = SlitherVecEnv(
        num_envs=num_envs,
        seed=seed,
        max_steps=max_steps,
        arena_radius=arena_radius,
        min_bots=min_bots,
        target_pellets=target_pellets,
        num_rivals=selfplay_rivals,
    )
    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]

    agent = ActorCritic(obs_dim=obs_dim, act_dim=act_dim)
    optimizer = optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)

    batch_size = num_envs * num_steps
    minibatch_size = max(1, batch_size // num_minibatches)
    num_updates = max(1, total_timesteps // batch_size)

    obs_buf = torch.zeros((num_steps, num_envs, obs_dim), dtype=torch.float32)
    act_buf = torch.zeros((num_steps, num_envs, act_dim), dtype=torch.float32)
    logprob_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32)
    rew_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32)
    done_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32)
    val_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32)

    start_time = time.perf_counter()
    run_steps = 0
    prior_steps = 0
    episodes_completed = 0
    checkpoint_version = 0
    history: list[dict[str, float | int]] = []
    stats_path = Path(export_onnx).with_name("rl_stats.json") if export_onnx is not None else None
    pt_path = Path(export_onnx).with_suffix(".pt") if export_onnx is not None else None

    if resume and pt_path is not None and pt_path.exists():
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        agent.load_state_dict(ckpt["model_state_dict"])
        if not reset_optimizer and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        prior_steps = int(ckpt.get("cumulative_steps", 0))
        episodes_completed = int(ckpt.get("episodes_completed", 0))
        checkpoint_version = int(ckpt.get("checkpoint_version", 0))
        history = list(ckpt.get("history", []))[-80:]
        print(
            f"[resume] loaded {pt_path} (prior_steps={prior_steps:,}, "
            f"checkpoint_v={checkpoint_version}, episodes={episodes_completed}, "
            f"reset_optimizer={reset_optimizer})",
            flush=True,
        )

    # Self-Play Opponent Pool: frozen snapshots of our own actor weights.
    opponent_pool: list[nn.Module] = []
    if selfplay_rivals > 0:
        opponent_pool.append(copy.deepcopy(agent.actor).eval())
        active_rival_policy = opponent_pool[0]
        next_obs_np, next_rival_obs_np = env.reset_selfplay(seed=seed)
    else:
        active_rival_policy = None
        next_obs_np, _ = env.reset(seed=seed)
        next_rival_obs_np = None

    next_obs = torch.from_numpy(next_obs_np)
    next_done = torch.zeros(num_envs, dtype=torch.float32)

    def save_pt_checkpoint() -> None:
        if pt_path is None:
            return
        pt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = pt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "model_state_dict": agent.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "cumulative_steps": prior_steps + run_steps,
                "episodes_completed": episodes_completed,
                "checkpoint_version": checkpoint_version,
                "history": history[-80:],
            },
            tmp_pt,
        )
        os.replace(tmp_pt, pt_path)

    def write_stats(status: str, sps: int, mean_rew: float, mean_mass: float) -> None:
        if stats_path is None:
            return
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": status,
            "update": update,
            "num_updates": num_updates,
            "global_step": prior_steps + run_steps,
            "total_timesteps": prior_steps + total_timesteps,
            "sps": sps,
            "mean_reward": round(mean_rew, 5),
            "mean_mass": round(mean_mass, 2),
            "episodes_completed": episodes_completed,
            "checkpoint_version": checkpoint_version,
            "updated_at": time.time(),
            "history": history[-80:],
        }
        tmp = stats_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, stats_path)

    for update in range(1, num_updates + 1):
        ep_masses: list[float] = []
        for step in range(num_steps):
            run_steps += num_envs
            obs_buf[step] = next_obs
            done_buf[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                val_buf[step] = value
            act_buf[step] = action
            logprob_buf[step] = logprob

            # Map raw action to env contract: steer in [-1, 1], boost logit as-is.
            env_action = action.numpy().copy()
            env_action[:, 0] = np.tanh(env_action[:, 0])

            if selfplay_rivals > 0 and active_rival_policy is not None and next_rival_obs_np is not None:
                with torch.no_grad():
                    r_flat = torch.from_numpy(next_rival_obs_np.reshape(-1, obs_dim))
                    r_raw = active_rival_policy(r_flat)
                    r_steer = torch.tanh(r_raw[:, 0:1])
                    r_boost = r_raw[:, 1:2]
                    rival_act = (
                        torch.cat([r_steer, r_boost], dim=1)
                        .numpy()
                        .reshape(num_envs, selfplay_rivals, 2)
                    )
                obs_np, next_rival_obs_np, reward_np, term_np, trunc_np, infos = env.step_selfplay(
                    env_action, rival_act
                )
            else:
                obs_np, reward_np, term_np, trunc_np, infos = env.step(env_action)

            done_mask = np.logical_or(term_np, trunc_np)
            if np.any(done_mask):
                finished = infos["final_mass"][done_mask]
                episodes_completed += int(finished.size)
                ep_masses.extend(float(m) for m in finished)

            rew_buf[step] = torch.from_numpy(reward_np)
            next_obs = torch.from_numpy(obs_np)
            next_done = torch.from_numpy(done_mask.astype(np.float32))

        with torch.no_grad():
            next_value = agent.get_value(next_obs)
            advantages = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(num_envs, dtype=torch.float32)
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_nonterminal = 1.0 - next_done
                    next_values = next_value
                else:
                    next_nonterminal = 1.0 - done_buf[t + 1]
                    next_values = val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_values * next_nonterminal - val_buf[t]
                last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

        b_obs = obs_buf.reshape(-1, obs_dim)
        b_logprobs = logprob_buf.reshape(-1)
        b_actions = act_buf.reshape(-1, act_dim)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        inds = np.arange(batch_size)
        for _ in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = inds[start : start + minibatch_size]
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                mb_adv = b_advantages[mb_inds]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        elapsed = max(1e-6, time.perf_counter() - start_time)
        sps = int(run_steps / elapsed)
        total_steps_so_far = prior_steps + run_steps
        mean_rew = rew_buf.mean().item()
        mean_mass = float(np.mean(ep_masses)) if ep_masses else float(np.mean(infos["final_mass"]))
        history.append(
            {
                "step": total_steps_so_far,
                "reward": round(mean_rew, 5),
                "mass": round(mean_mass, 2),
                "sps": sps,
            }
        )

        if update == 1 or update == num_updates or update % max(1, num_updates // 5) == 0:
            print(
                f"[update {update}/{num_updates}] total_steps={total_steps_so_far:,} "
                f"sps={sps} mean_step_reward={mean_rew:.4f} mean_mass={mean_mass:.1f}",
                flush=True,
            )

        if selfplay_rivals > 0:
            if update % max(1, pool_update_every) == 0:
                opponent_pool.append(copy.deepcopy(agent.actor).eval())
                if len(opponent_pool) > pool_size:
                    opponent_pool.pop(0)
            # Sample a frozen opponent snapshot from the pool (50% latest, 50% historical).
            if np.random.random() < 0.5:
                active_rival_policy = opponent_pool[-1]
            else:
                active_rival_policy = opponent_pool[np.random.randint(0, len(opponent_pool))]

        if export_onnx is not None and checkpoint_every > 0 and update % checkpoint_every == 0:
            export_policy_to_onnx(agent, export_onnx)
            checkpoint_version += 1
            save_pt_checkpoint()
            print(f"[checkpoint] updated {export_onnx} & {pt_path} at step {total_steps_so_far:,}", flush=True)

        write_stats("training", sps, mean_rew, mean_mass)

    if export_onnx is not None:
        out_path = export_policy_to_onnx(agent, export_onnx)
        checkpoint_version += 1
        save_pt_checkpoint()
        elapsed = max(1e-6, time.perf_counter() - start_time)
        write_stats("completed", int(run_steps / elapsed), rew_buf.mean().item(), mean_mass)
        print(f"Exported trained policy to {out_path} (checkpoint saved to {pt_path})")

    return agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Slither.io PPO bot and export to ONNX")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--ent-coef", type=float, default=0.006)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-onnx", type=str, default="models/slither_ppo.onnx")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Atomically export `.onnx` and `.pt` every N updates for live server hot-reload (0 disables)",
    )
    parser.add_argument(
        "--selfplay-rivals",
        type=int,
        default=8,
        help="Number of self-play neural rivals per arena (0 disables self-play)",
    )
    parser.add_argument(
        "--min-bots",
        type=int,
        default=3,
        help="Number of heuristic bots per arena",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=9000,
        help="Maximum ticks per episode (9000 = 5 minutes at 30 Hz)",
    )
    parser.add_argument(
        "--arena-radius",
        type=float,
        default=2000.0,
        help="Arena radius in world units",
    )
    parser.add_argument(
        "--target-pellets",
        type=int,
        default=220,
        help="Target ambient pellet count",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from random weights instead of resuming from an existing `.pt` checkpoint",
    )
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="Reset Adam optimizer state when resuming (recommended after changing reward shaping)",
    )
    args = parser.parse_args()

    train_ppo(
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        total_timesteps=args.total_timesteps,
        learning_rate=args.lr,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        seed=args.seed,
        export_onnx=args.export_onnx,
        checkpoint_every=args.checkpoint_every,
        resume=not args.fresh,
        reset_optimizer=args.reset_optimizer,
        selfplay_rivals=args.selfplay_rivals,
        min_bots=args.min_bots,
        max_steps=args.max_steps,
        arena_radius=args.arena_radius,
        target_pellets=args.target_pellets,
    )


if __name__ == "__main__":
    main()
