"""Fast Behavior Cloning (Imitation Learning) warm-start from `slither-core`'s heuristic bots.

Collects expert `(obs, [steer_norm, boost_01])` trajectories directly in Rust (`rayon`),
trains `ActorCritic` with supervised MSE + BCEWithLogits loss (~20-30s on CPU), and saves:
  - `models/slither_ppo.pt` (ready for clean PPO fine-tuning via `rl/train_ppo.py`)
  - `models/slither_ppo.onnx` (immediately hot-reloaded into `slither-server`)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import slither_py
from policy import ActorCritic, OnnxActorWrapper, export_policy_to_onnx


def pretrain_bc(
    num_samples: int = 250_000,
    epochs: int = 16,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    seed: int = 42,
    export_onnx: str | Path = "models/slither_ppo.onnx",
) -> ActorCritic:
    np.random.seed(seed)
    torch.manual_seed(seed)

    t0 = time.perf_counter()
    print(f"[BC] Collecting {num_samples:,} expert heuristic samples in Rust...", flush=True)
    obs_np, act_np = slither_py.collect_heuristic_demos(num_samples=num_samples, num_worlds=16, seed=seed)
    collect_s = time.perf_counter() - t0
    boost_rate = float(np.mean(act_np[:, 1])) * 100.0
    print(
        f"[BC] Collected {obs_np.shape[0]:,} samples in {collect_s:.2f}s "
        f"(expert boost rate={boost_rate:.2f}%)",
        flush=True,
    )

    obs_t = torch.from_numpy(obs_np)
    steer_t = torch.from_numpy(act_np[:, 0])
    boost_t = torch.from_numpy(act_np[:, 1])

    # 95/5 train/val split
    n = obs_t.shape[0]
    perm = torch.randperm(n)
    val_n = max(2048, n // 20)
    val_idx, train_idx = perm[:val_n], perm[val_n:]

    model = ActorCritic(obs_dim=obs_t.shape[1], act_dim=2)
    # Initialize exploration logstd lower so PPO fine-tuning refines cleanly around the BC policy.
    with torch.no_grad():
        model.actor_logstd.fill_(-0.9)

    optimizer = optim.Adam(model.actor.parameters(), lr=lr)
    mse = nn.MSELoss()
    # Mild positive weight on boost since expert boosts selectively (~2-8% of ticks).
    pos_weight = torch.tensor([min(8.0, max(1.0, (100.0 - boost_rate) / max(boost_rate, 1.0) * 0.35))])
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_n = train_idx.shape[0]
    for epoch in range(1, epochs + 1):
        model.train()
        order = train_idx[torch.randperm(train_n)]
        total_loss = 0.0
        batches = 0

        for start in range(0, train_n, batch_size):
            idx = order[start : start + batch_size]
            raw = model.actor(obs_t[idx])
            pred_steer = torch.tanh(raw[:, 0])
            pred_boost_logit = raw[:, 1]

            loss_steer = mse(pred_steer, steer_t[idx])
            loss_boost = bce(pred_boost_logit, boost_t[idx])
            loss = loss_steer + 0.35 * loss_boost

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1

        if epoch == 1 or epoch == epochs or epoch % 4 == 0:
            model.eval()
            with torch.no_grad():
                v_raw = model.actor(obs_t[val_idx])
                v_steer_mae = torch.mean(torch.abs(torch.tanh(v_raw[:, 0]) - steer_t[val_idx])).item()
                v_boost_acc = (
                    ((v_raw[:, 1] > 0.0).float() == boost_t[val_idx]).float().mean().item() * 100.0
                )
            print(
                f"[BC epoch {epoch:2d}/{epochs}] train_loss={total_loss / batches:.4f} "
                f"val_steer_MAE={v_steer_mae:.4f} val_boost_acc={v_boost_acc:.1f}%",
                flush=True,
            )

    # Sanity check on empty open space (must fly straight with boost OFF!).
    wrapper = OnnxActorWrapper(model.actor).eval()
    empty_obs = np.zeros((1, obs_t.shape[1]), dtype=np.float32)
    empty_obs[0, 0:72:3] = 1.0
    empty_obs[0, 1:72:3] = 1.0
    empty_obs[0, 72:80] = [0.0, 0.06, 1.0, 0.7, 1.0, 0.0, 0.0, 0.5]
    # Mark all tracked enemy slots as max distance (1.0 = no enemy nearby).
    for off in range(80, obs_t.shape[1], 6):
        empty_obs[0, off] = 1.0
    with torch.no_grad():
        empty_out = wrapper(torch.from_numpy(empty_obs)).numpy()[0]
    print(
        f"[BC] Empty-space sanity check: steer={empty_out[0]:+.4f} (target ~0.0), "
        f"boost_logit={empty_out[1]:+.3f} (target < 0)",
        flush=True,
    )

    out_onnx = Path(export_onnx)
    export_policy_to_onnx(model, out_onnx)

    pt_path = out_onnx.with_suffix(".pt")
    tmp_pt = pt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "cumulative_steps": 0,
            "episodes_completed": 0,
            "checkpoint_version": 1,
            "history": [],
        },
        tmp_pt,
    )
    os.replace(tmp_pt, pt_path)

    total_s = time.perf_counter() - t0
    print(f"[BC] Done in {total_s:.1f}s -> saved {out_onnx} and {pt_path}", flush=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Behavior Cloning warm-start from heuristic bots")
    parser.add_argument("--samples", type=int, default=250_000)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-onnx", type=str, default="models/slither_ppo.onnx")
    args = parser.parse_args()

    pretrain_bc(
        num_samples=args.samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        export_onnx=args.export_onnx,
    )


if __name__ == "__main__":
    main()
