"""PyTorch Actor-Critic MLP policy and ONNX exporter compatible with `slither-server`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def _layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Compact MLP policy (`OBS_DIM -> 128 -> 128 -> 2`) for fast CPU PPO and <0.1ms ONNX inference."""

    def __init__(self, obs_dim: int = 80, act_dim: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.actor = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean = self.actor(x)
        action_std = torch.exp(self.actor_logstd.expand_as(action_mean))
        dist = Normal(action_mean, action_std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy, self.get_value(x)


class OnnxActorWrapper(nn.Module):
    """Deterministic inference wrapper exported to `.onnx` for `slither-server`'s `OnnxBotRunner`.

    Maps `[batch, 80] -> [batch, 2]` where:
    - `out[:, 0] = tanh(raw[:, 0])` in `[-1.0, 1.0]` (normalized steering delta)
    - `out[:, 1] = raw[:, 1]` (boost logit; `sigmoid(out[:, 1]) > 0.5` activates boost)
    """

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raw = self.actor(obs)
        steer = torch.tanh(raw[:, 0:1])
        boost_logit = raw[:, 1:2]
        return torch.cat([steer, boost_logit], dim=1)


def export_policy_to_onnx(model: ActorCritic, output_path: str | Path) -> Path:
    """Exports the deterministic actor of `model` atomically to a standalone `.onnx` file."""
    import os

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_suffix(out.suffix + ".tmp")

    wrapper = OnnxActorWrapper(model.actor).eval().cpu()
    dummy_obs = torch.zeros((1, model.obs_dim), dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_obs,),
        str(tmp_out),
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    os.replace(tmp_out, out)
    return out
