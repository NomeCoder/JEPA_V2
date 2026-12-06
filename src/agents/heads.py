"""Actor and Critic policy heads shared by Agent A and Agent B."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def ortho_init_(layer: nn.Linear, gain: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCriticHeads(nn.Module):
    """MLP actor (6 action logits) and critic (scalar value) heads."""

    def __init__(
        self,
        in_dim: int,
        num_actions: int = 6,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            ortho_init_(nn.Linear(in_dim, hidden_dim)),
            nn.Tanh(),
            ortho_init_(nn.Linear(hidden_dim, num_actions), gain=0.01),
        )
        self.critic = nn.Sequential(
            ortho_init_(nn.Linear(in_dim, hidden_dim)),
            nn.Tanh(),
            ortho_init_(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return logits, value
