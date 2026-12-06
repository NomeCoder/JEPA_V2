"""Agent A: Pure Transformer RL policy (no CNN, no RNN/LSTM, RL objective only)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.agents.heads import ActorCriticHeads
from src.agents.tokenizer import PatchTokenizer, PreLNTransformerBlock


class PureTransformerAgent(nn.Module):
    """Agent A: Causal Pre-LN Transformer over K timesteps of 3x3 patches + scalar token."""

    agent_type: str = "transformer"

    def __init__(
        self,
        obs_channels: int = 6,
        obs_window: int = 9,
        patch_size: int = 3,
        scalar_dim: int = 12,
        num_actions: int = 6,
        context_len: int = 16,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ffn_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.context_len = context_len
        self.d_model = d_model
        self.num_actions = num_actions

        self.tokenizer = PatchTokenizer(
            obs_channels=obs_channels,
            obs_window=obs_window,
            patch_size=patch_size,
            scalar_dim=scalar_dim,
            d_model=d_model,
            n_heads=n_heads,
            max_context_len=max(context_len, 40),
        )
        self.blocks = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.heads = ActorCriticHeads(in_dim=d_model, num_actions=num_actions, hidden_dim=d_model)

    def encode_sequence(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
        episode_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode (B, T, C, 9, 9) + (B, T, S) -> per-step summary tokens (B, T, D)."""
        b, t = grids.shape[:2]
        tokens = self.tokenizer(grids, scalars)  # (B, T, 10, D)
        tps = self.tokenizer.tokens_per_step
        x = tokens.reshape(b, t * tps, self.d_model)
        attn_bias = self.tokenizer.build_attn_bias(
            num_steps=t,
            device=grids.device,
            valid_steps=valid_steps,
            episode_ids=episode_ids,
            max_lag=self.context_len,
        )

        for blk in self.blocks:
            x = blk(x, attn_mask=attn_bias)
        x = self.final_norm(x)
        x = x.reshape(b, t, tps, self.d_model)
        return x[:, :, -1, :]

    def get_latent(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return current step summary representation z_t of shape (B, D)."""
        seq_latents = self.encode_sequence(grids, scalars, valid_steps=valid_steps)
        return seq_latents[:, -1, :]

    def forward(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (action_logits, value, z_t) for the final step of each window."""
        z_t = self.get_latent(grids, scalars, valid_steps)
        logits, value = self.heads(z_t)
        return logits, value, z_t

    def act(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or take greedy) action and return (action, log_prob, entropy, value)."""
        logits, value, _ = self.forward(grids, scalars, valid_steps)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def evaluate_actions(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        actions: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log_prob, entropy, and value for single final-step samples."""
        logits, value, _ = self.forward(grids, scalars, valid_steps)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value

    def evaluate_chunk(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        episode_ids: torch.Tensor,
        actions: torch.Tensor,
        eval_start: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal chunk evaluation: encode (B, T, ...) once and evaluate steps [eval_start : T].

        Args:
            grids: (B, T, C, 9, 9) chunk observations.
            scalars: (B, T, 12) chunk scalars.
            episode_ids: (B, T) int64 episode IDs preventing cross-episode attention.
            actions: (B, T - eval_start) long actions for evaluated suffix.
            eval_start: index where PPO loss evaluation begins (preceded by causal warm-up).

        Returns:
            log_prob, entropy, value — each of shape (B, T - eval_start).
        """
        seq_latents = self.encode_sequence(grids, scalars, episode_ids=episode_ids)  # (B, T, D)
        z_eval = seq_latents[:, eval_start:, :]  # (B, S, D)
        logits, value = self.heads(z_eval)  # (B, S, 6), (B, S)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value

    def parameter_counts(self) -> Dict[str, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable": trainable, "total": total}
