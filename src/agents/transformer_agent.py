"""Agent A: Pure Transformer RL policy (no CNN, no RNN/LSTM, RL objective only)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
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
        use_vicreg_aux: bool = False,
        vicreg_var_weight: float = 0.1,
        vicreg_cov_weight: float = 0.01,
        vicreg_std_target: float = 0.5,
    ) -> None:
        super().__init__()
        self.context_len = context_len
        self.d_model = d_model
        self.num_actions = num_actions
        self.use_vicreg_aux = use_vicreg_aux
        self.vicreg_var_weight = vicreg_var_weight
        self.vicreg_cov_weight = vicreg_cov_weight
        self.vicreg_std_target = vicreg_std_target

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

    def compute_vicreg_loss(self, z: torch.Tensor) -> torch.Tensor:
        """Auxiliary VICReg variance + covariance regularizer (control isolating VICReg from JEPA)."""
        z_flat = z.reshape(-1, self.d_model)
        eps = 1e-4
        std = torch.sqrt(z_flat.var(dim=0, unbiased=False) + eps)
        var_loss = F.relu(self.vicreg_std_target - std).mean()
        cov_loss = z_flat.new_tensor(0.0)
        if self.vicreg_cov_weight > 0.0 and z_flat.shape[0] > 1:
            zc = z_flat - z_flat.mean(dim=0, keepdim=True)
            cov = (zc.T @ zc) / float(z_flat.shape[0] - 1)
            off_diag = cov - torch.diag(torch.diag(cov))
            cov_loss = (off_diag**2).sum() / float(self.d_model)
        return self.vicreg_var_weight * var_loss + self.vicreg_cov_weight * cov_loss

    def evaluate_chunk(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        episode_ids: torch.Tensor,
        actions: torch.Tensor,
        eval_start: int,
        return_latents: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """Causal chunk evaluation: encode (B, T, ...) once and evaluate steps [eval_start : T]."""
        seq_latents = self.encode_sequence(grids, scalars, episode_ids=episode_ids)  # (B, T, D)
        z_eval = seq_latents[:, eval_start:, :]  # (B, S, D)
        logits, value = self.heads(z_eval)  # (B, S, 6), (B, S)
        dist = Categorical(logits=logits)
        if return_latents:
            return dist.log_prob(actions), dist.entropy(), value, z_eval
        return dist.log_prob(actions), dist.entropy(), value

    def parameter_counts(self) -> Dict[str, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable": trainable, "total": total}
