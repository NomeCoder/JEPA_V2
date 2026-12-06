"""Patch tokenizer and Pre-LN Transformer building blocks (strictly zero CNN / zero RNN)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchTokenizer(nn.Module):
    """Splits a 9x9xC egocentric grid into 9 non-overlapping 3x3 patches + 1 scalar token.

    Strictly uses reshape/permute + nn.Linear (no Conv2d / Conv1d / RNN).
    Outputs 10 tokens per timestep: [patch_0, ..., patch_8, scalar_summary].
    Uses learned spatial positional embeddings and learned shift-invariant relative
    temporal positional embeddings (so sliding-window rollout and chunked causal
    training match exactly).
    """

    def __init__(
        self,
        obs_channels: int = 6,
        obs_window: int = 9,
        patch_size: int = 3,
        scalar_dim: int = 12,
        d_model: int = 128,
        n_heads: int = 4,
        max_context_len: int = 32,
    ) -> None:
        super().__init__()
        if obs_window % patch_size != 0:
            raise ValueError(f"obs_window ({obs_window}) must be divisible by patch_size ({patch_size})")
        self.obs_channels = obs_channels
        self.obs_window = obs_window
        self.patch_size = patch_size
        self.grid_patches = obs_window // patch_size  # 3
        self.num_patches = self.grid_patches * self.grid_patches  # 9
        self.tokens_per_step = self.num_patches + 1  # 10 (9 patches + 1 scalar/summary token)
        self.patch_dim = obs_channels * patch_size * patch_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.max_context_len = max_context_len

        self.patch_proj = nn.Linear(self.patch_dim, d_model)
        self.scalar_proj = nn.Linear(scalar_dim, d_model)

        # Learned spatial positional embeddings (9 patches + 1 scalar/summary slot)
        self.spatial_pos_emb = nn.Parameter(torch.randn(1, 1, self.tokens_per_step, d_model) * 0.02)
        # Learned shift-invariant relative temporal positional bias (per head, per lag 0..max_context_len-1)
        self.rel_temporal_bias = nn.Parameter(torch.zeros(n_heads, max_context_len))
        # Learned CLS/summary bias added to the 10th token so it acts as the per-step summary token
        self.summary_bias = nn.Parameter(torch.zeros(1, 1, 1, d_model))

    def patchify(self, grid: torch.Tensor) -> torch.Tensor:
        """Convert (B, T, C, H, W) -> (B, T, num_patches, C * p * p) without convolutions."""
        b, t, c, h, w = grid.shape
        p = self.patch_size
        gh = h // p
        gw = w // p
        x = grid.reshape(b, t, c, gh, p, gw, p)
        x = x.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
        return x.reshape(b, t, gh * gw, c * p * p)

    def forward(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
        mask_token: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Tokenize sequence of observations -> (B, T, 10, D)."""
        b, t = grids.shape[:2]
        if t > self.max_context_len:
            raise ValueError(f"Sequence length {t} exceeds max_context_len {self.max_context_len}")

        patches = self.patchify(grids)  # (B, T, 9, patch_dim)
        patch_tokens = self.patch_proj(patches)  # (B, T, 9, D)

        if patch_mask is not None and mask_token is not None:
            last_patches = patch_tokens[:, -1]  # (B, 9, D)
            m = patch_mask.unsqueeze(-1)  # (B, 9, 1)
            mt = mask_token.expand(b, self.num_patches, self.d_model)
            last_patches = torch.where(m, mt, last_patches)
            if t == 1:
                patch_tokens = last_patches.unsqueeze(1)
            else:
                patch_tokens = torch.cat([patch_tokens[:, :-1], last_patches.unsqueeze(1)], dim=1)

        scalar_tokens = self.scalar_proj(scalars).unsqueeze(2) + self.summary_bias  # (B, T, 1, D)
        tokens = torch.cat([patch_tokens, scalar_tokens], dim=2)  # (B, T, 10, D)
        tokens = tokens + self.spatial_pos_emb
        return tokens

    def build_attn_bias(
        self,
        num_steps: int,
        device: torch.device,
        valid_steps: Optional[torch.Tensor] = None,
        episode_ids: Optional[torch.Tensor] = None,
        max_lag: Optional[int] = None,
    ) -> torch.Tensor:
        """Build float attention bias (B or 1, H, L, L) combining block-causal mask + relative temporal bias.

        Supports:
          - `valid_steps`: (B, T) bool mask (True = valid step in current episode).
          - `episode_ids`: (B, T) int64 episode IDs (query attends only to same episode_id >= 0).
          - `max_lag`: optional maximum temporal lookback window (default `num_steps - 1`).
        """
        tps = self.tokens_per_step
        seq_len = num_steps * tps
        step_ids = torch.arange(num_steps, device=device).repeat_interleave(tps)  # (L,)
        lag = step_ids.unsqueeze(1) - step_ids.unsqueeze(0)  # (L, L), >=0 is causal
        if max_lag is None:
            allowed = lag >= 0
        else:
            allowed = (lag >= 0) & (lag < max_lag)

        clamped_lag = lag.clamp(0, self.max_context_len - 1)
        rel_bias = self.rel_temporal_bias[:, clamped_lag]  # (H, L, L)

        if episode_ids is not None:
            # episode_ids: (B, T)
            b = episode_ids.shape[0]
            ep_tok = episode_ids.repeat_interleave(tps, dim=1)  # (B, L)
            same_ep = (ep_tok.unsqueeze(2) == ep_tok.unsqueeze(1)) & (ep_tok.unsqueeze(1) >= 0)
            mask = allowed.unsqueeze(0) & same_ep  # (B, L, L)
        elif valid_steps is not None:
            b = valid_steps.shape[0]
            valid_tok = valid_steps.repeat_interleave(tps, dim=1)  # (B, L)
            mask = allowed.unsqueeze(0) & valid_tok.unsqueeze(1)  # (B, L, L)
        else:
            b = 1
            mask = allowed.unsqueeze(0)  # (1, L, L)

        # Diagonal always allowed so padded query rows never produce NaN softmax
        eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
        mask = mask | eye  # (B, L, L)

        bias = rel_bias.unsqueeze(0).expand(b, self.n_heads, seq_len, seq_len).clone()
        bias.masked_fill_(~mask.unsqueeze(1), float("-inf"))
        return bias


class PreLNTransformerBlock(nn.Module):
    """Standard Pre-LayerNorm Multi-Head Self-Attention + GELU FFN block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * ffn_mult)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply Pre-LN Transformer block.

        Args:
            x: (B, L, D)
            attn_mask: optional boolean mask OR float additive bias broadcastable to (B, H, L, L).
        """
        b, seq_len, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(b, seq_len, d)
        x = x + self.drop(self.out_proj(attn_out))

        h2 = self.norm2(x)
        ffn_out = self.fc2(self.drop(F.gelu(self.fc1(h2))))
        x = x + self.drop(ffn_out)
        return x


def build_block_causal_mask(
    num_steps: int,
    tokens_per_step: int,
    valid_steps: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Boolean block-causal mask helper retained for backwards compatibility."""
    seq_len = num_steps * tokens_per_step
    step_ids = torch.arange(num_steps, device=device).repeat_interleave(tokens_per_step)
    causal = step_ids.unsqueeze(1) >= step_ids.unsqueeze(0)
    if valid_steps is None:
        return causal.unsqueeze(0).unsqueeze(0)
    valid_tok = valid_steps.repeat_interleave(tokens_per_step, dim=1)
    mask = causal.unsqueeze(0) & valid_tok.unsqueeze(1)
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    return (mask | eye).unsqueeze(1)
