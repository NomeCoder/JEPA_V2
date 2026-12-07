"""Agent B: Joint-Embedding Predictive Architecture (JEPA) RL Agent.

Follows docs/jepa_notes.md and papers/2606.00133v1.pdf (LeCun 2022, I-JEPA, V-JEPA, V-JEPA 2-AC):
- Same PatchTokenizer and Pre-LN Transformer blocks as Agent A (no CNN, no RNN).
- Context encoder f_theta -> latent z_t and spatial patch latents p_t.
- Stop-gradient EMA target encoder f_theta_bar (cosine momentum 0.996 -> 1.0).
- Action-conditioned transformer predictor g_phi predicting future target latents z_bar_{t+1..t+H}.
- Switchable spatial block masking over the 3x3 patch grid predicting masked target patch latents.
- Strictly NO pixel or observation reconstruction.
- Collapse prevention via EMA + stop-grad + LayerNorm targets + optional VICReg variance floor.
- Policy actor/critic reads concat(z_t, imagination_summary) from parallel candidate-action rollouts.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from src.agents.heads import ActorCriticHeads
from src.agents.tokenizer import PatchTokenizer, PreLNTransformerBlock


class JEPAContextEncoder(nn.Module):
    """Patch tokenizer + causal Pre-LN Transformer backbone (used for both f_theta and EMA f_theta_bar)."""

    def __init__(
        self,
        obs_channels: int,
        obs_window: int,
        patch_size: int,
        scalar_dim: int,
        context_len: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        ffn_mult: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.context_len = context_len
        self.tokenizer = PatchTokenizer(
            obs_channels=obs_channels,
            obs_window=obs_window,
            patch_size=patch_size,
            scalar_dim=scalar_dim,
            d_model=d_model,
            n_heads=n_heads,
            max_context_len=max(context_len + 8, 40),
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

    def forward(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
        episode_ids: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
        mask_token: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (summary_seq (B, T, D), last_patch_latents (B, 9, D))."""
        b, t = grids.shape[:2]
        tokens = self.tokenizer(grids, scalars, patch_mask=patch_mask, mask_token=mask_token)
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

        summary_seq = x[:, :, -1, :]  # (B, T, D)
        last_patches = x[:, -1, :-1, :]  # (B, 9, D)
        return summary_seq, last_patches


class JEPAPredictor(nn.Module):
    """Lightweight action-conditioned transformer predictor g_phi for temporal & spatial JEPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        ffn_mult: int = 4,
        num_actions: int = 6,
        pred_horizon: int = 4,
        pred_context_steps: int = 4,
        num_patches: int = 9,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_actions = num_actions
        self.pred_horizon = pred_horizon
        self.pred_context_steps = pred_context_steps
        self.num_patches = num_patches

        self.action_emb = nn.Embedding(num_actions, d_model)
        self.ctx_pos_emb = nn.Parameter(torch.randn(1, pred_context_steps, d_model) * 0.02)
        self.horizon_pos_emb = nn.Parameter(torch.randn(1, pred_horizon, d_model) * 0.02)
        self.spatial_pos_emb = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
        self.spatial_mask_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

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
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Learned per-action projection compressing 6 imagined next-state latents -> (B, D)
        self.imag_gate = nn.Linear(d_model, 1)
        self.imag_proj = nn.Linear(d_model, d_model)

    def predict_temporal(
        self,
        z_ctx: torch.Tensor,
        actions: torch.Tensor,
        ctx_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict future target latents z_hat_{t+1..t+H}.

        Args:
            z_ctx: (B, K_c, D) context latent history ending at z_t.
            actions: (B, H) long tensor of future actions a_t..a_{t+H-1}.
            ctx_valid: optional (B, K_c) bool mask of valid context steps.

        Returns:
            z_hat: (B, H, D) predicted target latents.
        """
        b, kc, d = z_ctx.shape
        h = actions.shape[1]
        device = z_ctx.device

        ctx_tok = z_ctx + self.ctx_pos_emb[:, self.pred_context_steps - kc :, :]
        act_tok = self.action_emb(actions) + self.horizon_pos_emb[:, :h, :]
        seq = torch.cat([ctx_tok, act_tok], dim=1)  # (B, kc + h, D)
        total_len = kc + h

        # Causal mask over the whole sequence (context attends causally; step h attends to ctx + actions <= h)
        idx = torch.arange(total_len, device=device)
        causal = idx.unsqueeze(1) >= idx.unsqueeze(0)  # (L, L)

        if ctx_valid is not None:
            act_valid = torch.ones((b, h), dtype=torch.bool, device=device)
            all_valid = torch.cat([ctx_valid, act_valid], dim=1)  # (B, L)
            mask = causal.unsqueeze(0) & all_valid.unsqueeze(1)
            eye = torch.eye(total_len, dtype=torch.bool, device=device).unsqueeze(0)
            mask = (mask | eye).unsqueeze(1)
        else:
            mask = causal.unsqueeze(0).unsqueeze(0)

        x = seq
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        x = self.out_proj(self.out_norm(x[:, kc:, :]))
        return x

    def predict_spatial_masked(
        self,
        context_patches: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict masked patch representations from visible context patch embeddings.

        Args:
            context_patches: (B, 9, D) patch outputs from f_theta when masked patches were hidden.
            patch_mask: (B, 9) bool tensor where True = masked target patch.

        Returns:
            pred_patches: (B, 9, D) predictions (loss evaluated on masked positions).
        """
        b, n, d = context_patches.shape
        m = patch_mask.unsqueeze(-1)  # (B, 9, 1)
        queries = self.spatial_mask_query.expand(b, n, d)
        x = torch.where(m, queries, context_patches) + self.spatial_pos_emb
        for blk in self.blocks:
            x = blk(x, attn_mask=None)
        return self.out_proj(self.out_norm(x))

    def imagine_actions(
        self,
        z_ctx: torch.Tensor,
        ctx_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cheap parallel 1-step counterfactual imagination over all 6 candidate actions.

        Each candidate action token a in {0..5} attends to z_ctx and itself (using horizon_pos_emb[0]),
        matching the exact 1-step dynamics learned during temporal prediction.

        Returns:
            imag_summary: (B, D) attention-pooled imagination feature.
            imag_latents: (B, 6, D) per-action imagined next latents.
        """
        b, kc, d = z_ctx.shape
        device = z_ctx.device
        n_act = self.num_actions

        ctx_tok = z_ctx + self.ctx_pos_emb[:, self.pred_context_steps - kc :, :]
        all_acts = torch.arange(n_act, device=device).unsqueeze(0).expand(b, n_act)
        act_tok = self.action_emb(all_acts) + self.horizon_pos_emb[:, 0:1, :]
        seq = torch.cat([ctx_tok, act_tok], dim=1)  # (B, kc + 6, D)
        total_len = kc + n_act

        # Mask: context attends causally to context; each action attends to context + ONLY itself
        mask = torch.zeros((total_len, total_len), dtype=torch.bool, device=device)
        ctx_idx = torch.arange(kc, device=device)
        mask[:kc, :kc] = ctx_idx.unsqueeze(1) >= ctx_idx.unsqueeze(0)
        mask[kc:, :kc] = True
        for a in range(n_act):
            mask[kc + a, kc + a] = True

        if ctx_valid is not None:
            act_valid = torch.ones((b, n_act), dtype=torch.bool, device=device)
            all_valid = torch.cat([ctx_valid, act_valid], dim=1)
            b_mask = mask.unsqueeze(0) & all_valid.unsqueeze(1)
            eye = torch.eye(total_len, dtype=torch.bool, device=device).unsqueeze(0)
            attn_mask = (b_mask | eye).unsqueeze(1)
        else:
            attn_mask = mask.unsqueeze(0).unsqueeze(0)

        x = seq
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)
        imag_latents = self.out_proj(self.out_norm(x[:, kc:, :]))  # (B, 6, D)

        weights = F.softmax(self.imag_gate(imag_latents), dim=1)  # (B, 6, 1)
        pooled = (weights * imag_latents).sum(dim=1)  # (B, D)
        imag_summary = self.imag_proj(pooled)
        return imag_summary, imag_latents


class JEPAAgent(nn.Module):
    """Agent B: JEPA world model + PPO actor-critic acting on [z_t, imagination_summary]."""

    agent_type: str = "jepa"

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
        n_layers: int = 3,
        predictor_layers: int = 1,
        ffn_mult: int = 4,
        predictor_ffn_mult: int = 2,
        dropout: float = 0.0,
        pred_horizon: int = 4,
        pred_context_steps: int = 4,
        ema_momentum_start: float = 0.996,
        ema_momentum_end: float = 1.0,
        jepa_loss_type: str = "smooth_l1",
        use_spatial_masking: bool = True,
        spatial_loss_weight: float = 0.5,
        vicreg_var_weight: float = 0.1,
        vicreg_cov_weight: float = 0.01,
        vicreg_std_target: float = 0.5,
        stop_rl_grad_to_encoder: bool = False,
        use_imagination: bool = True,
        use_ema: bool = True,
    ) -> None:
        super().__init__()
        self.context_len = context_len
        self.d_model = d_model
        self.num_actions = num_actions
        self.pred_horizon = pred_horizon
        self.pred_context_steps = min(pred_context_steps, context_len)
        self.ema_momentum_start = ema_momentum_start
        self.ema_momentum_end = ema_momentum_end
        self.jepa_loss_type = jepa_loss_type
        self.use_spatial_masking = use_spatial_masking
        self.spatial_loss_weight = spatial_loss_weight
        self.vicreg_var_weight = vicreg_var_weight
        self.vicreg_cov_weight = vicreg_cov_weight
        self.vicreg_std_target = vicreg_std_target
        self.stop_rl_grad_to_encoder = stop_rl_grad_to_encoder
        self.use_imagination = use_imagination
        self.use_ema = use_ema

        # Online context encoder f_theta
        self.context_encoder = JEPAContextEncoder(
            obs_channels=obs_channels,
            obs_window=obs_window,
            patch_size=patch_size,
            scalar_dim=scalar_dim,
            context_len=context_len,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            ffn_mult=ffn_mult,
            dropout=dropout,
        )

        # EMA target encoder f_theta_bar (no gradients)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # Mask token used inside context encoder during spatial block masking
        self.encoder_mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Action-conditioned predictor g_phi
        self.predictor = JEPAPredictor(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=predictor_layers,
            ffn_mult=predictor_ffn_mult,
            num_actions=num_actions,
            pred_horizon=pred_horizon,
            pred_context_steps=self.pred_context_steps,
            num_patches=self.context_encoder.tokenizer.num_patches,
            dropout=dropout,
        )

        # Policy heads read concat(z_t, imagination_summary) (2*d_model) or z_t only (d_model)
        self.heads = ActorCriticHeads(
            in_dim=(2 * d_model) if self.use_imagination else d_model,
            num_actions=num_actions,
            hidden_dim=d_model,
        )

        # Precompute the 4 contiguous 2x2 spatial block masks on a 3x3 patch grid
        block_masks = []
        for r0 in (0, 1):
            for c0 in (0, 1):
                m = torch.zeros(9, dtype=torch.bool)
                for dr in (0, 1):
                    for dc in (0, 1):
                        m[(r0 + dr) * 3 + (c0 + dc)] = True
                block_masks.append(m)
        self.register_buffer("_block_masks_2x2", torch.stack(block_masks, dim=0))  # (4, 9)

    @torch.no_grad()
    def update_target_encoder(self, progress: float) -> float:
        """EMA update of target encoder f_theta_bar (or hard copy when use_ema=False)."""
        if not self.use_ema:
            for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
                p_tgt.data.copy_(p_ctx.data)
            return 0.0
        p = max(0.0, min(1.0, float(progress)))
        # Cosine schedule from ema_momentum_start -> ema_momentum_end
        tau = self.ema_momentum_end - 0.5 * (self.ema_momentum_end - self.ema_momentum_start) * (
            1.0 + math.cos(math.pi * p)
        )
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=1.0 - tau)
        return tau

    def get_latent(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return context latent z_t of shape (B, D) (used by probes and diagnostics)."""
        summary_seq, _ = self.context_encoder(grids, scalars, valid_steps=valid_steps)
        return summary_seq[:, -1, :]

    def _policy_features(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute concat([z_t, imagination_summary]) (or z_t if use_imagination=False)."""
        if self.stop_rl_grad_to_encoder:
            with torch.no_grad():
                summary_seq, _ = self.context_encoder(grids, scalars, valid_steps=valid_steps)
                z_t = summary_seq[:, -1, :]
                if self.use_imagination:
                    kc = min(self.pred_context_steps, summary_seq.shape[1])
                    z_ctx = summary_seq[:, -kc:, :]
                    ctx_valid = valid_steps[:, -kc:] if valid_steps is not None else None
                    imag_summary, _ = self.predictor.imagine_actions(z_ctx, ctx_valid=ctx_valid)
                    feat = torch.cat([z_t, imag_summary], dim=-1)
                else:
                    feat = z_t
            return feat.detach(), z_t.detach()

        summary_seq, _ = self.context_encoder(grids, scalars, valid_steps=valid_steps)
        z_t = summary_seq[:, -1, :]
        if self.use_imagination:
            kc = min(self.pred_context_steps, summary_seq.shape[1])
            z_ctx = summary_seq[:, -kc:, :]
            ctx_valid = valid_steps[:, -kc:] if valid_steps is not None else None
            imag_summary, _ = self.predictor.imagine_actions(z_ctx, ctx_valid=ctx_valid)
            feat = torch.cat([z_t, imag_summary], dim=-1)
        else:
            feat = z_t
        return feat, z_t

    def forward(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat, z_t = self._policy_features(grids, scalars, valid_steps)
        logits, value = self.heads(feat)
        return logits, value, z_t

    def act(
        self,
        grids: torch.Tensor,
        scalars: torch.Tensor,
        valid_steps: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        """Causal chunk evaluation: encode (B, T, ...) once, imagine for steps [eval_start:T], return PPO outputs."""
        b, t = grids.shape[:2]
        grad_ctx = torch.no_grad() if self.stop_rl_grad_to_encoder else torch.enable_grad()
        with grad_ctx:
            summary_seq, _ = self.context_encoder(grids, scalars, episode_ids=episode_ids)  # (B, T, D)
            z_eval = summary_seq[:, eval_start:, :]
            if self.use_imagination:
                s = t - eval_start
                kc = min(self.pred_context_steps, eval_start + 1)
                z_ctx_list = []
                v_ctx_list = []
                for idx in range(eval_start, t):
                    st = idx - kc + 1
                    z_slice = summary_seq[:, st : idx + 1, :]  # (B, kc, D)
                    cur_ep = episode_ids[:, idx : idx + 1]
                    v_slice = (episode_ids[:, st : idx + 1] == cur_ep) & (episode_ids[:, st : idx + 1] >= 0)
                    z_ctx_list.append(z_slice)
                    v_ctx_list.append(v_slice)

                z_ctx_all = torch.stack(z_ctx_list, dim=1).reshape(b * s, kc, self.d_model)
                v_ctx_all = torch.stack(v_ctx_list, dim=1).reshape(b * s, kc)
                imag_all, _ = self.predictor.imagine_actions(z_ctx_all, ctx_valid=v_ctx_all)
                imag_seq = imag_all.reshape(b, s, self.d_model)
                feat = torch.cat([z_eval, imag_seq], dim=-1)
            else:
                feat = z_eval

        if self.stop_rl_grad_to_encoder:
            feat = feat.detach()
        logits, value = self.heads(feat)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value

    def _pred_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Target normalization (LayerNorm over feature dim) matching I-JEPA / V-JEPA
        target_norm = F.layer_norm(target, (self.d_model,))
        if self.jepa_loss_type == "mse":
            return F.mse_loss(pred, target_norm, reduction="none").mean(dim=-1)
        return F.smooth_l1_loss(pred, target_norm, reduction="none").mean(dim=-1)

    def _vicreg_loss(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """VICReg variance + optional covariance regularizer to prevent latent collapse."""
        # z: (N, D)
        eps = 1e-4
        std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
        var_loss = F.relu(self.vicreg_std_target - std).mean()

        if self.vicreg_cov_weight > 0.0 and z.shape[0] > 1:
            z_centered = z - z.mean(dim=0, keepdim=True)
            cov = (z_centered.T @ z_centered) / float(z.shape[0] - 1)
            off_diag = cov - torch.diag(torch.diag(cov))
            cov_loss = (off_diag.pow(2).sum()) / float(self.d_model)
        else:
            cov_loss = z.new_zeros(())
        return var_loss, cov_loss

    def compute_jepa_loss(
        self,
        ctx_grids: torch.Tensor,
        ctx_scalars: torch.Tensor,
        ctx_valid: torch.Tensor,
        future_actions: torch.Tensor,
        target_grids: torch.Tensor,
        target_scalars: torch.Tensor,
        target_valid: torch.Tensor,
        future_step_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total JEPA latent-prediction loss (temporal + optional spatial + VICReg).

        Args:
            ctx_grids: (B, K, C, 9, 9) context observation windows ending at step t.
            ctx_scalars: (B, K, 12) context scalar windows ending at step t.
            ctx_valid: (B, K) bool mask for context window.
            future_actions: (B, H) long tensor of actions a_t .. a_{t+H-1}.
            target_grids: (B, H, K_t, C, 9, 9) or (B, K + H, C, 9, 9) — here we pass the
                unified full clip `(B, K + H, C, 9, 9)` via target_grids for efficiency!
                Specifically:
                - `target_grids`: (B, K + H, C, 9, 9)
                - `target_scalars`: (B, K + H, 12)
                - `target_valid`: (B, K + H) bool mask (valid steps in the same episode)
            future_step_mask: (B, H) bool mask where True = step t+h is in same episode as t.

        Returns:
            total_jepa_loss: scalar tensor with gradients into f_theta and g_phi.
            metrics: dict of float diagnostics (temporal loss, spatial loss, latent stds).
        """
        b, k = ctx_grids.shape[:2]
        h = future_actions.shape[1]
        device = ctx_grids.device

        # 1. Online context encoding of window ending at step t
        summary_seq, _ = self.context_encoder(ctx_grids, ctx_scalars, valid_steps=ctx_valid)
        z_t = summary_seq[:, -1, :]  # (B, D)
        kc = min(self.pred_context_steps, k)
        z_ctx = summary_seq[:, -kc:, :]
        z_ctx_valid = ctx_valid[:, -kc:]

        # 2. Target encoder (stop-gradient EMA) over the full clip [t-K+1 .. t+H]
        # Note: target_encoder has block-causal attention, so step t+h's target latent
        # sees only steps <= t+h! We slice up to max_context_len if K+H > max_context_len.
        with torch.no_grad():
            full_len = target_grids.shape[1]
            max_len = self.target_encoder.tokenizer.max_context_len
            if full_len > max_len:
                # Trim oldest context steps so length <= max_len while keeping all H future steps
                trim = full_len - max_len
                tg = target_grids[:, trim:]
                ts = target_scalars[:, trim:]
                tv = target_valid[:, trim:]
            else:
                tg, ts, tv = target_grids, target_scalars, target_valid
            tgt_summary_seq, _ = self.target_encoder(tg, ts, valid_steps=tv)
            z_bar_future = tgt_summary_seq[:, -h:, :]  # (B, H, D)

            # Also get unmasked target patch latents for current step t if spatial masking is on
            if self.use_spatial_masking:
                _, tgt_patches_t = self.target_encoder(ctx_grids, ctx_scalars, valid_steps=ctx_valid)

        # 3. Temporal action-conditioned latent prediction loss
        z_hat_future = self.predictor.predict_temporal(z_ctx, future_actions, ctx_valid=z_ctx_valid)
        temp_err = self._pred_loss(z_hat_future, z_bar_future)  # (B, H)
        valid_f = future_step_mask.float()
        denom = valid_f.sum().clamp_min(1.0)
        temp_loss = (temp_err * valid_f).sum() / denom

        # 4. Spatial block masking latent prediction loss (I-JEPA / V-JEPA style)
        if self.use_spatial_masking:
            block_idx = torch.randint(0, 4, (b,), device=device)
            patch_mask = self._block_masks_2x2[block_idx]  # (B, 9) bool
            _, masked_ctx_patches = self.context_encoder(
                ctx_grids,
                ctx_scalars,
                valid_steps=ctx_valid,
                patch_mask=patch_mask,
                mask_token=self.encoder_mask_token,
            )
            pred_patches = self.predictor.predict_spatial_masked(masked_ctx_patches, patch_mask)
            sp_err = self._pred_loss(pred_patches, tgt_patches_t)  # (B, 9)
            sp_mask_f = patch_mask.float()
            spatial_loss = (sp_err * sp_mask_f).sum() / sp_mask_f.sum().clamp_min(1.0)
        else:
            spatial_loss = z_t.new_zeros(())

        # 5. Collapse prevention (VICReg variance + covariance safety net)
        var_loss, cov_loss = self._vicreg_loss(z_t)

        total_loss = (
            temp_loss
            + self.spatial_loss_weight * spatial_loss
            + self.vicreg_var_weight * var_loss
            + self.vicreg_cov_weight * cov_loss
        )

        # Collapse diagnostics: per-dimension std across the batch
        with torch.no_grad():
            dim_std = z_t.std(dim=0, unbiased=False)
            metrics = {
                "jepa_loss": float(total_loss.item()),
                "jepa_temp_loss": float(temp_loss.item()),
                "jepa_spatial_loss": float(spatial_loss.item()),
                "jepa_var_loss": float(var_loss.item()),
                "latent_std_mean": float(dim_std.mean().item()),
                "latent_std_min": float(dim_std.min().item()),
                "latent_std_max": float(dim_std.max().item()),
            }

        return total_loss, metrics

    def parameter_counts(self) -> Dict[str, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        ema_params = sum(p.numel() for p in self.target_encoder.parameters())
        return {"trainable": trainable, "total": total, "ema_target": ema_params}
