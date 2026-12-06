"""Unit tests for Pure Transformer, JEPA architecture, parameter parity, and headless viz."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.agents.factory import build_agent
from src.agents.jepa_agent import JEPAAgent
from src.agents.transformer_agent import PureTransformerAgent
from src.viz.side_by_side import run_side_by_side


def _has_forbidden_layers(module: nn.Module) -> bool:
    forbidden = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.RNN, nn.LSTM, nn.GRU, nn.RNNBase)
    return any(isinstance(m, forbidden) for m in module.modules())


def test_no_conv_or_rnn_in_both_agents() -> None:
    """Neither Pure Transformer nor JEPA may contain any CNN or RNN layers."""
    a = PureTransformerAgent(d_model=64, n_heads=4, n_layers=4, ffn_mult=3)
    b = JEPAAgent(d_model=64, n_heads=4, n_layers=3, predictor_layers=1, ffn_mult=3)
    assert not _has_forbidden_layers(a), "Agent A contains forbidden Conv/RNN layer!"
    assert not _has_forbidden_layers(b), "Agent B contains forbidden Conv/RNN layer!"


def test_parameter_parity_within_10_percent() -> None:
    """Trainable parameter counts of Agent A and Agent B must be within 10% across configs."""
    for cfg_path in ("configs/smoke.yaml", "configs/experiment.yaml"):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        agent_a = build_agent(cfg, agent_type="transformer")
        agent_b = build_agent(cfg, agent_type="jepa")
        pa = agent_a.parameter_counts()["trainable"]
        pb = agent_b.parameter_counts()["trainable"]
        rel_diff = abs(pa - pb) / max(pa, pb)
        assert rel_diff <= 0.10, f"{cfg_path}: param diff {rel_diff:.2%} > 10% (A={pa}, B={pb})"

    # Also test full d_model=128 configs
    with open("configs/transformer.yaml", "r", encoding="utf-8") as f:
        ta_cfg = yaml.safe_load(f)
    with open("configs/jepa.yaml", "r", encoding="utf-8") as f:
        jb_cfg = yaml.safe_load(f)
    pa128 = build_agent(ta_cfg, agent_type="transformer").parameter_counts()["trainable"]
    pb128 = build_agent(jb_cfg, agent_type="jepa").parameter_counts()["trainable"]
    rel_diff128 = abs(pa128 - pb128) / max(pa128, pb128)
    assert rel_diff128 <= 0.10, f"d_model=128 param diff {rel_diff128:.2%} > 10% (A={pa128}, B={pb128})"


def test_jepa_ema_loss_decreases_and_no_collapse() -> None:
    """JEPA target encoder stays stop-grad, updates via EMA, loss drops, latents don't collapse."""
    torch.manual_seed(0)
    agent = JEPAAgent(
        d_model=48,
        n_heads=4,
        n_layers=2,
        predictor_layers=1,
        ffn_mult=2,
        context_len=6,
        pred_horizon=4,
        use_spatial_masking=True,
    )
    assert all(not p.requires_grad for p in agent.target_encoder.parameters())

    opt = torch.optim.AdamW([p for p in agent.parameters() if p.requires_grad], lr=2e-3)
    b, k, h = 16, 6, 4
    full_grids = (torch.rand(b, k + h, 6, 9, 9) > 0.5).float()
    full_scalars = torch.rand(b, k + h, 12)
    full_valid = torch.ones(b, k + h, dtype=torch.bool)
    actions = torch.randint(0, 6, (b, h))
    fmask = torch.ones(b, h, dtype=torch.bool)

    tgt_before = next(agent.target_encoder.parameters()).detach().clone()
    losses = []
    last_metrics = {}
    for step in range(8):
        loss, metrics = agent.compute_jepa_loss(
            ctx_grids=full_grids[:, :k],
            ctx_scalars=full_scalars[:, :k],
            ctx_valid=full_valid[:, :k],
            future_actions=actions,
            target_grids=full_grids,
            target_scalars=full_scalars,
            target_valid=full_valid,
            future_step_mask=fmask,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        agent.update_target_encoder(step / 8.0)
        losses.append(metrics["jepa_loss"])
        last_metrics = metrics

    tgt_after = next(agent.target_encoder.parameters()).detach().clone()
    assert not torch.allclose(tgt_before, tgt_after), "EMA target encoder did not update!"
    assert losses[-1] < losses[0], f"JEPA loss failed to decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert last_metrics["latent_std_mean"] > 0.2, f"Latents collapsed: std={last_metrics['latent_std_mean']}"
    assert last_metrics["latent_std_min"] > 0.05, f"Latent dim collapsed: min_std={last_metrics['latent_std_min']}"


def test_jepa_frozen_encoder_ablation() -> None:
    """When stop_rl_grad_to_encoder=True, PPO loss sends zero gradient to encoder/predictor."""
    agent = JEPAAgent(
        d_model=48,
        n_heads=4,
        n_layers=2,
        predictor_layers=1,
        ffn_mult=2,
        context_len=6,
        stop_rl_grad_to_encoder=True,
    )
    grids = torch.rand(4, 6, 6, 9, 9)
    scalars = torch.rand(4, 6, 12)
    valid = torch.ones(4, 6, dtype=torch.bool)
    actions = torch.randint(0, 6, (4,))

    lp, ent, val = agent.evaluate_actions(grids, scalars, actions, valid_steps=valid)
    rl_loss = -(lp.mean() + 0.01 * ent.mean()) + val.pow(2).mean()
    rl_loss.backward()

    for p in agent.context_encoder.parameters():
        assert p.grad is None, "RL gradient leaked into frozen context_encoder!"
    for p in agent.predictor.parameters():
        assert p.grad is None, "RL gradient leaked into frozen predictor!"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.heads.parameters())


def test_chunk_eval_matches_stepwise_eval() -> None:
    """Shift-invariant relative temporal bias guarantees chunked PPO matches stepwise rollout."""
    torch.manual_seed(0)
    b, k = 2, 8
    grids = torch.rand(b, k, 6, 9, 9)
    scalars = torch.rand(b, k, 12)
    ep_ids = torch.zeros(b, k, dtype=torch.long)
    actions = torch.randint(0, 6, (b, 4))

    for agent in (
        PureTransformerAgent(d_model=32, n_heads=4, n_layers=2, ffn_mult=2, context_len=k),
        JEPAAgent(d_model=32, n_heads=4, n_layers=2, predictor_layers=1, ffn_mult=2, context_len=k),
    ):
        agent.eval()
        with torch.no_grad():
            lp_chunk, _, v_chunk = agent.evaluate_chunk(grids, scalars, ep_ids, actions, eval_start=4)
            # Final step (index k-1) in chunk must exactly match stepwise evaluate_actions on full K window
            lp_step, _, v_step = agent.evaluate_actions(grids, scalars, actions[:, -1], valid_steps=torch.ones(b, k, dtype=torch.bool))
            assert torch.allclose(lp_chunk[:, -1], lp_step, atol=1e-5)
            assert torch.allclose(v_chunk[:, -1], v_step, atol=1e-5)


def test_headless_side_by_side_and_gif_recorder(tmp_path: Path) -> None:
    """Headless split-screen replay runs two agents on identical seed and writes a valid GIF."""
    out_gif = tmp_path / "test_replay.gif"
    info_a, info_b = run_side_by_side(
        ckpt_a="random",
        ckpt_b="bfs",
        seed=42,
        maze_size=11,
        num_enemies=1,
        num_guns=1,
        fog_of_war=True,
        record_path=str(out_gif),
        fps=6,
        cell_size=16,
        headless=True,
    )
    assert out_gif.exists() and out_gif.stat().st_size > 1000
    assert info_a["seed"] == 42 and info_b["seed"] == 42
    assert info_b["outcome"] in ("win", "death", "timeout")
