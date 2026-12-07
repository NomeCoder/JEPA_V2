"""Agent factory, checkpoint loader, and sliding-window observation history buffer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from src.agents.jepa_agent import JEPAAgent
from src.agents.transformer_agent import PureTransformerAgent
from src.env.game_env import EnvConfig


class ObsHistoryBuffer:
    """Per-environment sliding window buffer of the last K observations.

    Right-aligned: newest observation is always at index K - 1.
    Tracks valid episode length per env so attention never crosses episode resets.
    """

    def __init__(
        self,
        num_envs: int,
        context_len: int,
        obs_channels: int = 6,
        obs_window: int = 9,
        scalar_dim: int = 12,
    ) -> None:
        self.num_envs = int(num_envs)
        self.context_len = int(context_len)
        self.obs_channels = int(obs_channels)
        self.obs_window = int(obs_window)
        self.scalar_dim = int(scalar_dim)
        self.reset_all()

    def reset_all(self) -> None:
        self.grids = np.zeros(
            (self.num_envs, self.context_len, self.obs_channels, self.obs_window, self.obs_window),
            dtype=np.float32,
        )
        self.scalars = np.zeros((self.num_envs, self.context_len, self.scalar_dim), dtype=np.float32)
        self.valid = np.zeros((self.num_envs, self.context_len), dtype=bool)

    def reset_env(self, idx: int) -> None:
        self.grids[idx].fill(0.0)
        self.scalars[idx].fill(0.0)
        self.valid[idx].fill(False)

    def push(
        self,
        grids: np.ndarray,
        scalars: np.ndarray,
        dones: Optional[np.ndarray] = None,
    ) -> None:
        """Append new step observations (N, C, 9, 9) and (N, 12).

        If `dones[i]` is True, env i's buffer is cleared before pushing the new episode's initial obs.
        """
        if dones is not None:
            for i in range(self.num_envs):
                if dones[i]:
                    self.reset_env(i)

        if self.context_len > 1:
            self.grids[:, :-1] = self.grids[:, 1:]
            self.scalars[:, :-1] = self.scalars[:, 1:]
            self.valid[:, :-1] = self.valid[:, 1:]

        self.grids[:, -1] = grids
        self.scalars[:, -1] = scalars
        self.valid[:, -1] = True

    def as_tensors(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.grids).to(device),
            torch.from_numpy(self.scalars).to(device),
            torch.from_numpy(self.valid).to(device),
        )


def build_agent(
    cfg: Dict[str, Any],
    agent_type: Optional[str] = None,
    env_cfg: Optional[EnvConfig] = None,
) -> Union[PureTransformerAgent, JEPAAgent]:
    """Build Agent A (transformer) or Agent B (jepa) from merged config dict."""
    acfg = dict(cfg.get("agent", {}))
    atype = (agent_type or acfg.get("type") or "transformer").lower()
    if env_cfg is None:
        env_cfg = EnvConfig.from_dict(cfg.get("env", {}), gamma=cfg.get("ppo", {}).get("gamma", 0.99))

    context_len = int(acfg.get("context_len", 16))
    patch_size = int(acfg.get("patch_size", 3))
    d_model = int(acfg.get("d_model", 128))
    n_heads = int(acfg.get("n_heads", 4))
    ffn_mult = int(acfg.get("ffn_mult", 4))
    dropout = float(acfg.get("dropout", 0.0))

    if atype == "transformer":
        n_layers = int(acfg.get("n_layers", 4))
        return PureTransformerAgent(
            obs_channels=env_cfg.obs_channels,
            obs_window=env_cfg.obs_window,
            patch_size=patch_size,
            scalar_dim=env_cfg.scalar_dim,
            num_actions=6,
            context_len=context_len,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            ffn_mult=ffn_mult,
            dropout=dropout,
            use_vicreg_aux=bool(acfg.get("use_vicreg_aux", False)),
            vicreg_var_weight=float(acfg.get("vicreg_var_weight", 0.1)),
            vicreg_cov_weight=float(acfg.get("vicreg_cov_weight", 0.01)),
            vicreg_std_target=float(acfg.get("vicreg_std_target", 0.5)),
        )

    if atype == "jepa":
        n_layers = int(acfg.get("jepa_encoder_layers", acfg.get("n_layers", 3)))
        predictor_layers = int(acfg.get("predictor_layers", 1))
        return JEPAAgent(
            obs_channels=env_cfg.obs_channels,
            obs_window=env_cfg.obs_window,
            patch_size=patch_size,
            scalar_dim=env_cfg.scalar_dim,
            num_actions=6,
            context_len=context_len,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            predictor_layers=predictor_layers,
            ffn_mult=ffn_mult,
            predictor_ffn_mult=int(acfg.get("predictor_ffn_mult", 2)),
            dropout=dropout,
            pred_horizon=int(acfg.get("pred_horizon", 4)),
            pred_context_steps=int(acfg.get("pred_context_steps", 4)),
            ema_momentum_start=float(acfg.get("ema_momentum_start", 0.996)),
            ema_momentum_end=float(acfg.get("ema_momentum_end", 1.0)),
            jepa_loss_type=str(acfg.get("jepa_loss_type", "smooth_l1")),
            use_spatial_masking=bool(acfg.get("use_spatial_masking", True)),
            spatial_loss_weight=float(acfg.get("spatial_loss_weight", 0.5)),
            vicreg_var_weight=float(acfg.get("vicreg_var_weight", 0.1)),
            vicreg_cov_weight=float(acfg.get("vicreg_cov_weight", 0.01)),
            vicreg_std_target=float(acfg.get("vicreg_std_target", 0.5)),
            stop_rl_grad_to_encoder=bool(acfg.get("stop_rl_grad_to_encoder", False)),
            use_imagination=bool(acfg.get("use_imagination", True)),
            use_ema=bool(acfg.get("use_ema", True)),
        )

    raise ValueError(f"Unknown agent type '{atype}'. Expected 'transformer' or 'jepa'.")


def load_checkpoint(
    ckpt_path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[Union[PureTransformerAgent, JEPAAgent], Dict[str, Any]]:
    """Load a trained agent checkpoint and return (model_in_eval_mode, checkpoint_dict)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    agent_type = ckpt["agent_type"]
    model = build_agent(cfg, agent_type=agent_type).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt
