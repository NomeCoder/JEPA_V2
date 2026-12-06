"""Linear probes and latent collapse diagnostics for JEPA and Transformer representations."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from src.agents.factory import ObsHistoryBuffer, load_checkpoint
from src.env.game_env import EnvConfig, MazeSurvivalEnv


@torch.no_grad()
def run_linear_probes(
    ckpt_path: str | Path,
    num_episodes: int = 60,
    seed_start: int = 300_000,
    max_steps_per_ep: int = 120,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Collect latents z_t on unseen episodes and fit linear probes for enemy positions and ammo.

    Splits train/test strictly by episode (70% train / 30% test) to avoid temporal leakage.
    Also computes collapse diagnostics: per-dim std (mean/min/max) and effective rank.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ckpt = load_checkpoint(ckpt_path, device=device)
    env_cfg = EnvConfig.from_dict(ckpt["config"]["env"])
    env = MazeSurvivalEnv(env_cfg)

    latents_list: List[np.ndarray] = []
    ep_ids: List[int] = []
    enemy_in_view: List[int] = []
    enemy_rel: List[tuple[int, int]] = []
    ammo_vals: List[int] = []

    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed_start + ep)
        buf = ObsHistoryBuffer(
            num_envs=1,
            context_len=model.context_len,
            obs_channels=env_cfg.obs_channels,
            obs_window=env_cfg.obs_window,
            scalar_dim=env_cfg.scalar_dim,
        )
        buf.push(obs["grid"][None], obs["scalars"][None])

        for _ in range(max_steps_per_ep):
            g_t, s_t, v_t = buf.as_tensors(device)
            z_t = model.get_latent(g_t, s_t, valid_steps=v_t)[0].cpu().numpy()
            latents_list.append(z_t)
            ep_ids.append(ep)
            enemy_in_view.append(1 if info["enemy_in_view"] else 0)
            enemy_rel.append(info["nearest_enemy_rel"])
            ammo_vals.append(int(info["ammo"]))

            # Sample slightly stochastic actions so probes see diverse ammo/enemy states
            act, _, _, _ = model.act(g_t, s_t, valid_steps=v_t, deterministic=False)
            obs, _, term, trunc, info = env.step(int(act.item()))
            if term or trunc:
                break
            buf.push(obs["grid"][None], obs["scalars"][None])

    X = np.asarray(latents_list, dtype=np.float64)
    ep_arr = np.asarray(ep_ids)
    y_eview = np.asarray(enemy_in_view, dtype=np.int64)
    y_erel = np.asarray(enemy_rel, dtype=np.float64)
    y_ammo = np.asarray(ammo_vals, dtype=np.int64)

    # Latent collapse diagnostics
    dim_std = X.std(axis=0)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(Xc, full_matrices=False)
    p = (svals**2) / np.maximum(1e-12, np.sum(svals**2))
    eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)))))

    # Episode-based train/test split (70/30)
    split_ep = int(num_episodes * 0.7)
    tr = ep_arr < split_ep
    te = ~tr

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr])
    X_te = scaler.transform(X[te])

    # Probe 1: Enemy visibility binary classification
    if len(np.unique(y_eview[tr])) >= 2 and len(np.unique(y_eview[te])) >= 2:
        clf_ev = LogisticRegression(max_iter=500, C=1.0)
        clf_ev.fit(X_tr, y_eview[tr])
        enemy_vis_acc = float(accuracy_score(y_eview[te], clf_ev.predict(X_te)))
    else:
        enemy_vis_acc = float(np.mean(y_eview[te] == y_eview[tr][0]))

    # Probe 2: Relative position (dr, dc) of nearest living enemy (Ridge regression)
    reg_erel = Ridge(alpha=1.0)
    reg_erel.fit(X_tr, y_erel[tr])
    pred_erel = reg_erel.predict(X_te)
    enemy_pos_r2 = float(r2_score(y_erel[te], pred_erel))
    enemy_pos_mae = float(mean_absolute_error(y_erel[te], pred_erel))

    # Probe 2b: Relative enemy position conditioned on enemy_in_view == 1
    tr_vis = tr & (y_eview == 1)
    te_vis = te & (y_eview == 1)
    if np.sum(tr_vis) >= 20 and np.sum(te_vis) >= 10:
        reg_vis = Ridge(alpha=1.0)
        reg_vis.fit(scaler.transform(X[tr_vis]), y_erel[tr_vis])
        pred_vis = reg_vis.predict(scaler.transform(X[te_vis]))
        enemy_vis_pos_r2 = float(r2_score(y_erel[te_vis], pred_vis))
        enemy_vis_pos_mae = float(mean_absolute_error(y_erel[te_vis], pred_vis))
    else:
        enemy_vis_pos_r2 = float("nan")
        enemy_vis_pos_mae = float("nan")

    # Probe 3: Ammo prediction (classification + R^2)
    if len(np.unique(y_ammo[tr])) >= 2:
        clf_ammo = LogisticRegression(max_iter=500, C=1.0)
        clf_ammo.fit(X_tr, y_ammo[tr])
        ammo_acc = float(accuracy_score(y_ammo[te], clf_ammo.predict(X_te)))
        reg_ammo = Ridge(alpha=1.0)
        reg_ammo.fit(X_tr, y_ammo[tr].astype(np.float64))
        ammo_r2 = float(r2_score(y_ammo[te].astype(np.float64), reg_ammo.predict(X_te)))
    else:
        ammo_acc = 1.0 if np.all(y_ammo[te] == y_ammo[tr][0]) else 0.0
        ammo_r2 = float("nan")

    return {
        "agent_type": ckpt.get("agent_type"),
        "ckpt_path": str(ckpt_path),
        "num_samples": int(len(X)),
        "latent_dim": int(X.shape[1]),
        "latent_std_mean": float(dim_std.mean()),
        "latent_std_min": float(dim_std.min()),
        "latent_std_max": float(dim_std.max()),
        "effective_rank": eff_rank,
        "probe_enemy_visible_acc": enemy_vis_acc,
        "probe_enemy_rel_pos_r2": enemy_pos_r2,
        "probe_enemy_rel_pos_mae": enemy_pos_mae,
        "probe_visible_enemy_pos_r2": enemy_vis_pos_r2,
        "probe_visible_enemy_pos_mae": enemy_vis_pos_mae,
        "probe_ammo_acc": ammo_acc,
        "probe_ammo_r2": ammo_r2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run linear probes and collapse check on a checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--episodes", type=int, default=60, help="Episodes to collect")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    res = run_linear_probes(args.ckpt, num_episodes=args.episodes)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
