"""Linear probes and latent collapse diagnostics for JEPA and Transformer representations.

Upgraded per peer review:
- Strict episode-level train/test split (70% train / 30% test, zero timestep leakage).
- Majority-class baselines for all classification targets (ammo, enemy visibility).
- F1 score and AUROC for enemy visibility alongside accuracy.
- Separate in-view vs out-of-view nearest-enemy relative position R^2 and MAE.
- Non-trivial hidden spatial targets: BFS distance to exit (R^2, MAE) and uncollected guns remaining.
- Random-encoder (untrained initialization) floor baseline support.
"""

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
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from src.agents.factory import ObsHistoryBuffer, build_agent, load_checkpoint
from src.env.game_env import EnvConfig, MazeSurvivalEnv
from src.env.maze import bfs_distances


def _majority_acc(y_train: np.ndarray, y_test: np.ndarray) -> float:
    vals, counts = np.unique(y_train, return_counts=True)
    maj = vals[int(np.argmax(counts))]
    return float(np.mean(y_test == maj))


@torch.no_grad()
def run_linear_probes(
    ckpt_path: Optional[str | Path] = None,
    num_episodes: int = 60,
    seed_start: int = 300_000,
    max_steps_per_ep: int = 120,
    device: Optional[torch.device] = None,
    random_cfg: Optional[Dict[str, Any]] = None,
    random_agent_type: str = "transformer",
    random_init_seed: int = 0,
    policy_seed: int = 12345,
) -> Dict[str, Any]:
    """Collect latents z_t on unseen episodes and fit linear probes.

    If `ckpt_path` is None, evaluates a randomly initialized (untrained) encoder from `random_cfg`
    as a floor baseline.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if ckpt_path is not None:
        model, ckpt = load_checkpoint(ckpt_path, device=device)
        env_cfg = EnvConfig.from_dict(ckpt["config"]["env"])
        agent_label = ckpt.get("agent_type", "unknown")
    else:
        assert random_cfg is not None, "Provide either ckpt_path or random_cfg"
        torch.manual_seed(random_init_seed)
        env_cfg = EnvConfig.from_dict(random_cfg["env"])
        model = build_agent(random_cfg, agent_type=random_agent_type, env_cfg=env_cfg).to(device)
        model.eval()
        agent_label = f"random_init_{random_agent_type}"

    torch.manual_seed(policy_seed)
    env = MazeSurvivalEnv(env_cfg)

    latents_list: List[np.ndarray] = []
    ep_ids: List[int] = []
    enemy_in_view: List[int] = []
    enemy_rel: List[tuple[int, int]] = []
    ammo_vals: List[int] = []
    bfs_exit_dists: List[float] = []
    guns_remaining: List[int] = []

    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed_start + ep)
        dist_map = bfs_distances(env.grid, [env.exit_pos])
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
            bfs_exit_dists.append(float(dist_map[env.agent_pos]))
            guns_remaining.append(int(sum(not c for c in env.guns_collected)))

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
    y_dist = np.asarray(bfs_exit_dists, dtype=np.float64)
    y_guns_rem = np.asarray(guns_remaining, dtype=np.float64)

    # Latent geometry / collapse diagnostics
    dim_std = X.std(axis=0)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(Xc, full_matrices=False)
    p = (svals**2) / np.maximum(1e-12, np.sum(svals**2))
    eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)))))

    # Strict episode-based train/test split (70% train / 30% test)
    split_ep = int(num_episodes * 0.7)
    tr = ep_arr < split_ep
    te = ~tr

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr])
    X_te = scaler.transform(X[te])

    # Probe 1: Enemy visibility binary classification (+ majority baseline, F1, AUROC)
    enemy_vis_maj = _majority_acc(y_eview[tr], y_eview[te])
    if len(np.unique(y_eview[tr])) >= 2 and len(np.unique(y_eview[te])) >= 2:
        clf_ev = LogisticRegression(max_iter=500, C=1.0)
        clf_ev.fit(X_tr, y_eview[tr])
        pred_ev = clf_ev.predict(X_te)
        prob_ev = clf_ev.predict_proba(X_te)[:, 1]
        enemy_vis_acc = float(accuracy_score(y_eview[te], pred_ev))
        enemy_vis_f1 = float(f1_score(y_eview[te], pred_ev, zero_division=0))
        enemy_vis_auroc = float(roc_auc_score(y_eview[te], prob_ev))
    else:
        enemy_vis_acc = enemy_vis_maj
        enemy_vis_f1 = float("nan")
        enemy_vis_auroc = float("nan")

    # Probe 2: Nearest enemy relative position (all / in-view / out-of-view)
    reg_erel = Ridge(alpha=1.0)
    reg_erel.fit(X_tr, y_erel[tr])
    pred_erel = reg_erel.predict(X_te)
    enemy_pos_r2 = float(r2_score(y_erel[te], pred_erel))
    enemy_pos_mae = float(mean_absolute_error(y_erel[te], pred_erel))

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

    tr_oov = tr & (y_eview == 0)
    te_oov = te & (y_eview == 0)
    if np.sum(tr_oov) >= 20 and np.sum(te_oov) >= 10:
        reg_oov = Ridge(alpha=1.0)
        reg_oov.fit(scaler.transform(X[tr_oov]), y_erel[tr_oov])
        pred_oov = reg_oov.predict(scaler.transform(X[te_oov]))
        enemy_oov_pos_r2 = float(r2_score(y_erel[te_oov], pred_oov))
        enemy_oov_pos_mae = float(mean_absolute_error(y_erel[te_oov], pred_oov))
    else:
        enemy_oov_pos_r2 = float("nan")
        enemy_oov_pos_mae = float("nan")

    # Probe 3: Ammo count (note: scalar input, report majority baseline too)
    ammo_maj = _majority_acc(y_ammo[tr], y_ammo[te])
    if len(np.unique(y_ammo[tr])) >= 2:
        clf_ammo = LogisticRegression(max_iter=500, C=1.0)
        clf_ammo.fit(X_tr, y_ammo[tr])
        ammo_acc = float(accuracy_score(y_ammo[te], clf_ammo.predict(X_te)))
        reg_ammo = Ridge(alpha=1.0)
        reg_ammo.fit(X_tr, y_ammo[tr].astype(np.float64))
        ammo_r2 = float(r2_score(y_ammo[te].astype(np.float64), reg_ammo.predict(X_te)))
    else:
        ammo_acc = ammo_maj
        ammo_r2 = float("nan")

    # Probe 4 (Non-trivial spatial memory target): BFS distance to exit
    reg_dist = Ridge(alpha=1.0)
    reg_dist.fit(X_tr, y_dist[tr])
    pred_dist = reg_dist.predict(X_te)
    exit_dist_r2 = float(r2_score(y_dist[te], pred_dist))
    exit_dist_mae = float(mean_absolute_error(y_dist[te], pred_dist))
    exit_dist_const_mae = float(mean_absolute_error(y_dist[te], np.full_like(y_dist[te], y_dist[tr].mean())))

    # Probe 5 (Non-trivial foraging target): Remaining uncollected guns in maze
    reg_guns = Ridge(alpha=1.0)
    reg_guns.fit(X_tr, y_guns_rem[tr])
    pred_guns = reg_guns.predict(X_te)
    guns_rem_r2 = float(r2_score(y_guns_rem[te], pred_guns)) if np.std(y_guns_rem[te]) > 1e-8 else float("nan")
    guns_rem_mae = float(mean_absolute_error(y_guns_rem[te], pred_guns))

    return {
        "agent_type": agent_label,
        "ckpt_path": str(ckpt_path) if ckpt_path is not None else "random_init",
        "num_episodes": int(num_episodes),
        "train_episodes": int(split_ep),
        "test_episodes": int(num_episodes - split_ep),
        "num_samples": int(len(X)),
        "train_samples": int(np.sum(tr)),
        "test_samples": int(np.sum(te)),
        "latent_dim": int(X.shape[1]),
        "latent_std_mean": float(dim_std.mean()),
        "latent_std_min": float(dim_std.min()),
        "latent_std_max": float(dim_std.max()),
        "effective_rank": eff_rank,
        "probe_enemy_visible_acc": enemy_vis_acc,
        "probe_enemy_visible_maj": enemy_vis_maj,
        "probe_enemy_visible_f1": enemy_vis_f1,
        "probe_enemy_visible_auroc": enemy_vis_auroc,
        "probe_enemy_rel_pos_r2": enemy_pos_r2,
        "probe_enemy_rel_pos_mae": enemy_pos_mae,
        "probe_visible_enemy_pos_r2": enemy_vis_pos_r2,
        "probe_visible_enemy_pos_mae": enemy_vis_pos_mae,
        "probe_oov_enemy_pos_r2": enemy_oov_pos_r2,
        "probe_oov_enemy_pos_mae": enemy_oov_pos_mae,
        "probe_ammo_acc": ammo_acc,
        "probe_ammo_maj": ammo_maj,
        "probe_ammo_r2": ammo_r2,
        "probe_exit_dist_r2": exit_dist_r2,
        "probe_exit_dist_mae": exit_dist_mae,
        "probe_exit_dist_const_mae": exit_dist_const_mae,
        "probe_guns_rem_r2": guns_rem_r2,
        "probe_guns_rem_mae": guns_rem_mae,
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
