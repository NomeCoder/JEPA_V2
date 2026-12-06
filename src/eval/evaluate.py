"""Standardized 500-seed evaluation for learned agents and sanity baselines."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from src.agents.baselines import RandomAgent, ScriptedBFSAgent
from src.agents.factory import ObsHistoryBuffer, load_checkpoint
from src.env.game_env import EnvConfig, MazeSurvivalEnv
from src.env.vec_env import VecMazeEnv


def _summarize_episodes(records: List[Dict[str, Any]], wall_time: float) -> Dict[str, Any]:
    n = max(1, len(records))
    wins = [r for r in records if r["outcome"] == "win"]
    deaths = [r for r in records if r["outcome"] == "death"]
    timeouts = [r for r in records if r["outcome"] == "timeout"]
    causes = Counter(r["death_cause"] for r in records if r["death_cause"] is not None)
    gun_counts = Counter(int(r["guns_picked_up"]) for r in records)

    returns = np.array([r["episode_return"] for r in records], dtype=np.float64)
    kills = np.array([r["enemies_killed"] for r in records], dtype=np.float64)
    guns = np.array([r["guns_picked_up"] for r in records], dtype=np.float64)
    all_steps = np.array([r["steps"] for r in records], dtype=np.float64)
    win_steps = np.array([r["steps"] for r in wins], dtype=np.float64)

    return {
        "num_episodes": len(records),
        "success_rate": len(wins) / n,
        "death_rate": len(deaths) / n,
        "timeout_rate": len(timeouts) / n,
        "death_causes": {
            "collision": causes.get("collision", 0) / n,
            "swap": causes.get("swap", 0) / n,
            "timeout": causes.get("timeout", 0) / n,
        },
        "mean_enemies_killed": float(kills.mean()),
        "std_enemies_killed": float(kills.std()),
        "mean_guns_picked_up": float(guns.mean()),
        "gun_pickup_rates": {
            "0": gun_counts.get(0, 0) / n,
            "1": gun_counts.get(1, 0) / n,
            "2": sum(v for k, v in gun_counts.items() if k >= 2) / n,
        },
        "mean_steps_to_exit": float(win_steps.mean()) if len(win_steps) > 0 else float("nan"),
        "std_steps_to_exit": float(win_steps.std()) if len(win_steps) > 0 else float("nan"),
        "mean_steps_all": float(all_steps.mean()),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "eval_wall_time_sec": round(wall_time, 3),
    }


def evaluate_baseline(
    baseline_name: str,
    env_cfg: EnvConfig,
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """Evaluate 'random' or 'bfs' baseline on the exact given list of unseen maze seeds."""
    t0 = time.perf_counter()
    env = MazeSurvivalEnv(env_cfg)
    agent = RandomAgent(seed=0) if baseline_name == "random" else ScriptedBFSAgent()
    records: List[Dict[str, Any]] = []

    for s in seeds:
        env.reset(seed=int(s))
        agent.reset()
        done = False
        info: Dict[str, Any] = {}
        while not done:
            act = agent.select_action(env)
            _, _, term, trunc, info = env.step(act)
            done = bool(term or trunc)
        records.append(
            {
                "seed": int(s),
                "outcome": info["outcome"],
                "death_cause": info["death_cause"],
                "steps": int(info["steps"]),
                "episode_return": float(info["episode_return"]),
                "enemies_killed": int(info["enemies_killed"]),
                "guns_picked_up": int(info["guns_picked_up"]),
            }
        )

    return _summarize_episodes(records, time.perf_counter() - t0)


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str | Path,
    env_cfg: Optional[EnvConfig] = None,
    seeds: Optional[Sequence[int]] = None,
    num_episodes: int = 500,
    seed_start: int = 100_000,
    batch_envs: int = 64,
    device: Optional[torch.device] = None,
    deterministic: bool = False,
) -> Dict[str, Any]:
    """Vectorized evaluation of a learned checkpoint on unseen maze seeds."""
    t0 = time.perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(16, os.cpu_count() or 8))

    model, ckpt = load_checkpoint(ckpt_path, device=device)
    if env_cfg is None:
        env_cfg = EnvConfig.from_dict(ckpt["config"]["env"])
    if seeds is None:
        seeds = list(range(seed_start, seed_start + num_episodes))
    else:
        seeds = list(seeds)

    records: List[Dict[str, Any]] = []
    idx = 0
    total = len(seeds)

    while idx < total:
        n = min(batch_envs, total - idx)
        batch_seeds = [int(s) for s in seeds[idx : idx + n]]
        vec = VecMazeEnv(num_envs=n, config=env_cfg, seed=batch_seeds[0])
        grids, scalars = vec.reset(seeds=batch_seeds)
        buf = ObsHistoryBuffer(
            num_envs=n,
            context_len=model.context_len,
            obs_channels=env_cfg.obs_channels,
            obs_window=env_cfg.obs_window,
            scalar_dim=env_cfg.scalar_dim,
        )
        buf.push(grids, scalars)
        finished = np.zeros(n, dtype=bool)
        batch_recs: List[Optional[Dict[str, Any]]] = [None] * n

        while not np.all(finished):
            active_idx = np.flatnonzero(~finished)
            g_t = torch.from_numpy(buf.grids[active_idx]).to(device)
            s_t = torch.from_numpy(buf.scalars[active_idx]).to(device)
            v_t = torch.from_numpy(buf.valid[active_idx]).to(device)
            actions_act, _, _, _ = model.act(g_t, s_t, valid_steps=v_t, deterministic=deterministic)
            acts_np = np.full(n, 5, dtype=np.int64)  # STAY for already-finished slots
            acts_np[active_idx] = actions_act.cpu().numpy()

            # Step only active envs directly to avoid unnecessary env work
            for i in active_idx:
                obs, _, term, trunc, inf = vec.envs[i].step(int(acts_np[i]))
                done = bool(term or trunc)
                if done:
                    finished[i] = True
                    batch_recs[i] = {
                        "seed": batch_seeds[i],
                        "outcome": inf["outcome"],
                        "death_cause": inf["death_cause"],
                        "steps": int(inf["steps"]),
                        "episode_return": float(inf["episode_return"]),
                        "enemies_killed": int(inf["enemies_killed"]),
                        "guns_picked_up": int(inf["guns_picked_up"]),
                    }
                else:
                    if buf.context_len > 1:
                        buf.grids[i, :-1] = buf.grids[i, 1:]
                        buf.scalars[i, :-1] = buf.scalars[i, 1:]
                        buf.valid[i, :-1] = buf.valid[i, 1:]
                    buf.grids[i, -1] = obs["grid"]
                    buf.scalars[i, -1] = obs["scalars"]
                    buf.valid[i, -1] = True

        records.extend([r for r in batch_recs if r is not None])
        idx += n

    summary = _summarize_episodes(records, time.perf_counter() - t0)
    summary["agent_type"] = ckpt.get("agent_type")
    summary["trainable_params"] = ckpt.get("parameter_counts", {}).get("trainable")
    summary["ckpt_path"] = str(ckpt_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an agent or baseline on unseen maze seeds.")
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint path, 'random', or 'bfs'")
    parser.add_argument("--episodes", type=int, default=500, help="Number of unseen maze seeds (default 500)")
    parser.add_argument("--seed_start", type=int, default=100_000, help="Starting unseen seed")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    if args.ckpt.lower() in ("random", "bfs"):
        res = evaluate_baseline(args.ckpt.lower(), EnvConfig(), seeds)
    else:
        res = evaluate_checkpoint(args.ckpt, seeds=seeds)

    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
