"""Generalization stress tests: 31x31 maze, enemy speed x2, 4 enemies, and no-gun mazes."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src.env.game_env import EnvConfig
from src.eval.evaluate import evaluate_baseline, evaluate_checkpoint

STRESS_CONFIGS: Dict[str, Dict[str, Any]] = {
    "maze_31x31": {
        "maze_size": 31,
        "num_enemies": 3,
        "num_guns": 8,
        "enemy_speed": 0.5,
        "max_steps": 1200,
    },
    "enemy_speed_2x": {
        "maze_size": 21,
        "num_enemies": 3,
        "num_guns": 6,
        "enemy_speed": 1.0,
        "max_steps": 800,
    },
    "enemies_4": {
        "maze_size": 21,
        "num_enemies": 4,
        "num_guns": 6,
        "enemy_speed": 0.5,
        "max_steps": 800,
    },
    "no_guns": {
        "maze_size": 21,
        "num_enemies": 3,
        "num_guns": 0,
        "enemy_speed": 0.5,
        "max_steps": 800,
    },
}


def run_stress_tests(
    ckpt_or_baseline: str | Path,
    num_episodes: int = 128,
    seed_start: int = 200_000,
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run all 4 generalization stress tests on unseen seeds."""
    seeds = list(range(seed_start, seed_start + num_episodes))
    results: Dict[str, Dict[str, Any]] = {}
    spec = str(ckpt_or_baseline)

    for test_name, overrides in STRESS_CONFIGS.items():
        cfg = EnvConfig(**overrides)
        if spec.lower() in ("random", "bfs"):
            results[test_name] = evaluate_baseline(spec.lower(), cfg, seeds)
        else:
            results[test_name] = evaluate_checkpoint(
                ckpt_path=spec,
                env_cfg=cfg,
                seeds=seeds,
                device=device,
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generalization stress tests.")
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint path, 'random', or 'bfs'")
    parser.add_argument("--episodes", type=int, default=128, help="Episodes per stress test")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    res = run_stress_tests(args.ckpt, num_episodes=args.episodes)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
