"""CLI entrypoint for training Agent A (Pure Transformer) or Agent B (JEPA).

Examples:
    python -m src.train.train --config configs/smoke.yaml --agent transformer
    python -m src.train.train --config configs/smoke.yaml --agent jepa
    python -m src.train.train --config configs/experiment.yaml --agent jepa --seed 0 --shaping
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml

from src.train.ppo import train_ppo


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Pure Transformer or JEPA agent in 2D Maze Survival.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--agent",
        type=str,
        required=True,
        choices=["transformer", "jepa"],
        help="Agent architecture to train",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for checkpoints & logs")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--device", type=str, default=None, help="Device override ('cpu', 'cuda', 'auto')")
    parser.add_argument("--total_timesteps", type=int, default=None, help="Override total env steps")
    parser.add_argument("--no_curriculum", action="store_true", help="Disable curriculum (train on full 21x21 directly)")
    parser.add_argument("--shaping", action="store_true", help="Enable potential-based reward shaping toward exit")
    parser.add_argument("--no_spatial_masking", action="store_true", help="Ablation: disable JEPA spatial masking")
    parser.add_argument(
        "--freeze_encoder",
        "--detach_encoder",
        dest="freeze_encoder",
        action="store_true",
        help="Ablation: stop PPO gradients from flowing into JEPA encoder & predictor (PPO-detached)",
    )
    parser.add_argument(
        "--vicreg_only",
        action="store_true",
        help="Control: add VICReg variance+covariance regularizer to Pure Transformer (no prediction)",
    )
    parser.add_argument(
        "--no_imagination",
        action="store_true",
        help="Ablation: disable JEPA counterfactual imagination (heads read z_t only)",
    )
    parser.add_argument(
        "--no_ema",
        action="store_true",
        help="Ablation: disable EMA momentum (hard-copy shared encoder with stop-grad)",
    )
    parser.add_argument("--context_len", type=int, default=None, help="Override context window K (e.g., 32)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    device = args.device if args.device is not None else str(cfg.get("device", "auto"))

    if args.total_timesteps is not None:
        cfg["ppo"]["total_timesteps"] = int(args.total_timesteps)
    if args.no_curriculum:
        cfg.setdefault("curriculum", {})["enabled"] = False
    if args.shaping:
        cfg.setdefault("env", {}).setdefault("rewards", {})["shaping"] = True
    if args.no_spatial_masking:
        cfg.setdefault("agent", {})["use_spatial_masking"] = False
    if args.freeze_encoder:
        cfg.setdefault("agent", {})["stop_rl_grad_to_encoder"] = True
    if args.vicreg_only:
        cfg.setdefault("agent", {})["use_vicreg_aux"] = True
    if args.no_imagination:
        cfg.setdefault("agent", {})["use_imagination"] = False
    if args.no_ema:
        cfg.setdefault("agent", {})["use_ema"] = False
    if args.context_len is not None:
        cfg.setdefault("agent", {})["context_len"] = int(args.context_len)

    if args.output_dir is not None:
        output_dir = args.output_dir
    else:
        base = cfg.get("output_dir", "checkpoints/run")
        output_dir = f"{base}/{args.agent}_seed{seed}"

    ckpt_path = train_ppo(
        cfg=cfg,
        agent_type=args.agent,
        seed=seed,
        output_dir=output_dir,
        resume_path=args.resume,
        device_str=device,
    )
    print(f"Training complete. Latest checkpoint saved to: {ckpt_path}")


if __name__ == "__main__":
    main()
