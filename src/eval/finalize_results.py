"""Fast script to complete JEPA 3-seed evaluation (500 unseen seeds + stress + probes),
run the 4 matched ablations, record side-by-side GIF, and generate all plots + summary.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
import yaml

from src.env.game_env import EnvConfig
from src.eval.evaluate import evaluate_baseline, evaluate_checkpoint
from src.eval.probes import run_linear_probes
from src.eval.run_suite import _aggregate_seed_evals, generate_plots_and_summary
from src.eval.stress_tests import STRESS_CONFIGS, run_stress_tests
from src.viz.side_by_side import run_side_by_side


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(16, os.cpu_count() or 8))

    res_json = Path("results/experiment_results.json")
    with open(res_json, "r", encoding="utf-8") as f:
        results = json.load(f)

    with open("configs/experiment.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    full_env_cfg = EnvConfig.from_dict(base_cfg["env"])
    eval_seeds = list(range(100_000, 100_500))
    stress_episodes = 128
    seeds = [0, 1, 2]
    out_root = Path("checkpoints/exp")

    # 1. Evaluate existing 3 JEPA seeds (already trained to 19 updates / 155,648 steps, ~equal wall-clock ~29 min)
    if not results["main"].get("jepa"):
        print("=== Evaluating 3 JEPA seeds on 500 unseen 21x21 mazes + 4 stress tests + linear probes ===", flush=True)
        seed_evals: List[Dict[str, Any]] = []
        csv_paths: List[str] = []
        ckpt_paths: List[str] = []
        wall_times: List[float] = []
        stress_per_seed: Dict[str, List[Dict[str, Any]]] = {sn: [] for sn in STRESS_CONFIGS}
        results["probes"]["jepa"] = []

        for s in seeds:
            run_dir = out_root / f"jepa_seed{s}"
            best_ckpt = run_dir / "best.pt"
            ckpt_use = best_ckpt if best_ckpt.exists() else (run_dir / "latest.pt")
            csv_p = run_dir / "metrics.csv"
            df = pd.read_csv(csv_p)
            wt = float(df["wall_time_sec"].iloc[-1])
            steps_done = int(df["global_step"].iloc[-1])

            wall_times.append(round(wt, 3))
            ckpt_paths.append(str(ckpt_use))
            csv_paths.append(str(csv_p))

            print(f"[JEPA seed={s}] ({steps_done:,} steps, {wt:.1f}s) -> 500-seed eval...", flush=True)
            ev = evaluate_checkpoint(ckpt_use, env_cfg=full_env_cfg, seeds=eval_seeds, device=device)
            ev["train_steps"] = steps_done
            seed_evals.append(ev)
            print(
                f"  -> sr={100*ev['success_rate']:.2f}% death={100*ev['death_rate']:.1f}% "
                f"ret={ev['mean_return']:+.2f} guns={ev['mean_guns_picked_up']:.3f} ({ev['eval_wall_time_sec']:.1f}s)",
                flush=True,
            )

            print(f"[JEPA seed={s}] -> 4 stress tests ({stress_episodes} eps each)...", flush=True)
            st = run_stress_tests(ckpt_use, num_episodes=stress_episodes, device=device)
            for sn in STRESS_CONFIGS:
                stress_per_seed[sn].append(st[sn])

            print(f"[JEPA seed={s}] -> linear probes...", flush=True)
            pr = run_linear_probes(ckpt_use, num_episodes=50, device=device)
            results["probes"]["jepa"].append(pr)

        results["main"]["jepa"] = {
            "ckpt_paths": ckpt_paths,
            "csv_paths": csv_paths,
            "wall_times_sec": wall_times,
            "trainable_params": seed_evals[0]["trainable_params"],
            "seed_evals": seed_evals,
            "eval_agg": _aggregate_seed_evals(seed_evals),
        }
        for sn in STRESS_CONFIGS:
            results["stress"]["jepa"][sn] = _aggregate_seed_evals(stress_per_seed[sn])

        with open(res_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print("Saved JEPA 3-seed evaluation to results/experiment_results.json!", flush=True)

    # Also evaluate both Transformer & JEPA on 11x11 (Stage 1: 0 enemies & Stage 2: 1 enemy) for complete diagnostic
    if "curriculum_transfer" not in results:
        print("=== Evaluating curriculum stage generalization (11x11 0e and 11x11 1e, 100 unseen seeds) ===", flush=True)
        stage_seeds = list(range(500_000, 500_100))
        cfg_11_0 = EnvConfig(maze_size=11, num_enemies=0, num_guns=1, max_steps=250)
        cfg_11_1 = EnvConfig(maze_size=11, num_enemies=1, num_guns=2, max_steps=250)
        ct: Dict[str, Any] = {
            "random_11x11_0e": evaluate_baseline("random", cfg_11_0, stage_seeds),
            "random_11x11_1e": evaluate_baseline("random", cfg_11_1, stage_seeds),
            "bfs_11x11_0e": evaluate_baseline("bfs", cfg_11_0, stage_seeds),
            "bfs_11x11_1e": evaluate_baseline("bfs", cfg_11_1, stage_seeds),
        }
        for atype in ("transformer", "jepa"):
            ev0 = [evaluate_checkpoint(p, env_cfg=cfg_11_0, seeds=stage_seeds, device=device) for p in results["main"][atype]["ckpt_paths"]]
            ev1 = [evaluate_checkpoint(p, env_cfg=cfg_11_1, seeds=stage_seeds, device=device) for p in results["main"][atype]["ckpt_paths"]]
            ct[f"{atype}_11x11_0e"] = _aggregate_seed_evals(ev0)
            ct[f"{atype}_11x11_1e"] = _aggregate_seed_evals(ev1)
        results["curriculum_transfer"] = ct
        with open(res_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # 2. Record side-by-side split-screen GIF replay immediately
    gif_path = Path("results/side_by_side_replay.gif")
    if not gif_path.exists():
        print("=== Recording split-screen side-by-side replay GIF ===", flush=True)
        run_side_by_side(
            ckpt_a=results["main"]["transformer"]["ckpt_paths"][0],
            ckpt_b=results["main"]["jepa"]["ckpt_paths"][0],
            seed=100_007,
            fog_of_war=True,
            record_path=str(gif_path),
            fps=8,
            cell_size=20,
            headless=True,
            deterministic=False,
        )

    # 3. Run the 4 required ablations (5 variants) at a fast matched 49,152-step budget (smoke-size d=48, K=8/32, parallel workers=3)
    # Wait: use configs/smoke.yaml with rollout_steps=64, total_timesteps=49152 (~1.5-2 min per batch!)
    abl_root = Path("checkpoints/ablations")
    abl_root.mkdir(parents=True, exist_ok=True)
    abl_specs: List[Tuple[str, str, List[str]]] = [
        ("jepa_no_mask", "jepa", ["--no_spatial_masking"]),
        ("jepa_frozen", "jepa", ["--freeze_encoder"]),
        ("transformer_k32", "transformer", ["--context_len", "32"]),
        ("transformer_shaping", "transformer", ["--shaping", "--no_curriculum"]),
        ("jepa_shaping", "jepa", ["--shaping", "--no_curriculum"]),
    ]

    # Build a clean shared ablation config file (d_model=48, K=16, 49,152 steps, 64 envs, rollout=64)
    abl_cfg_path = abl_root / "ablation_cfg.yaml"
    abl_cfg = yaml.safe_load(open("configs/experiment.yaml", "r", encoding="utf-8"))
    abl_cfg["ppo"]["rollout_steps"] = 64
    abl_cfg["ppo"]["total_timesteps"] = 49152  # 12 updates x 4096 steps (~2 min/batch across 3 workers)
    abl_cfg["ppo"]["update_epochs"] = 2
    abl_cfg["ppo"]["eval_interval_updates"] = 6
    abl_cfg["ppo"]["eval_episodes"] = 16
    abl_cfg["agent"]["context_len"] = 8
    abl_cfg["agent"]["jepa_batch_size"] = 64
    with open(abl_cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(abl_cfg, f)

    if len(results.get("ablations", {})) < len(abl_specs):
        print("=== Running 5 Ablations in parallel (workers=3, 49,152 steps each) ===", flush=True)
        cpu_total = os.cpu_count() or 8
        workers = 3
        threads_pw = max(1, min(16, cpu_total) // workers)

        # Launch in 2 batches of 3 & 2
        wt_map: Dict[str, float] = {}
        for i in range(0, len(abl_specs), workers):
            batch = abl_specs[i : i + workers]
            procs = []
            for name, atype, flags in batch:
                rdir = abl_root / name
                rdir.mkdir(parents=True, exist_ok=True)
                if (rdir / "latest.pt").exists() and (rdir / "metrics.csv").exists():
                    df = pd.read_csv(rdir / "metrics.csv")
                    wt_map[name] = round(float(df["wall_time_sec"].iloc[-1]), 3)
                    print(f"[SKIP] ablation {name}", flush=True)
                    continue
                cmd = [
                    sys.executable, "-m", "src.train.train",
                    "--config", str(abl_cfg_path),
                    "--agent", atype,
                    "--seed", "0",
                    "--output_dir", str(rdir),
                    "--device", str(device),
                    *flags,
                ]
                env = os.environ.copy()
                env["MAZE_JEPA_CPU_THREADS"] = str(threads_pw)
                lf = open(rdir / "train.log", "w", encoding="utf-8")
                print(f"[LAUNCH] ablation {name} ({atype}, threads={threads_pw})", flush=True)
                t0 = time.perf_counter()
                procs.append((name, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), t0, lf))

            for name, p, t0, lf in procs:
                rc = p.wait()
                lf.close()
                if rc != 0:
                    raise RuntimeError(f"Ablation {name} failed with rc={rc}")
                wt_map[name] = round(time.perf_counter() - t0, 3)
                print(f"[DONE] ablation {name} in {wt_map[name]:.1f}s", flush=True)

        # Evaluate all 5 ablations on 200 unseen 21x21 seeds (fast & accurate)
        abl_eval_seeds = list(range(100_000, 100_200))
        for name, atype, _ in abl_specs:
            rdir = abl_root / name
            ckpt_use = (rdir / "best.pt") if (rdir / "best.pt").exists() else (rdir / "latest.pt")
            print(f"Evaluating ablation {name} on 200 unseen 21x21 mazes...", flush=True)
            ev = evaluate_checkpoint(ckpt_use, env_cfg=full_env_cfg, seeds=abl_eval_seeds, device=device)
            results["ablations"][name] = {
                "agent_type": atype,
                "ckpt_path": str(ckpt_use),
                "csv_path": str(rdir / "metrics.csv"),
                "wall_time_sec": wt_map[name],
                "eval": ev,
            }

        with open(res_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # 4. Generate all plots and results/summary.md
    generate_plots_and_summary(res_json)
    print("=== ALL DONE! ===", flush=True)


if __name__ == "__main__":
    main()
