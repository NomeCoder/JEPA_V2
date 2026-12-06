"""Run full evaluation (500 unseen seeds + 4 stress tests + probes + curriculum transfer),
5 matched ablations, fresh side-by-side & JEPA-win GIFs, and regenerate all plots + summary.md.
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

    with open("configs/experiment.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    full_env_cfg = EnvConfig.from_dict(base_cfg["env"])
    eval_episodes = 500
    stress_episodes = 128
    eval_seeds = list(range(100_000, 100_000 + eval_episodes))
    seeds = [0, 1, 2]
    out_root = Path("checkpoints/exp")
    res_json = Path("results/experiment_results.json")
    res_json.parent.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "config_path": "configs/experiment.yaml",
        "seeds": seeds,
        "total_timesteps": int(base_cfg["ppo"]["total_timesteps"]),
        "eval_episodes": eval_episodes,
        "stress_episodes": stress_episodes,
        "env_meta": {
            "maze_size": full_env_cfg.maze_size,
            "num_enemies": full_env_cfg.num_enemies,
            "num_guns": full_env_cfg.num_guns,
            "max_steps": full_env_cfg.max_steps,
        },
        "baselines": {},
        "main": {"transformer": {}, "jepa": {}},
        "stress": {"transformer": {}, "jepa": {}, "bfs": {}},
        "probes": {"transformer": [], "jepa": []},
        "ablations": {},
    }

    # 1. Baselines on 500 unseen 21x21 mazes + BFS on 4 stress tests
    print("=== [1/6] Evaluating Random & BFS Oracle baselines ===", flush=True)
    results["baselines"]["random"] = evaluate_baseline("random", full_env_cfg, eval_seeds)
    results["baselines"]["bfs"] = evaluate_baseline("bfs", full_env_cfg, eval_seeds)
    results["stress"]["bfs"] = run_stress_tests("bfs", num_episodes=stress_episodes)
    print(
        f"  Random: sr={100*results['baselines']['random']['success_rate']:.1f}% ret={results['baselines']['random']['mean_return']:+.2f} | "
        f"BFS: sr={100*results['baselines']['bfs']['success_rate']:.1f}% ret={results['baselines']['bfs']['mean_return']:+.2f}",
        flush=True,
    )

    # 2. Evaluate all 3 Transformer & 3 JEPA seeds
    print("=== [2/6] Evaluating 3 Transformer + 3 JEPA seeds (500-seed + 4 stress + probes) ===", flush=True)
    for atype in ("transformer", "jepa"):
        seed_evals: List[Dict[str, Any]] = []
        csv_paths: List[str] = []
        ckpt_paths: List[str] = []
        wall_times: List[float] = []
        stress_per_seed: Dict[str, List[Dict[str, Any]]] = {sn: [] for sn in STRESS_CONFIGS}
        results["probes"][atype] = []

        for s in seeds:
            run_dir = out_root / f"{atype}_seed{s}"
            best_ckpt = run_dir / "best.pt"
            ckpt_use = best_ckpt if best_ckpt.exists() else (run_dir / "latest.pt")
            csv_p = run_dir / "metrics.csv"
            df = pd.read_csv(csv_p)
            wt = float(df["wall_time_sec"].iloc[-1])
            steps_done = int(df["global_step"].iloc[-1])

            wall_times.append(round(wt, 3))
            ckpt_paths.append(str(ckpt_use))
            csv_paths.append(str(csv_p))

            print(f"[{atype.upper()} seed={s}] ({steps_done:,} steps, {wt:.1f}s) -> 500-seed eval...", flush=True)
            ev = evaluate_checkpoint(ckpt_use, env_cfg=full_env_cfg, seeds=eval_seeds, device=device)
            ev["train_steps"] = steps_done
            seed_evals.append(ev)
            print(
                f"  -> sr={100*ev['success_rate']:.2f}% death={100*ev['death_rate']:.1f}% to={100*ev['timeout_rate']:.1f}% "
                f"ret={ev['mean_return']:+.2f} guns={ev['mean_guns_picked_up']:.3f} kills={ev['mean_enemies_killed']:.3f} ({ev['eval_wall_time_sec']:.1f}s)",
                flush=True,
            )

            print(f"[{atype.upper()} seed={s}] -> 4 stress tests ({stress_episodes} eps each)...", flush=True)
            st = run_stress_tests(ckpt_use, num_episodes=stress_episodes, device=device)
            for sn in STRESS_CONFIGS:
                stress_per_seed[sn].append(st[sn])

            print(f"[{atype.upper()} seed={s}] -> linear probes...", flush=True)
            pr = run_linear_probes(ckpt_use, num_episodes=50, device=device)
            results["probes"][atype].append(pr)

        results["main"][atype] = {
            "ckpt_paths": ckpt_paths,
            "csv_paths": csv_paths,
            "wall_times_sec": wall_times,
            "trainable_params": seed_evals[0]["trainable_params"],
            "seed_evals": seed_evals,
            "eval_agg": _aggregate_seed_evals(seed_evals),
        }
        for sn in STRESS_CONFIGS:
            results["stress"][atype][sn] = _aggregate_seed_evals(stress_per_seed[sn])

        with open(res_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # 3. Curriculum stage unseen generalization (100 unseen seeds each)
    print("=== [3/6] Evaluating curriculum stage generalization (11x11 0e and 11x11 1e) ===", flush=True)
    stage_seeds = list(range(500_000, 500_100))
    stages_cfg = base_cfg["curriculum"]["stages"]
    s1 = stages_cfg[1]
    s2 = stages_cfg[2]
    cfg_11_0 = EnvConfig(
        maze_size=int(s1["maze_size"]),
        num_enemies=int(s1["num_enemies"]),
        num_guns=int(s1["num_guns"]),
        max_steps=int(s1["max_steps"]),
    )
    cfg_11_1 = EnvConfig(
        maze_size=int(s2["maze_size"]),
        num_enemies=int(s2["num_enemies"]),
        num_guns=int(s2["num_guns"]),
        max_steps=int(s2["max_steps"]),
    )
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

    # 4. Run 5 matched ablations (49,152 steps, seed 0) + eval on 200 unseen 21x21 mazes
    print("=== [4/6] Running 5 Ablations in parallel (workers=3, 49,152 steps each) ===", flush=True)
    abl_root = Path("checkpoints/ablations")
    abl_root.mkdir(parents=True, exist_ok=True)
    abl_specs: List[Tuple[str, str, List[str]]] = [
        ("jepa_no_mask", "jepa", ["--no_spatial_masking"]),
        ("jepa_frozen", "jepa", ["--freeze_encoder"]),
        ("transformer_k32", "transformer", ["--context_len", "32"]),
        ("transformer_shaping", "transformer", ["--shaping", "--no_curriculum"]),
        ("jepa_shaping", "jepa", ["--shaping", "--no_curriculum"]),
    ]

    abl_cfg_path = abl_root / "ablation_cfg.yaml"
    abl_cfg = yaml.safe_load(open("configs/experiment.yaml", "r", encoding="utf-8"))
    abl_cfg["ppo"]["rollout_steps"] = 64
    abl_cfg["ppo"]["total_timesteps"] = 49152
    abl_cfg["ppo"]["update_epochs"] = 2
    abl_cfg["ppo"]["eval_interval_updates"] = 6
    abl_cfg["ppo"]["eval_episodes"] = 16
    abl_cfg["agent"]["context_len"] = 8
    abl_cfg["agent"]["jepa_batch_size"] = 64
    with open(abl_cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(abl_cfg, f)

    cpu_total = os.cpu_count() or 8
    workers = 3
    threads_pw = max(1, min(16, cpu_total) // workers)
    wt_map: Dict[str, float] = {}
    for i in range(0, len(abl_specs), workers):
        batch = abl_specs[i : i + workers]
        procs = []
        for name, atype, flags in batch:
            rdir = abl_root / name
            rdir.mkdir(parents=True, exist_ok=True)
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

    # 5. Record fresh split-screen GIF + JEPA-win 21x21 GIF
    print("=== [5/6] Recording side-by-side & JEPA-win 21x21 GIFs ===", flush=True)
    run_side_by_side(
        ckpt_a=results["main"]["transformer"]["ckpt_paths"][0],
        ckpt_b=results["main"]["jepa"]["ckpt_paths"][0],
        seed=100_007,
        maze_size=full_env_cfg.maze_size,
        num_enemies=full_env_cfg.num_enemies,
        num_guns=full_env_cfg.num_guns,
        max_steps=full_env_cfg.max_steps,
        fog_of_war=True,
        record_path="results/side_by_side_replay.gif",
        fps=10,
        cell_size=20,
        headless=True,
        deterministic=False,
        policy_seed=0,
    )

    # Find best seed checkpoint for JEPA and scan for a clean JEPA-win / Transformer-loss seed
    best_jp_idx = max(range(len(seeds)), key=lambda idx: results["main"]["jepa"]["seed_evals"][idx]["success_rate"])
    ckpt_a_win = results["main"]["transformer"]["ckpt_paths"][best_jp_idx]
    ckpt_b_win = results["main"]["jepa"]["ckpt_paths"][best_jp_idx]

    best_match = None
    for mseed in range(100_000, 100_080):
        for pseed in range(3):
            ia, ib = run_side_by_side(
                ckpt_a=ckpt_a_win,
                ckpt_b=ckpt_b_win,
                seed=mseed,
                maze_size=full_env_cfg.maze_size,
                num_enemies=full_env_cfg.num_enemies,
                num_guns=full_env_cfg.num_guns,
                max_steps=full_env_cfg.max_steps,
                fog_of_war=True,
                record_path=None,
                headless=True,
                deterministic=False,
                policy_seed=pseed,
            )
            if ib["outcome"] == "win":
                score = (1000.0 if ia["outcome"] != "win" else 0.0) + (ib["episode_return"] - ia["episode_return"])
                if best_match is None or score > best_match[0]:
                    best_match = (score, mseed, pseed, ia, ib)
                if ia["outcome"] != "win":
                    break
        if best_match is not None and best_match[3]["outcome"] != "win":
            break

    if best_match is not None:
        _, mseed, pseed, ia, ib = best_match
        print(
            f"Recording JEPA win GIF: seed={mseed} policy_seed={pseed} | "
            f"A={ia['outcome']} ({ia['steps']} steps, {ia['episode_return']:+.2f}) | "
            f"B=WIN ({ib['steps']} steps, {ib['episode_return']:+.2f})",
            flush=True,
        )
        run_side_by_side(
            ckpt_a=ckpt_a_win,
            ckpt_b=ckpt_b_win,
            seed=mseed,
            maze_size=full_env_cfg.maze_size,
            num_enemies=full_env_cfg.num_enemies,
            num_guns=full_env_cfg.num_guns,
            max_steps=full_env_cfg.max_steps,
            fog_of_war=True,
            record_path="results/jepa_win_21x21.gif",
            fps=12,
            cell_size=20,
            headless=True,
            deterministic=False,
            policy_seed=pseed,
        )
        results["jepa_win_replay"] = {
            "seed_idx": best_jp_idx,
            "ckpt_a": ckpt_a_win,
            "ckpt_b": ckpt_b_win,
            "maze_seed": mseed,
            "policy_seed": pseed,
            "agent_a": {k: ia[k] for k in ("outcome", "steps", "episode_return", "guns_picked_up", "enemies_killed")},
            "agent_b": {k: ib[k] for k in ("outcome", "steps", "episode_return", "guns_picked_up", "enemies_killed")},
        }
        with open(res_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # 6. Generate all plots and results/summary.md
    print("=== [6/6] Generating plots & results/summary.md ===", flush=True)
    generate_plots_and_summary(res_json)
    print("=== ALL DONE! ===", flush=True)


if __name__ == "__main__":
    main()
