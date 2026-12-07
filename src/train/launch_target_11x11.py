"""Resumable multi-worker launcher for the 11x11 / 1-enemy target study (pilot & full grid).

Usage:
    # Phase 1 Pilot: 4 arms x seed 0 x 40 updates (327,680 steps)
    python -m src.train.launch_target_11x11 --mode pilot --workers 4 --device cpu

    # Phase 2 Full Grid: 4 arms x 10 seeds (0..9) x 124 updates (1,015,808 steps)
    python -m src.train.launch_target_11x11 --mode full --workers 4 --device cpu
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import pandas as pd

ARMS: List[Tuple[str, str, List[str]]] = [
    ("transformer", "transformer", []),
    ("transformer_vicreg", "transformer", ["--vicreg_only"]),
    ("jepa_joint", "jepa", []),
    ("jepa_detached", "jepa", ["--detach_encoder"]),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch pilot or full 10-seed 11x11/1e study with auto-resume.")
    parser.add_argument("--mode", choices=["pilot", "full"], required=True)
    parser.add_argument("--config", type=str, default="configs/target_11x11_1e.yaml")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--total_timesteps", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "pilot":
        seeds = args.seeds if args.seeds is not None else [0]
        total_steps = args.total_timesteps if args.total_timesteps is not None else 327_680  # 40 updates
        out_root = Path("checkpoints/target_11x11_1e_pilot")
    else:
        seeds = args.seeds if args.seeds is not None else list(range(10))
        total_steps = args.total_timesteps if args.total_timesteps is not None else 1_015_808  # 124 updates
        out_root = Path("checkpoints/target_11x11_1e")

    jobs = []
    for arm_name, agent_type, flags in ARMS:
        for s in seeds:
            rdir = out_root / f"{arm_name}_seed{s}"
            csv_p = rdir / "metrics.csv"
            lat_p = rdir / "latest.pt"
            resume_args: List[str] = []
            if lat_p.exists() and csv_p.exists():
                try:
                    df = pd.read_csv(csv_p)
                    if len(df) > 0:
                        done_steps = int(df["global_step"].iloc[-1])
                        if done_steps >= total_steps:
                            print(f"[SKIP] {arm_name}_seed{s} already complete ({done_steps:,} steps)", flush=True)
                            continue
                        resume_args = ["--resume", str(lat_p)]
                        print(f"[RESUME] {arm_name}_seed{s} from {done_steps:,} -> {total_steps:,} steps", flush=True)
                except Exception:
                    pass

            cmd = [
                sys.executable,
                "-m",
                "src.train.train",
                "--config",
                args.config,
                "--agent",
                agent_type,
                "--seed",
                str(s),
                "--total_timesteps",
                str(total_steps),
                "--output_dir",
                str(rdir),
                "--device",
                args.device,
                *flags,
                *resume_args,
            ]
            jobs.append((f"{arm_name}_seed{s}", rdir, cmd))

    cpu_total = os.cpu_count() or 8
    threads = max(1, min(16, cpu_total) // max(1, args.workers))
    print(f"Launching {len(jobs)} jobs (workers={args.workers}, threads/worker={threads}, device={args.device})", flush=True)

    for i in range(0, len(jobs), args.workers):
        batch = jobs[i : i + args.workers]
        procs = []
        t0 = time.perf_counter()
        for name, rdir, cmd in batch:
            rdir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            if args.device == "cpu":
                env["MAZE_JEPA_CPU_THREADS"] = str(threads)
            log_mode = "a" if "--resume" in cmd else "w"
            lf = open(rdir / "train.log", log_mode, encoding="utf-8")
            print(f"[LAUNCH] {name} -> {rdir}", flush=True)
            procs.append((name, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), lf))
        for name, p, lf in procs:
            rc = p.wait()
            lf.close()
            print(f"[DONE] {name} rc={rc} batch_elapsed={time.perf_counter()-t0:.1f}s", flush=True)
            if rc != 0:
                raise RuntimeError(f"Job {name} failed with exit code {rc}")


if __name__ == "__main__":
    main()
