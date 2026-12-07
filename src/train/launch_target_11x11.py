"""Resumable multi-worker launcher for the 11x11 / 1-enemy target study (pilot & full grid).

Supports local SSD training with safe Google Drive sync (--sync-dir) to avoid FUSE RAM crashes
and live stdout streaming when --workers 1 (recommended on Google Colab T4).

Usage:
    # Phase 1 Pilot (CPU)
    python -m src.train.launch_target_11x11 --mode pilot --workers 4 --device cpu

    # Phase 2 Full Grid (Colab GPU: local SSD + Drive sync, zero TensorFlow/TB overhead)
    python -m src.train.launch_target_11x11 --mode full --workers 1 --device cuda \
        --out-dir /content/work/checkpoints --sync-dir /content/drive/MyDrive/JEPA_V2_target_11x11_1e/checkpoints
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

ARMS: List[Tuple[str, str, List[str]]] = [
    ("transformer", "transformer", []),
    ("transformer_vicreg", "transformer", ["--vicreg_only"]),
    ("jepa_joint", "jepa", []),
    ("jepa_detached", "jepa", ["--detach_encoder"]),
]


def _copy_run_dir(src: Path, dst: Path) -> None:
    """Copy key checkpoint/log files safely (atomic per file) between local SSD and Drive."""
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file() and not item.name.endswith(".tmp"):
            tmp = dst / (item.name + ".tmp")
            shutil.copy2(item, tmp)
            tmp.replace(dst / item.name)


def _pull_from_sync(sync_root: Optional[Path], out_root: Path, run_name: str) -> None:
    """Restore an existing run directory from sync_root (e.g. Drive) into local SSD if missing or newer."""
    if sync_root is None:
        return
    sdir = sync_root / run_name
    ldir = out_root / run_name
    if not sdir.exists():
        return
    s_csv = sdir / "metrics.csv"
    l_csv = ldir / "metrics.csv"
    need_pull = not ldir.exists() or not l_csv.exists()
    if not need_pull and s_csv.exists():
        try:
            s_step = int(pd.read_csv(s_csv)["global_step"].iloc[-1])
            l_step = int(pd.read_csv(l_csv)["global_step"].iloc[-1])
            need_pull = s_step > l_step
        except Exception:
            need_pull = True
    if need_pull:
        print(f"[SYNC<-DRIVE] Restoring {run_name} from {sdir}", flush=True)
        _copy_run_dir(sdir, ldir)


def _push_to_sync(out_root: Path, sync_root: Optional[Path], run_name: str) -> None:
    """Safely mirror a finished run directory from local SSD to sync_root (e.g. Drive)."""
    if sync_root is None:
        return
    ldir = out_root / run_name
    sdir = sync_root / run_name
    t0 = time.perf_counter()
    _copy_run_dir(ldir, sdir)
    print(f"[SYNC->DRIVE] Saved {run_name} -> {sdir} ({time.perf_counter()-t0:.1f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch pilot or full 10-seed 11x11/1e study with auto-resume.")
    parser.add_argument("--mode", choices=["pilot", "full"], required=True)
    parser.add_argument("--config", type=str, default="configs/target_11x11_1e.yaml")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=None, help="Explicit CPU threads per worker (auto if omitted).")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default=None, help="Working checkpoint directory (use local SSD on Colab).")
    parser.add_argument("--sync-dir", type=str, default=None, help="Optional persistent mirror directory (e.g. Google Drive).")
    parser.add_argument("--disable-tb", action="store_true", help="Disable TensorBoard SummaryWriter (avoids TensorFlow RAM/VRAM overhead).")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--arms", type=str, nargs="*", default=None, help="Optional subset of arms to run.")
    parser.add_argument("--total_timesteps", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "pilot":
        seeds = args.seeds if args.seeds is not None else [0]
        total_steps = args.total_timesteps if args.total_timesteps is not None else 327_680  # 40 updates
        out_root = Path(args.out_dir) if args.out_dir else Path("checkpoints/target_11x11_1e_pilot")
    else:
        seeds = args.seeds if args.seeds is not None else list(range(10))
        total_steps = args.total_timesteps if args.total_timesteps is not None else 1_015_808  # 124 updates
        out_root = Path(args.out_dir) if args.out_dir else Path("checkpoints/target_11x11_1e")

    sync_root = Path(args.sync_dir) if args.sync_dir else None
    if sync_root is not None and sync_root.resolve() == out_root.resolve():
        sync_root = None

    selected_arms = ARMS
    if args.arms:
        allowed = set(args.arms)
        selected_arms = [a for a in ARMS if a[0] in allowed]
        if not selected_arms:
            raise ValueError(f"No valid arms in {args.arms}; expected subset of {[a[0] for a in ARMS]}")

    jobs = []
    skipped = 0
    for arm_name, agent_type, flags in selected_arms:
        for s in seeds:
            run_name = f"{arm_name}_seed{s}"
            _pull_from_sync(sync_root, out_root, run_name)
            rdir = out_root / run_name
            csv_p = rdir / "metrics.csv"
            lat_p = rdir / "latest.pt"
            resume_args: List[str] = []
            if lat_p.exists() and csv_p.exists():
                try:
                    df = pd.read_csv(csv_p)
                    if len(df) > 0:
                        done_steps = int(df["global_step"].iloc[-1])
                        if done_steps >= total_steps:
                            print(f"[SKIP] {run_name} already complete ({done_steps:,} steps)", flush=True)
                            if sync_root is not None and not (sync_root / run_name / "ckpt_upd124.pt").exists():
                                _push_to_sync(out_root, sync_root, run_name)
                            skipped += 1
                            continue
                        resume_args = ["--resume", str(lat_p)]
                        print(f"[RESUME] {run_name} from {done_steps:,} -> {total_steps:,} steps", flush=True)
                except Exception:
                    pass

            cmd = [
                sys.executable,
                "-u",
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
            jobs.append((run_name, rdir, cmd))

    cpu_total = os.cpu_count() or 8
    threads = args.threads if args.threads is not None else max(1, min(16, cpu_total) // max(1, args.workers))
    total_batches = (len(jobs) + args.workers - 1) // max(1, args.workers)
    print(
        f"Launching {len(jobs)} jobs ({skipped} already complete) in {total_batches} batch(es) "
        f"(workers={args.workers}, threads/worker={threads}, device={args.device}, "
        f"out_root={out_root}, sync_root={sync_root})",
        flush=True,
    )

    t_all = time.perf_counter()
    completed_batches = 0
    for i in range(0, len(jobs), args.workers):
        batch = jobs[i : i + args.workers]
        t0 = time.perf_counter()
        print(f"\n=== Batch {completed_batches + 1}/{total_batches} ===", flush=True)

        if args.workers == 1:
            # Stream live progress directly to stdout + train.log (prevents Colab idle timeout & shows live speed)
            name, rdir, cmd = batch[0]
            rdir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["MAZE_JEPA_CPU_THREADS"] = str(threads)
            env.setdefault("OMP_NUM_THREADS", str(threads))
            env.setdefault("MKL_NUM_THREADS", str(threads))
            if args.disable_tb:
                env["MAZE_JEPA_DISABLE_TB"] = "1"
            log_mode = "a" if "--resume" in cmd else "w"
            print(f"[LAUNCH] {name} -> {rdir}", flush=True)
            with open(rdir / "train.log", log_mode, encoding="utf-8") as lf:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
                assert proc.stdout is not None
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    lf.write(line)
                    lf.flush()
                rc = proc.wait()
            print(f"[DONE] {name} rc={rc} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
            if rc != 0:
                raise RuntimeError(f"Job {name} failed with exit code {rc}. Check {rdir / 'train.log'}")
            _push_to_sync(out_root, sync_root, name)
        else:
            procs = []
            for name, rdir, cmd in batch:
                rdir.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env["MAZE_JEPA_CPU_THREADS"] = str(threads)
                env.setdefault("OMP_NUM_THREADS", str(threads))
                env.setdefault("MKL_NUM_THREADS", str(threads))
                if args.disable_tb:
                    env["MAZE_JEPA_DISABLE_TB"] = "1"
                log_mode = "a" if "--resume" in cmd else "w"
                lf = open(rdir / "train.log", log_mode, encoding="utf-8")
                print(f"[LAUNCH] {name} -> {rdir}", flush=True)
                procs.append((name, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), lf))
            for name, p, lf in procs:
                rc = p.wait()
                lf.close()
                print(f"[DONE] {name} rc={rc} batch_elapsed={time.perf_counter()-t0:.1f}s", flush=True)
                if rc != 0:
                    raise RuntimeError(f"Job {name} failed with exit code {rc}. Check {out_root / name / 'train.log'}")
                _push_to_sync(out_root, sync_root, name)

        completed_batches += 1
        avg_batch = (time.perf_counter() - t_all) / completed_batches
        eta_min = avg_batch * (total_batches - completed_batches) / 60.0
        print(f"[PROGRESS] {completed_batches}/{total_batches} batches complete | ETA ~{eta_min:.1f} min", flush=True)


if __name__ == "__main__":
    main()
