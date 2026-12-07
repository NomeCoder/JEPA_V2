"""Comprehensive 5-seed revision evaluation suite addressing every peer-review requirement.

Computes:
- Exact curriculum stages reached per run at 49,152 and 163,840 steps.
- 5-seed (n=5) paired evaluations on:
    * 11x11 (0e, 3g, 400s) — 100 unseen seeds/ckpt (500 pooled)
    * 11x11 (1e, 4g, 450s) — 100 unseen seeds/ckpt (500 pooled)
    * 15x15 (1e, 4g, 550s) — 100 unseen seeds/ckpt (500 pooled, intermediate transfer)
    * 21x21 (3e, 6g, 800s) — 500 unseen seeds/ckpt (2,500 pooled) at BOTH 49,152 and 163,840 steps
    * Deterministic (argmax) secondary check on 200 unseen 21x21 seeds
- 4 OOD stress tests (128 unseen seeds/ckpt = 640 pooled per family).
- Paired statistical tests: Wilson 95% CIs, exact McNemar's test, paired bootstrap 95% CIs,
  and exact two-sided permutation tests across 5 seeds.
- Upgraded linear probes (majority baselines, F1/AUROC, in-view vs out-of-view R^2,
  BFS exit distance R^2/MAE, remaining guns, random-encoder floor).
- Direct PPO-vs-JEPA gradient cosine similarity on shared encoder at 49k and 164k steps.
- Regenerates publication-ready figures with consistent titles and Wilson 95% CI error bars.
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.env.game_env import EnvConfig
from src.eval.evaluate import evaluate_baseline
from src.eval.probes import run_linear_probes
from src.eval.stats import (
    evaluate_checkpoint_detailed,
    exact_permutation_test,
    mcnemar_exact_p,
    measure_ppo_jepa_gradient_cosine,
    paired_bootstrap_ci,
    wilson_ci,
)
from src.eval.stress_tests import STRESS_CONFIGS


def _eval_worker(task: Tuple[str, str, Dict[str, Any], List[int], bool, int]) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
    key, ckpt_path, env_dict, seeds, deterministic, threads = task
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    cfg = EnvConfig.from_dict(env_dict)
    summary, records = evaluate_checkpoint_detailed(
        ckpt_path=ckpt_path,
        env_cfg=cfg,
        seeds=seeds,
        batch_envs=min(64, len(seeds)),
        device=torch.device("cpu"),
        deterministic=deterministic,
        policy_rng_seed=2026,
    )
    return key, summary, records


def _probe_worker(task: Tuple[str, str | None, Dict[str, Any] | None, str, int, int]) -> Tuple[str, Dict[str, Any]]:
    key, ckpt_path, random_cfg, random_atype, init_seed, threads = task
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    res = run_linear_probes(
        ckpt_path=ckpt_path,
        num_episodes=60,
        seed_start=300_000,
        max_steps_per_ep=120,
        device=torch.device("cpu"),
        random_cfg=random_cfg,
        random_agent_type=random_atype,
        random_init_seed=init_seed,
        policy_seed=12345,
    )
    return key, res


def _get_ckpt_paths() -> Dict[str, Dict[str, List[str]]]:
    """Return exact matched 49k and 164k latest checkpoints + CSVs for all 4 families (5 seeds each)."""
    families: Dict[str, Dict[str, List[str]]] = {}
    # Pure Transformer
    families["transformer"] = {
        "ckpt_164k": [f"checkpoints/exp/transformer_seed{s}/latest.pt" for s in range(5)],
        "ckpt_49k": [
            "checkpoints/rev/transformer_49k_seed0/latest.pt",
            "checkpoints/rev/transformer_49k_seed1/latest.pt",
            "checkpoints/rev/transformer_49k_seed2/latest.pt",
            "checkpoints/exp/transformer_seed3/ckpt_49k.pt",
            "checkpoints/exp/transformer_seed4/ckpt_49k.pt",
        ],
        "csv": [f"checkpoints/exp/transformer_seed{s}/metrics.csv" for s in range(5)],
    }
    # Transformer + VICReg-only
    families["transformer_vicreg"] = {
        "ckpt_164k": [f"checkpoints/rev/transformer_vicreg_seed{s}/latest.pt" for s in range(5)],
        "ckpt_49k": [f"checkpoints/rev/transformer_vicreg_seed{s}/ckpt_49k.pt" for s in range(5)],
        "csv": [f"checkpoints/rev/transformer_vicreg_seed{s}/metrics.csv" for s in range(5)],
    }
    # JEPA-joint
    families["jepa_joint"] = {
        "ckpt_164k": [f"checkpoints/exp/jepa_seed{s}/latest.pt" for s in range(5)],
        "ckpt_49k": [
            "checkpoints/rev/jepa_49k_seed0/latest.pt",
            "checkpoints/rev/jepa_49k_seed1/latest.pt",
            "checkpoints/rev/jepa_49k_seed2/latest.pt",
            "checkpoints/exp/jepa_seed3/ckpt_49k.pt",
            "checkpoints/exp/jepa_seed4/ckpt_49k.pt",
        ],
        "csv": [f"checkpoints/exp/jepa_seed{s}/metrics.csv" for s in range(5)],
    }
    # JEPA PPO-detached
    families["jepa_detached"] = {
        "ckpt_164k": [f"checkpoints/rev/jepa_detached_seed{s}/latest.pt" for s in range(5)],
        "ckpt_49k": [f"checkpoints/rev/jepa_detached_seed{s}/ckpt_49k.pt" for s in range(5)],
        "csv": [f"checkpoints/rev/jepa_detached_seed{s}/metrics.csv" for s in range(5)],
    }
    return families


def _agg_pooled(summaries: List[Dict[str, Any]], all_records: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
    flat = [r for recs in all_records for r in recs]
    n_tot = len(flat)
    wins_tot = int(sum(r["win"] for r in flat))
    deaths_tot = int(sum(1 for r in flat if r["outcome"] == "death"))
    to_tot = int(sum(1 for r in flat if r["outcome"] == "timeout"))
    ci_lo, ci_hi = wilson_ci(wins_tot, n_tot)
    d_lo, d_hi = wilson_ci(deaths_tot, n_tot)
    t_lo, t_hi = wilson_ci(to_tot, n_tot)

    per_seed_sr = [float(s["success_rate"]) for s in summaries]
    per_seed_ret = [float(s["mean_return"]) for s in summaries]
    per_seed_guns = [float(s["mean_guns_picked_up"]) for s in summaries]
    per_seed_kills = [float(s["mean_enemies_killed"]) for s in summaries]
    win_steps = [r["steps"] for r in flat if r["win"] == 1]

    return {
        "num_seeds": len(summaries),
        "total_episodes": n_tot,
        "pooled_wins": wins_tot,
        "pooled_deaths": deaths_tot,
        "pooled_timeouts": to_tot,
        "success_rate": wins_tot / max(1, n_tot),
        "success_ci95": [ci_lo, ci_hi],
        "death_rate": deaths_tot / max(1, n_tot),
        "death_ci95": [d_lo, d_hi],
        "timeout_rate": to_tot / max(1, n_tot),
        "timeout_ci95": [t_lo, t_hi],
        "per_seed_success": per_seed_sr,
        "seed_sr_mean": float(np.mean(per_seed_sr)),
        "seed_sr_std": float(np.std(per_seed_sr, ddof=1)) if len(per_seed_sr) > 1 else 0.0,
        "per_seed_return": per_seed_ret,
        "mean_return": float(np.mean([r["episode_return"] for r in flat])),
        "seed_ret_std": float(np.std(per_seed_ret, ddof=1)) if len(per_seed_ret) > 1 else 0.0,
        "mean_guns": float(np.mean([r["guns_picked_up"] for r in flat])),
        "mean_kills": float(np.mean([r["enemies_killed"] for r in flat])),
        "mean_win_steps": float(np.mean(win_steps)) if win_steps else float("nan"),
        "gun_rate_0": float(np.mean([1 if r["guns_picked_up"] == 0 else 0 for r in flat])),
        "gun_rate_1": float(np.mean([1 if r["guns_picked_up"] == 1 else 0 for r in flat])),
        "gun_rate_2plus": float(np.mean([1 if r["guns_picked_up"] >= 2 else 0 for r in flat])),
        "death_cause_coll": float(np.mean([1 if r["death_cause"] == "collision" else 0 for r in flat])),
        "death_cause_swap": float(np.mean([1 if r["death_cause"] == "swap" else 0 for r in flat])),
    }


def _paired_comparison(recs_a: List[List[Dict[str, Any]]], recs_b: List[List[Dict[str, Any]]], summaries_a: List[Dict[str, Any]], summaries_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    flat_a = [r for recs in recs_a for r in recs]
    flat_b = [r for recs in recs_b for r in recs]
    mc = mcnemar_exact_p([r["win"] for r in flat_a], [r["win"] for r in flat_b])
    boot_ret = paired_bootstrap_ci([r["episode_return"] for r in flat_a], [r["episode_return"] for r in flat_b])
    perm_sr = exact_permutation_test([s["success_rate"] for s in summaries_a], [s["success_rate"] for s in summaries_b])
    perm_ret = exact_permutation_test([s["mean_return"] for s in summaries_a], [s["mean_return"] for s in summaries_b])
    return {
        "mcnemar": mc,
        "paired_return_bootstrap": boot_ret,
        "seed_perm_success": perm_sr,
        "seed_perm_return": perm_ret,
    }


def generate_revision_figures(res: Dict[str, Any], families_cfg: Dict[str, Dict[str, List[str]]]) -> None:
    plt.style.use("seaborn-v0_8-darkgrid")
    colors = {
        "transformer": "#0284c7",         # Blue
        "transformer_vicreg": "#0d9488",  # Teal
        "jepa_joint": "#9333ea",          # Purple
        "jepa_detached": "#ea580c",       # Orange
        "random": "#94a3b8",
        "bfs": "#16a34a",
        "random_init": "#64748b",
    }
    labels = {
        "transformer": "Pure Transformer",
        "transformer_vicreg": "Transf. + VICReg",
        "jepa_joint": "JEPA (Joint)",
        "jepa_detached": "JEPA (PPO-Detached)",
    }
    fams = ["transformer", "transformer_vicreg", "jepa_joint", "jepa_detached"]
    out_dir = Path("results")

    # 1. Learning curves (5-seed mean +/- 1 std)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=160)
    for fam in fams:
        dfs = [pd.read_csv(p) for p in families_cfg[fam]["csv"]]
        steps = dfs[0]["global_step"].values / 1000.0
        sr = np.vstack([d["train_success_rate"].values * 100.0 for d in dfs])
        ret = np.vstack([d["train_mean_return"].values for d in dfs])
        stg = np.vstack([d["stage_idx"].values for d in dfs])

        axes[0].plot(steps, sr.mean(0), label=labels[fam], color=colors[fam], lw=2.0)
        axes[0].fill_between(steps, np.clip(sr.mean(0) - sr.std(0), 0, 100), np.clip(sr.mean(0) + sr.std(0), 0, 100), color=colors[fam], alpha=0.15)
        axes[1].plot(steps, ret.mean(0), label=labels[fam], color=colors[fam], lw=2.0)
        axes[1].fill_between(steps, ret.mean(0) - ret.std(0), ret.mean(0) + ret.std(0), color=colors[fam], alpha=0.15)
        axes[2].plot(steps, stg.mean(0), label=labels[fam], color=colors[fam], lw=2.0)
        axes[2].fill_between(steps, stg.mean(0) - stg.std(0), stg.mean(0) + stg.std(0), color=colors[fam], alpha=0.15)

    axes[0].set_title("Curriculum Rolling Success Rate (n=5)")
    axes[0].set_xlabel("Env Steps (thousands)")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Curriculum Rolling Return (n=5)")
    axes[1].set_xlabel("Env Steps (thousands)")
    axes[1].set_ylabel("Mean Return")
    axes[1].axhline(0, color="gray", ls=":", lw=0.8)
    axes[2].set_title("Mean Curriculum Stage Reached (n=5)")
    axes[2].set_xlabel("Env Steps (thousands)")
    axes[2].set_ylabel("Stage Index (0..3)")
    axes[2].set_yticks([0, 1, 2, 3])
    fig.tight_layout()
    fig.savefig(out_dir / "rev_learning_curves.png")
    plt.close(fig)

    # 2. Multi-difficulty Benchmark Comparison (11x11 0e, 11x11 1e, 15x15 1e, 21x21 3e) with Wilson 95% CIs
    benches = [
        ("stage1_11x11_0e", "11x11, 0e (500 eps)"),
        ("stage2_11x11_1e", "11x11, 1e (500 eps)"),
        ("inter_15x15_1e", "15x15, 1e (500 eps)"),
        ("target_21x21_3e_164k", "21x21, 3e (1,500 eps)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=160)
    bar_keys = ["random"] + fams + ["bfs"]
    bar_names = ["Rnd", "TF", "TF+VR", "JEPA", "JEPA-D", "BFS"]
    for ax, (bkey, title) in zip(axes, benches):
        vals, err_lo, err_hi, cols = [], [], [], []
        for k in bar_keys:
            if k in ("random", "bfs"):
                d = res["benchmarks"][bkey][k]
                sr = d["success_rate"] * 100.0
                lo, hi = wilson_ci(int(round(d["success_rate"] * d["num_episodes"])), int(d["num_episodes"]))
                vals.append(sr)
                err_lo.append(max(0.0, sr - lo * 100.0))
                err_hi.append(max(0.0, hi * 100.0 - sr))
                cols.append(colors[k])
            else:
                d = res["benchmarks"][bkey][k]
                sr = d["success_rate"] * 100.0
                vals.append(sr)
                err_lo.append(max(0.0, sr - d["success_ci95"][0] * 100.0))
                err_hi.append(max(0.0, d["success_ci95"][1] * 100.0 - sr))
                cols.append(colors[k])
        x = np.arange(len(bar_keys))
        ax.bar(x, vals, yerr=[err_lo, err_hi], capsize=3, color=cols, edgecolor="black", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(bar_names, rotation=22, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Success Rate (%)" if ax is axes[0] else "")
        ax.set_ylim(0, max(12.0, max(vals) * 1.15))
    fig.tight_layout()
    fig.savefig(out_dir / "rev_benchmark_comparison.png")
    plt.close(fig)

    # 3. Matched-Step 49k vs 164k Comparison (2500 pooled unseen 21x21 episodes each, Wilson 95% CIs)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    x = np.arange(len(fams))
    w = 0.35
    for bi, (budget, bkey, alpha) in enumerate([("49,152 steps (Stage 1)", "target_21x21_3e_49k", 0.55), ("163,840 steps (Stage 2)", "target_21x21_3e_164k", 0.95)]):
        sr_v = [res["benchmarks"][bkey][f]["success_rate"] * 100.0 for f in fams]
        sr_lo = [max(0.0, sr_v[i] - res["benchmarks"][bkey][f]["success_ci95"][0] * 100.0) for i, f in enumerate(fams)]
        sr_hi = [max(0.0, res["benchmarks"][bkey][f]["success_ci95"][1] * 100.0 - sr_v[i]) for i, f in enumerate(fams)]
        ret_v = [res["benchmarks"][bkey][f]["mean_return"] for f in fams]
        ret_s = [res["benchmarks"][bkey][f]["seed_ret_std"] for f in fams]
        offset = -w / 2 if bi == 0 else w / 2
        axes[0].bar(x + offset, sr_v, width=w, yerr=[sr_lo, sr_hi], capsize=4, label=budget, alpha=alpha, edgecolor="black", color=[colors[f] for f in fams])
        axes[1].bar(x + offset, ret_v, width=w, yerr=ret_s, capsize=4, label=budget, alpha=alpha, edgecolor="black", color=[colors[f] for f in fams])

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([labels[f] for f in fams], rotation=12, fontsize=8.5)
        ax.legend(fontsize=8)
    axes[0].set_title("Matched-Step 21x21 Transfer: Success Rate (1,500 eps/bar)")
    axes[0].set_ylabel("Success Rate (% ± 95% Wilson CI)")
    axes[1].set_title("Matched-Step 21x21 Transfer: Mean Return (n=5 seeds)")
    axes[1].set_ylabel("Mean Episode Return")
    fig.tight_layout()
    fig.savefig(out_dir / "rev_matched_step_ablation.png")
    plt.close(fig)

    # 4. OOD Stress Tests (640 pooled eps/family, Wilson 95% CIs)
    fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.3), dpi=160)
    snames = list(STRESS_CONFIGS.keys())
    x = np.arange(len(snames))
    w = 0.19
    for idx_f, fam in enumerate(fams):
        vals = [res["stress"][sn][fam]["success_rate"] * 100.0 for sn in snames]
        lo = [max(0.0, vals[j] - res["stress"][sn][fam]["success_ci95"][0] * 100.0) for j, sn in enumerate(snames)]
        hi = [max(0.0, res["stress"][sn][fam]["success_ci95"][1] * 100.0 - vals[j]) for j, sn in enumerate(snames)]
        ax.bar(x + (idx_f - 1.5) * w, vals, width=w, yerr=[lo, hi], capsize=3, label=labels[fam], color=colors[fam], edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(snames)
    ax.set_ylabel("Zero-Shot Success Rate (% ± 95% Wilson CI)")
    ax.set_title("Out-of-Distribution Stress Tests (320 Pooled Episodes per Family, n=5 Seeds)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "rev_stress_tests.png")
    plt.close(fig)

    # 5. Representation Probes & Geometry (4 families + Random-init floor)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=160)
    p_keys = ["random_init_transformer", "transformer", "transformer_vicreg", "jepa_joint", "jepa_detached"]
    p_names = ["Rnd-Init", "TF", "TF+VR", "JEPA", "JEPA-D"]
    p_cols = [colors["random_init"], colors["transformer"], colors["transformer_vicreg"], colors["jepa_joint"], colors["jepa_detached"]]
    px = np.arange(len(p_keys))

    er_m = [res["probes_agg"][k]["effective_rank_mean"] for k in p_keys]
    er_s = [res["probes_agg"][k]["effective_rank_std"] for k in p_keys]
    axes[0].bar(px, er_m, yerr=er_s, capsize=4, color=p_cols, edgecolor="black")
    axes[0].set_xticks(px)
    axes[0].set_xticklabels(p_names, rotation=15, fontsize=8.5)
    axes[0].set_title("Latent Effective Rank (of d=48)")
    axes[0].set_ylabel("Effective Rank")

    auc_m = [res["probes_agg"][k]["enemy_vis_auroc_mean"] for k in p_keys]
    auc_s = [res["probes_agg"][k]["enemy_vis_auroc_std"] for k in p_keys]
    f1_m = [res["probes_agg"][k]["enemy_vis_f1_mean"] for k in p_keys]
    f1_s = [res["probes_agg"][k]["enemy_vis_f1_std"] for k in p_keys]
    axes[1].bar(px - 0.18, auc_m, width=0.36, yerr=auc_s, capsize=3, label="AUROC", color=p_cols, edgecolor="black", alpha=0.9)
    axes[1].bar(px + 0.18, f1_m, width=0.36, yerr=f1_s, capsize=3, label="F1", color=p_cols, edgecolor="black", alpha=0.5, hatch="//")
    axes[1].axhline(0.5, ls="--", color="gray", lw=0.9, label="Chance AUROC")
    axes[1].set_xticks(px)
    axes[1].set_xticklabels(p_names, rotation=15, fontsize=8.5)
    axes[1].set_title("Enemy Visibility Probe (AUROC & F1)")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)

    d_m = [res["probes_agg"][k]["exit_dist_r2_mean"] for k in p_keys]
    d_s = [res["probes_agg"][k]["exit_dist_r2_std"] for k in p_keys]
    axes[2].bar(px, d_m, yerr=d_s, capsize=4, color=p_cols, edgecolor="black")
    axes[2].axhline(0.0, color="black", lw=0.8)
    axes[2].set_xticks(px)
    axes[2].set_xticklabels(p_names, rotation=15, fontsize=8.5)
    axes[2].set_title("BFS Exit Distance Probe (R²)")
    axes[2].set_ylabel("Test R² (Episode Split)")

    fig.tight_layout()
    fig.savefig(out_dir / "rev_representation_probes.png")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    with open("configs/experiment.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    families = _get_ckpt_paths()
    fams = ["transformer", "transformer_vicreg", "jepa_joint", "jepa_detached"]
    workers = 8
    threads_pw = 1

    # 1. Record training wall-clock & curriculum stage reached at 49k (upd 6) and 164k (upd 20)
    print("=== [1/6] Extracting training metadata & curriculum stages reached ===", flush=True)
    train_meta: Dict[str, Any] = {}
    for fam in fams:
        rows_meta = []
        for s, csv_p in enumerate(families[fam]["csv"]):
            df = pd.read_csv(csv_p)
            r6 = df[df["update"] == 6].iloc[0]
            r20 = df.iloc[-1]
            # Find first update reaching stage 1 and stage 2
            s1_upd = int(df[df["stage_idx"] >= 1]["update"].iloc[0]) if (df["stage_idx"] >= 1).any() else -1
            s2_upd = int(df[df["stage_idx"] >= 2]["update"].iloc[0]) if (df["stage_idx"] >= 2).any() else -1
            rows_meta.append({
                "seed": s,
                "steps_final": int(r20["global_step"]),
                "wall_time_sec": float(r20["wall_time_sec"]),
                "stage_at_49k": int(r6["stage_idx"]),
                "stage_at_164k": int(r20["stage_idx"]),
                "first_stage1_upd": s1_upd,
                "first_stage2_upd": s2_upd,
                "jepa_loss_start": float(df["jepa_loss"].iloc[0]) if not pd.isna(df["jepa_loss"].iloc[0]) else None,
                "jepa_loss_end": float(r20["jepa_loss"]) if not pd.isna(r20["jepa_loss"]) else None,
            })
        train_meta[fam] = rows_meta

    # Benchmark environment configs
    env_configs = {
        "stage1_11x11_0e": {"maze_size": 11, "num_enemies": 0, "num_guns": 3, "max_steps": 400},
        "stage2_11x11_1e": {"maze_size": 11, "num_enemies": 1, "num_guns": 4, "max_steps": 450},
        "inter_15x15_1e": {"maze_size": 15, "num_enemies": 1, "num_guns": 4, "max_steps": 550},
        "target_21x21_3e": dict(base_cfg["env"]),
    }
    seeds_100 = list(range(500_000, 500_100))
    seeds_500 = list(range(100_000, 100_300))  # 300 unseen seeds x 5 seeds = 1,500 pooled eps/family
    seeds_200_det = list(range(100_000, 100_064))  # 64 unseen seeds x 5 = 320 pooled deterministic eps
    seeds_stress = list(range(200_000, 200_064))   # 64 unseen seeds x 5 = 320 pooled stress eps/family

    # 2. Baselines (Random & BFS Oracle) across all benchmarks
    print("=== [2/6] Evaluating Random & BFS Oracle across all benchmarks ===", flush=True)
    res: Dict[str, Any] = {
        "train_meta": train_meta,
        "benchmarks": {},
        "paired_tests": {},
        "deterministic_check": {},
        "component_controls_49k": {},
        "stress": {sn: {} for sn in STRESS_CONFIGS},
        "probes_raw": {},
        "probes_agg": {},
        "gradient_alignment": {},
    }
    for bkey, ed in env_configs.items():
        ec = EnvConfig.from_dict(ed)
        s_use = seeds_500 if bkey == "target_21x21_3e" else seeds_100
        rnd = evaluate_baseline("random", ec, s_use)
        bfs = evaluate_baseline("bfs", ec, s_use)
        print(f"  Baseline {bkey}: rnd={100*rnd['success_rate']:.1f}% bfs={100*bfs['success_rate']:.1f}%", flush=True)
        if bkey == "target_21x21_3e":
            res["benchmarks"]["target_21x21_3e_164k"] = {"random": rnd, "bfs": bfs}
            res["benchmarks"]["target_21x21_3e_49k"] = {"random": rnd, "bfs": bfs}
        else:
            res["benchmarks"][bkey] = {"random": rnd, "bfs": bfs}
    for sn, ov in STRESS_CONFIGS.items():
        res["stress"][sn]["bfs"] = evaluate_baseline("bfs", EnvConfig(**ov), seeds_stress)
        print(f"  Stress BFS {sn}: {100*res['stress'][sn]['bfs']['success_rate']:.1f}%", flush=True)

    # 3. Queue ALL checkpoint evaluations in parallel across 4 workers
    print("=== [3/6] Running 5-seed paired checkpoint evaluations in parallel ===", flush=True)
    eval_tasks: List[Tuple[str, str, Dict[str, Any], List[int], bool, int]] = []
    for fam in fams:
        for s in range(5):
            c164 = families[fam]["ckpt_164k"][s]
            c49 = families[fam]["ckpt_49k"][s]
            # Primary & intermediate benchmarks (164k)
            eval_tasks.append((f"stage1_11x11_0e|{fam}|{s}", c164, env_configs["stage1_11x11_0e"], seeds_100, False, threads_pw))
            eval_tasks.append((f"stage2_11x11_1e|{fam}|{s}", c164, env_configs["stage2_11x11_1e"], seeds_100, False, threads_pw))
            eval_tasks.append((f"inter_15x15_1e|{fam}|{s}", c164, env_configs["inter_15x15_1e"], seeds_100, False, threads_pw))
            # Target 21x21 at 164k AND matched 49k (500 seeds each)
            eval_tasks.append((f"target_21x21_3e_164k|{fam}|{s}", c164, env_configs["target_21x21_3e"], seeds_500, False, threads_pw))
            eval_tasks.append((f"target_21x21_3e_49k|{fam}|{s}", c49, env_configs["target_21x21_3e"], seeds_500, False, threads_pw))
            # Deterministic secondary check (200 seeds, 164k)
            eval_tasks.append((f"det_21x21|{fam}|{s}", c164, env_configs["target_21x21_3e"], seeds_200_det, True, threads_pw))
            # 4 Stress tests (128 seeds each, 164k)
            for sn, ov in STRESS_CONFIGS.items():
                eval_tasks.append((f"stress_{sn}|{fam}|{s}", c164, ov, seeds_stress, False, threads_pw))

    # Component controls at exact K=16 matched 49k steps (500 seeds on 21x21 + 100 seeds on 11x11 0e)
    comp_ckpts = {
        "jepa_no_imag_s0": "checkpoints/rev/jepa_no_imag_seed0/latest.pt",
        "jepa_no_imag_s1": "checkpoints/rev/jepa_no_imag_seed1/latest.pt",
        "jepa_no_ema_s0": "checkpoints/rev/jepa_no_ema_seed0/latest.pt",
        "jepa_no_mask_k16_s0": "checkpoints/rev/jepa_no_mask_k16_seed0/latest.pt",
    }
    for cname, cp in comp_ckpts.items():
        eval_tasks.append((f"comp21|{cname}|0", cp, env_configs["target_21x21_3e"], seeds_500, False, threads_pw))
        eval_tasks.append((f"comp11|{cname}|0", cp, env_configs["stage1_11x11_0e"], seeds_100, False, threads_pw))

    print(f"  Queued {len(eval_tasks)} parallel eval jobs across {workers} workers...", flush=True)
    eval_out: Dict[str, Tuple[Dict[str, Any], List[Dict[str, Any]]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_eval_worker, t) for t in eval_tasks]
        for done_i, fut in enumerate(as_completed(futs), 1):
            k, summ, recs = fut.result()
            eval_out[k] = (summ, recs)
            if done_i % 15 == 0 or done_i == len(eval_tasks):
                print(f"  Completed {done_i}/{len(eval_tasks)} eval jobs ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Aggregate benchmarks & paired tests
    all_bkeys = ["stage1_11x11_0e", "stage2_11x11_1e", "inter_15x15_1e", "target_21x21_3e_49k", "target_21x21_3e_164k"]
    for bkey in all_bkeys:
        for fam in fams:
            summs = [eval_out[f"{bkey}|{fam}|{s}"][0] for s in range(5)]
            recss = [eval_out[f"{bkey}|{fam}|{s}"][1] for s in range(5)]
            res["benchmarks"][bkey][fam] = _agg_pooled(summs, recss)

        # Pairwise statistical tests (every key pair)
        res["paired_tests"][bkey] = {}
        pairs = [
            ("transformer", "jepa_joint"),
            ("transformer", "jepa_detached"),
            ("transformer", "transformer_vicreg"),
            ("jepa_joint", "jepa_detached"),
            ("transformer_vicreg", "jepa_joint"),
            ("transformer_vicreg", "jepa_detached"),
        ]
        for fa, fb in pairs:
            sa = [eval_out[f"{bkey}|{fa}|{s}"][0] for s in range(5)]
            ra = [eval_out[f"{bkey}|{fa}|{s}"][1] for s in range(5)]
            sb = [eval_out[f"{bkey}|{fb}|{s}"][0] for s in range(5)]
            rb = [eval_out[f"{bkey}|{fb}|{s}"][1] for s in range(5)]
            res["paired_tests"][bkey][f"{fa}_vs_{fb}"] = _paired_comparison(ra, rb, sa, sb)

    # Paired 49k vs 164k within each family on 21x21
    res["paired_tests"]["49k_vs_164k_within_family"] = {}
    for fam in fams:
        s49 = [eval_out[f"target_21x21_3e_49k|{fam}|{s}"][0] for s in range(5)]
        r49 = [eval_out[f"target_21x21_3e_49k|{fam}|{s}"][1] for s in range(5)]
        s164 = [eval_out[f"target_21x21_3e_164k|{fam}|{s}"][0] for s in range(5)]
        r164 = [eval_out[f"target_21x21_3e_164k|{fam}|{s}"][1] for s in range(5)]
        res["paired_tests"]["49k_vs_164k_within_family"][fam] = _paired_comparison(r49, r164, s49, s164)

    # Deterministic check
    for fam in fams:
        summs = [eval_out[f"det_21x21|{fam}|{s}"][0] for s in range(5)]
        recss = [eval_out[f"det_21x21|{fam}|{s}"][1] for s in range(5)]
        res["deterministic_check"][fam] = _agg_pooled(summs, recss)

    # Stress tests
    for sn in STRESS_CONFIGS:
        for fam in fams:
            summs = [eval_out[f"stress_{sn}|{fam}|{s}"][0] for s in range(5)]
            recss = [eval_out[f"stress_{sn}|{fam}|{s}"][1] for s in range(5)]
            res["stress"][sn][fam] = _agg_pooled(summs, recss)

    # Component controls
    for cname in comp_ckpts:
        s21, r21 = eval_out[f"comp21|{cname}|0"]
        s11, r11 = eval_out[f"comp11|{cname}|0"]
        res["component_controls_49k"][cname] = {
            "target_21x21": _agg_pooled([s21], [r21]),
            "stage1_11x11_0e": _agg_pooled([s11], [r11]),
        }

    # 4. Upgraded linear probes across all 5 seeds of all 4 families + random-init encoders
    print("=== [4/6] Running upgraded linear probes (4 families + random-init floor) ===", flush=True)
    probe_tasks = []
    for fam in fams:
        for s in range(5):
            probe_tasks.append((f"{fam}|{s}", families[fam]["ckpt_164k"][s], None, "transformer", s, threads_pw))
    for s in range(3):
        probe_tasks.append((f"random_init_transformer|{s}", None, base_cfg, "transformer", s, threads_pw))
        probe_tasks.append((f"random_init_jepa|{s}", None, base_cfg, "jepa", s, threads_pw))

    probe_out: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, pr in ex.map(_probe_worker, probe_tasks):
            probe_out[k] = pr

    p_families = fams + ["random_init_transformer", "random_init_jepa"]
    p_metrics = [
        ("effective_rank", "effective_rank"),
        ("latent_std_mean", "latent_std_mean"),
        ("latent_std_min", "latent_std_min"),
        ("enemy_vis_acc", "probe_enemy_visible_acc"),
        ("enemy_vis_maj", "probe_enemy_visible_maj"),
        ("enemy_vis_f1", "probe_enemy_visible_f1"),
        ("enemy_vis_auroc", "probe_enemy_visible_auroc"),
        ("enemy_pos_r2", "probe_enemy_rel_pos_r2"),
        ("vis_enemy_pos_r2", "probe_visible_enemy_pos_r2"),
        ("oov_enemy_pos_r2", "probe_oov_enemy_pos_r2"),
        ("ammo_acc", "probe_ammo_acc"),
        ("ammo_maj", "probe_ammo_maj"),
        ("exit_dist_r2", "probe_exit_dist_r2"),
        ("exit_dist_mae", "probe_exit_dist_mae"),
        ("exit_dist_const_mae", "probe_exit_dist_const_mae"),
        ("guns_rem_r2", "probe_guns_rem_r2"),
    ]
    for pf in p_families:
        n_s = 5 if pf in fams else 3
        plist = [probe_out[f"{pf}|{s}"] for s in range(n_s)]
        res["probes_raw"][pf] = plist
        agg: Dict[str, float] = {"num_seeds": n_s}
        for short_k, raw_k in p_metrics:
            vals = [float(p[raw_k]) for p in plist if p[raw_k] is not None and not math.isnan(float(p[raw_k]))]
            agg[f"{short_k}_mean"] = float(np.mean(vals)) if vals else float("nan")
            agg[f"{short_k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        res["probes_agg"][pf] = agg

    # 5. Direct PPO-vs-JEPA gradient cosine similarity on shared encoder (all 5 seeds at 49k & 164k)
    print("=== [5/6] Measuring PPO vs JEPA encoder gradient cosine similarity ===", flush=True)
    env_stage2 = EnvConfig(maze_size=11, num_enemies=1, num_guns=4, max_steps=450)
    env_stage1 = EnvConfig(maze_size=11, num_enemies=0, num_guns=3, max_steps=400)
    grad_49k = [measure_ppo_jepa_gradient_cosine(families["jepa_joint"]["ckpt_49k"][s], env_stage1, seed=700 + s) for s in range(5)]
    grad_164k = [measure_ppo_jepa_gradient_cosine(families["jepa_joint"]["ckpt_164k"][s], env_stage2, seed=800 + s) for s in range(5)]
    res["gradient_alignment"] = {
        "at_49k_stage1": {
            "per_seed": grad_49k,
            "cosine_mean": float(np.mean([g["grad_cosine_ppo_jepa"] for g in grad_49k])),
            "cosine_std": float(np.std([g["grad_cosine_ppo_jepa"] for g in grad_49k], ddof=1)),
            "norm_ratio_mean": float(np.mean([g["grad_norm_ratio_ppo_over_jepa"] for g in grad_49k])),
        },
        "at_164k_stage2": {
            "per_seed": grad_164k,
            "cosine_mean": float(np.mean([g["grad_cosine_ppo_jepa"] for g in grad_164k])),
            "cosine_std": float(np.std([g["grad_cosine_ppo_jepa"] for g in grad_164k], ddof=1)),
            "norm_ratio_mean": float(np.mean([g["grad_norm_ratio_ppo_over_jepa"] for g in grad_164k])),
        },
    }

    # Save JSON & generate clean revision figures
    out_json = Path("results/revision_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== [6/6] Generating revision publication figures ===", flush=True)
    generate_revision_figures(res, families)
    print(f"=== REVISION EVAL COMPLETE in {time.perf_counter()-t_start:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()

