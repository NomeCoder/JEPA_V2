"""Phase 3 evaluation, seed-level statistical inference, plots, and RESULTS.md generator
for the pre-registered 11x11 / 1-enemy 10-seed study (configs/target_11x11_1e.yaml).

Usage:
    python -m src.eval.eval_target_11x11 \
        --ckpt-root checkpoints/target_11x11_1e \
        --out-dir results/target_11x11_1e \
        --device auto
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.env.game_env import EnvConfig
from src.eval.evaluate import evaluate_baseline
from src.eval.stats import (
    bootstrap_seed_ci,
    bootstrap_seed_diff_ci,
    cliffs_delta,
    evaluate_checkpoint_detailed,
    exact_permutation_test,
    fisher_exact_collapse,
    holm_correction,
    mcnemar_exact_p,
    paired_bootstrap_ci,
    wilson_ci,
)

ARMS: List[str] = ["transformer", "transformer_vicreg", "jepa_joint", "jepa_detached"]
ARM_LABELS: Dict[str, str] = {
    "transformer": "Pure Transformer",
    "transformer_vicreg": "Transf. + VICReg",
    "jepa_joint": "JEPA (Joint)",
    "jepa_detached": "JEPA (Detached)",
}
ARM_COLORS: Dict[str, str] = {
    "transformer": "#D62728",
    "transformer_vicreg": "#1F77B4",
    "jepa_joint": "#2CA02C",
    "jepa_detached": "#9467BD",
}


def build_eval_suites(base_env_dict: Dict[str, Any], quick: bool = False) -> Dict[str, Dict[str, Any]]:
    """Build the four pre-registered unseen evaluation suites."""
    return {
        "target_11x11_1e": {
            "label": "11x11 / 1e (Target)",
            "env_cfg": EnvConfig.from_dict(
                {**base_env_dict, "maze_size": 11, "num_enemies": 1, "num_guns": 4, "max_steps": 450}
            ),
            "seeds": list(range(500_000, 500_000 + (20 if quick else 200))),
        },
        "retention_11x11_0e": {
            "label": "11x11 / 0e (Retention)",
            "env_cfg": EnvConfig.from_dict(
                {**base_env_dict, "maze_size": 11, "num_enemies": 0, "num_guns": 3, "max_steps": 400}
            ),
            "seeds": list(range(600_000, 600_000 + (10 if quick else 100))),
        },
        "transfer_15x15_1e": {
            "label": "15x15 / 1e (Transfer)",
            "env_cfg": EnvConfig.from_dict(
                {**base_env_dict, "maze_size": 15, "num_enemies": 1, "num_guns": 4, "max_steps": 550}
            ),
            "seeds": list(range(700_000, 700_000 + (10 if quick else 100))),
        },
        "transfer_21x21_3e": {
            "label": "21x21 / 3e (Transfer)",
            "env_cfg": EnvConfig.from_dict(
                {**base_env_dict, "maze_size": 21, "num_enemies": 3, "num_guns": 6, "max_steps": 800}
            ),
            "seeds": list(range(800_000, 800_000 + (20 if quick else 300))),
        },
    }


def _resolve_ckpt_path(run_dir: Path, upd: int, fallback_latest: bool = False) -> Path:
    p = run_dir / f"ckpt_upd{upd}.pt"
    if p.exists():
        return p
    if fallback_latest and (run_dir / "latest.pt").exists():
        return run_dir / "latest.pt"
    raise FileNotFoundError(f"Expected checkpoint not found: {p}")


def _save_cache(cache_path: Path, cache: Dict[str, Any]) -> None:
    tmp = cache_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    tmp.replace(cache_path)


def _compact_eval_entry(summary: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "success_rate": float(summary["success_rate"]),
        "wins": int(summary["wins"]),
        "num_episodes": int(summary["num_episodes"]),
        "wilson_95_lo": float(summary["wilson_95_lo"]),
        "wilson_95_hi": float(summary["wilson_95_hi"]),
        "mean_return": float(summary["mean_return"]),
        "death_rate": float(summary.get("death_rate", 0.0)),
        "timeout_rate": float(summary.get("timeout_rate", 0.0)),
        "mean_guns": float(summary.get("mean_guns_picked_up", 0.0)),
        "mean_kills": float(summary.get("mean_enemies_killed", 0.0)),
        "mean_steps": float(summary.get("mean_steps", 0.0)),
        "trainable_params": int(summary.get("trainable_params", 0)),
        "ep_wins": [int(r["win"]) for r in records],
        "ep_returns": [round(float(r["episode_return"]), 4) for r in records],
    }


def extract_training_summary(
    ckpt_root: Path,
    arms: Sequence[str],
    seeds: Sequence[int],
    final_upd: int,
    final_target_sr_map: Dict[Tuple[str, int], float],
) -> Tuple[pd.DataFrame, Dict[Tuple[str, int], pd.DataFrame]]:
    rows: List[Dict[str, Any]] = []
    curves: Dict[Tuple[str, int], pd.DataFrame] = {}
    for arm in arms:
        for s in seeds:
            csv_p = ckpt_root / f"{arm}_seed{s}" / "metrics.csv"
            df = pd.read_csv(csv_p)
            curves[(arm, s)] = df
            r_last = df.iloc[-1]
            s1_rows = df[df["stage_idx"] >= 1]
            s2_rows = df[df["stage_idx"] >= 2]
            stage1_upd = int(s1_rows["update"].iloc[0]) if len(s1_rows) else -1
            stage2_upd = int(s2_rows["update"].iloc[0]) if len(s2_rows) else -1

            # Peak Stage 2 rolling SR strictly after onset (skip first row of Stage 2 where rolling queue was just reset)
            st2 = df[df["stage_idx"] == 2]
            if len(st2) > 1:
                st2_after = st2.iloc[1:]
                # Prefer updates once rolling window is populated; fallback to all post-onset Stage 2 updates
                peak_rolling_sr = float(st2_after["train_success_rate"].max())
                peak_upd = int(st2_after.loc[st2_after["train_success_rate"].idxmax(), "update"])
                final_rolling_sr = float(st2_after["train_success_rate"].iloc[-1])
                final_jepa_loss = float(st2_after["jepa_loss"].iloc[-1]) if "jepa_loss" in st2_after else float("nan")
                final_erank = float(st2_after["latent_effective_rank"].iloc[-1]) if "latent_effective_rank" in st2_after else float("nan")
                final_std_mean = float(st2_after["latent_std_mean"].iloc[-1]) if "latent_std_mean" in st2_after else float("nan")
                final_shoot_freq = float(st2_after["train_shoot_freq"].iloc[-1]) if "train_shoot_freq" in st2_after else float("nan")
                final_train_kills = float(st2_after["train_mean_kills"].iloc[-1]) if "train_mean_kills" in st2_after else 0.0
                max_train_kills = float(st2_after["train_mean_kills"].max()) if "train_mean_kills" in st2_after else 0.0
            else:
                peak_rolling_sr = 0.0
                peak_upd = -1
                final_rolling_sr = float(r_last["train_success_rate"])
                final_jepa_loss = float(r_last.get("jepa_loss", float("nan")))
                final_erank = float(r_last.get("latent_effective_rank", float("nan")))
                final_std_mean = float(r_last.get("latent_std_mean", float("nan")))
                final_shoot_freq = float(r_last.get("train_shoot_freq", float("nan")))
                final_train_kills = float(r_last.get("train_mean_kills", 0.0))
                max_train_kills = float(df["train_mean_kills"].max()) if "train_mean_kills" in df else 0.0

            final_unseen_sr = final_target_sr_map[(arm, s)]
            collapsed_raw = bool(peak_rolling_sr > 0.0 and final_unseen_sr < 0.5 * peak_rolling_sr)
            collapsed_floored = bool(peak_rolling_sr >= 0.05 and final_unseen_sr < 0.5 * peak_rolling_sr)

            rows.append(
                {
                    "arm": arm,
                    "seed": int(s),
                    "final_update": int(r_last["update"]),
                    "final_global_step": int(r_last["global_step"]),
                    "trainable_params": int(r_last.get("trainable_params", 0)),
                    "wall_time_sec": float(r_last.get("wall_time_sec", 0.0)),
                    "fps": float(r_last.get("fps", 0.0)),
                    "stage1_upd": stage1_upd,
                    "stage2_upd": stage2_upd,
                    "peak_stage2_rolling_sr": peak_rolling_sr,
                    "peak_stage2_upd": peak_upd,
                    "final_rolling_sr": final_rolling_sr,
                    "final_unseen_target_sr": final_unseen_sr,
                    "collapsed_floored": int(collapsed_floored),
                    "collapsed_raw": int(collapsed_raw),
                    "final_jepa_loss": final_jepa_loss,
                    "final_effective_rank": final_erank,
                    "final_latent_std_mean": final_std_mean,
                    "final_shoot_freq": final_shoot_freq,
                    "final_train_kills": final_train_kills,
                    "max_train_kills": max_train_kills,
                }
            )
    return pd.DataFrame(rows), curves


def plot_figures(
    out_dir: Path,
    arms: Sequence[str],
    seeds: Sequence[int],
    ckpt_updates: Sequence[int],
    final_upd: int,
    curves: Dict[Tuple[str, int], pd.DataFrame],
    per_seed_df: pd.DataFrame,
    agg_df: pd.DataFrame,
    train_df: pd.DataFrame,
    baselines: Dict[str, Dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Training curves per seed (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, arm in zip(axes.flat, arms):
        color = ARM_COLORS[arm]
        all_u = sorted({int(u) for s in seeds for u in curves[(arm, s)]["update"].tolist()})
        mat = np.full((len(seeds), len(all_u)), np.nan, dtype=np.float64)
        u_to_i = {u: i for i, u in enumerate(all_u)}
        for r_i, s in enumerate(seeds):
            df = curves[(arm, s)]
            st2 = df[df["stage_idx"] == 2]
            if len(st2) > 1:
                st2 = st2.iloc[1:]
                xs = st2["update"].values
                ys = 100.0 * st2["train_success_rate"].values
                ax.plot(xs, ys, color=color, alpha=0.28, linewidth=1.0)
                for u_val, y_val in zip(xs, ys):
                    mat[r_i, u_to_i[int(u_val)]] = y_val
        valid_cols = np.sum(~np.isnan(mat), axis=0) >= max(1, len(seeds) // 2)
        xs_m = np.array(all_u)[valid_cols]
        mean_y = np.nanmean(mat[:, valid_cols], axis=0)
        std_y = np.nanstd(mat[:, valid_cols], axis=0)
        if len(xs_m):
            ax.plot(xs_m, mean_y, color=color, linewidth=2.4, label="Arm mean")
            ax.fill_between(xs_m, np.clip(mean_y - std_y, 0, 100), np.clip(mean_y + std_y, 0, 100), color=color, alpha=0.16)
        ax.axhline(35.0, color="black", linestyle="--", linewidth=1.0, alpha=0.6, label="H4 threshold (35%)")
        for cu in ckpt_updates:
            ax.axvline(cu, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_title(ARM_LABELS[arm], fontweight="bold")
        ax.set_ylim(-2, 100)
        ax.legend(loc="upper left", fontsize=8)
    fig.supxlabel("PPO Update (8,192 env steps / update)")
    fig.supylabel("Stage 2 (11x11 / 1e) Rolling 64-ep Success Rate (%)")
    fig.suptitle("Stage 2 Training Curves per Seed (All 10 Seeds + Arm Mean ± 1 SD)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves_per_seed.png", dpi=180)
    plt.close(fig)

    # 2. Success vs Checkpoint (164k, 508k, 1.016M)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    step_labels = [f"u{u}\n({u * 8192 / 1000:.0f}k)" for u in ckpt_updates]
    x_pos = np.arange(len(ckpt_updates))
    offsets = np.linspace(-0.12, 0.12, len(arms))
    for off, arm in zip(offsets, arms):
        sub = agg_df[(agg_df["suite"] == "target_11x11_1e") & (agg_df["deterministic"] == 0) & (agg_df["arm"] == arm)]
        sub = sub.set_index("ckpt_upd").loc[list(ckpt_updates)]
        ys = 100.0 * sub["seed_mean_sr"].values
        lo = ys - 100.0 * sub["boot_95_lo"].values
        hi = 100.0 * sub["boot_95_hi"].values - ys
        ax.errorbar(
            x_pos + off,
            ys,
            yerr=[np.maximum(0, lo), np.maximum(0, hi)],
            marker="o",
            linewidth=2.0,
            capsize=4,
            color=ARM_COLORS[arm],
            label=ARM_LABELS[arm],
        )
    ax.axhline(100.0 * baselines["random"]["target_11x11_1e"]["success_rate"], color="gray", linestyle="--", label="Random")
    ax.axhline(100.0 * baselines["bfs"]["target_11x11_1e"]["success_rate"], color="black", linestyle="-.", label="BFS Oracle")
    ax.axhline(35.0, color="#FF7F0E", linestyle=":", linewidth=1.2, label="35% Reference")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(step_labels)
    ax.set_ylabel("Unseen 11x11 / 1e Success Rate (%) — Seed Mean ± 95% Boot CI")
    ax.set_title("Primary Target Performance Across Checkpoints (n = 10 Seeds / Arm)", fontweight="bold")
    ax.set_ylim(-2, 100)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "success_vs_checkpoint.png", dpi=180)
    plt.close(fig)

    # 3. Per-seed dot plots at final checkpoint (SR + Mean Return)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))
    rng = np.random.default_rng(42)
    final_sub = per_seed_df[
        (per_seed_df["ckpt_upd"] == final_upd)
        & (per_seed_df["suite"] == "target_11x11_1e")
        & (per_seed_df["deterministic"] == 0)
    ]
    collapse_map = {(r["arm"], int(r["seed"])): int(r["collapsed_floored"]) for _, r in train_df.iterrows()}
    for idx, arm in enumerate(arms):
        sub = final_sub[final_sub["arm"] == arm]
        color = ARM_COLORS[arm]
        jitter = rng.uniform(-0.14, 0.14, size=len(sub))
        for j_off, (_, row) in zip(jitter, sub.iterrows()):
            is_col = collapse_map.get((arm, int(row["seed"])), 0) == 1
            marker = "x" if is_col else "o"
            mcol = "black" if is_col else color
            ax1.scatter(idx + j_off, 100.0 * row["success_rate"], color=mcol, marker=marker, s=48, zorder=3)
            ax2.scatter(idx + j_off, row["mean_return"], color=mcol, marker=marker, s=48, zorder=3)
        sr_ci = bootstrap_seed_ci(sub["success_rate"].values, n_boot=10_000, seed=2026)
        ret_ci = bootstrap_seed_ci(sub["mean_return"].values, n_boot=10_000, seed=2026)
        ax1.errorbar(
            idx,
            100.0 * sr_ci["mean"],
            yerr=[[100.0 * (sr_ci["mean"] - sr_ci["ci_lo"])], [100.0 * (sr_ci["ci_hi"] - sr_ci["mean"])]],
            fmt="D",
            color=color,
            markersize=7,
            capsize=5,
            linewidth=2.0,
            zorder=4,
        )
        ax2.errorbar(
            idx,
            ret_ci["mean"],
            yerr=[[ret_ci["mean"] - ret_ci["ci_lo"]], [ret_ci["ci_hi"] - ret_ci["mean"]]],
            fmt="D",
            color=color,
            markersize=7,
            capsize=5,
            linewidth=2.0,
            zorder=4,
        )
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([ARM_LABELS[a] for a in arms], rotation=15, ha="right")
    ax1.set_ylabel("Unseen Target Success Rate (%)")
    ax1.set_title("Final Checkpoint Target SR per Seed (× = Collapsed)")
    ax1.set_ylim(-2, max(45, 100.0 * final_sub["success_rate"].max() + 10))
    ax2.set_ylabel("Unseen Target Mean Episode Return")
    ax2.set_title("Final Checkpoint Target Return per Seed (× = Collapsed)")
    fig.suptitle(f"Per-Seed Distributions at Final Checkpoint (u{final_upd}, n = {len(seeds)} Seeds/Arm)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "per_seed_dotplots.png", dpi=180)
    plt.close(fig)

    # 4. Retention and Zero-Shot Transfer grouped bars at final checkpoint
    suites_order = ["target_11x11_1e", "retention_11x11_0e", "transfer_15x15_1e", "transfer_21x21_3e"]
    suite_titles = ["11x11/1e\n(Target)", "11x11/0e\n(Retention)", "15x15/1e\n(Zero-shot)", "21x21/3e\n(Zero-shot)"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(suites_order))
    width = 0.14
    all_groups = ["random", *arms, "bfs"]
    group_labels = {"random": "Random", **ARM_LABELS, "bfs": "BFS Oracle"}
    group_colors = {"random": "#7F7F7F", **ARM_COLORS, "bfs": "#111111"}
    for g_i, g in enumerate(all_groups):
        pos = x + (g_i - (len(all_groups) - 1) / 2.0) * width
        ys, err_lo, err_hi = [], [], []
        for sk in suites_order:
            if g in ("random", "bfs"):
                v = 100.0 * baselines[g][sk]["success_rate"]
                ys.append(v)
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                row = agg_df[
                    (agg_df["ckpt_upd"] == final_upd)
                    & (agg_df["suite"] == sk)
                    & (agg_df["deterministic"] == 0)
                    & (agg_df["arm"] == g)
                ].iloc[0]
                v = 100.0 * row["seed_mean_sr"]
                ys.append(v)
                err_lo.append(max(0.0, v - 100.0 * row["boot_95_lo"]))
                err_hi.append(max(0.0, 100.0 * row["boot_95_hi"] - v))
        ax.bar(
            pos,
            ys,
            width=width * 0.92,
            yerr=[err_lo, err_hi] if g not in ("random", "bfs") else None,
            capsize=3,
            color=group_colors[g],
            alpha=0.88,
            label=group_labels[g],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(suite_titles)
    ax.set_ylabel("Unseen Success Rate (%) — Seed Mean ± 95% Boot CI")
    ax.set_title(f"Target, Stage-1 Retention, and Zero-Shot Transfer at u{final_upd}", fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(ncol=3, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "retention_and_transfer.png", dpi=180)
    plt.close(fig)


def write_results_markdown(
    out_dir: Path,
    arms: Sequence[str],
    seeds: Sequence[int],
    ckpt_updates: Sequence[int],
    final_upd: int,
    agg_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    collapse_df: pd.DataFrame,
    collapse_tests_df: pd.DataFrame,
    h3_df: pd.DataFrame,
    h5_df: pd.DataFrame,
    train_df: pd.DataFrame,
    baselines: Dict[str, Dict[str, Any]],
) -> None:
    lines: List[str] = []
    lines.append("# Results: Pre-Registered `11x11 / 1 Enemy` 10-Seed Study\n")
    lines.append(
        f"- **Seeds per arm:** `n = {len(seeds)}` ({min(seeds)}..{max(seeds)}), independent runs\n"
        f"- **Checkpoints evaluated:** updates `{list(ckpt_updates)}` (final = `u{final_upd}`, `{final_upd * 8192:,}` steps)\n"
        f"- **Primary unit of inference:** Training seed (`n = {len(seeds)}`), exact two-sample permutation test + Holm correction (`alpha = 0.05`), seed-level bootstrap 95% CIs (`10,000` resamples), Cliff's delta.\n"
    )

    # Judge H1-H5 plainly from seed-level stats
    lines.append("## 1. Pre-Registered Hypothesis Verdicts (Seed-Level Primary Inference)\n")

    # H1
    h1_rows = collapse_tests_df[collapse_tests_df["arm_a"] == "transformer"]
    tf_col = int(collapse_df[collapse_df["arm"] == "transformer"]["collapsed_floored"].iloc[0])
    reg_cols = {
        r["arm"]: int(r["collapsed_floored"])
        for _, r in collapse_df[collapse_df["arm"] != "transformer"].iterrows()
    }
    sig_h1 = int((h1_rows["holm_p_fisher"] < 0.05).sum()) if len(h1_rows) else 0
    higher_all = all(tf_col > v for v in reg_cols.values())
    if sig_h1 == 3 and higher_all:
        h1_verdict = "**Supported**"
    elif sig_h1 >= 1 or (higher_all and tf_col > 0):
        h1_verdict = "**Partially Supported**"
    else:
        h1_verdict = "**Not Supported**"
    h1_detail = "; ".join(
        f"vs {r['arm_b']}: {tf_col}/{len(seeds)} vs {reg_cols[r['arm_b']]}/{len(seeds)} "
        f"(raw p={r['raw_p_fisher']:.4f}, Holm p={r['holm_p_fisher']:.4f})"
        for _, r in h1_rows.iterrows()
    )
    lines.append(f"- **H1 (Stability / Collapse Rate):** {h1_verdict} — {h1_detail}.")

    # H2
    h2_pairs = pair_df[
        (pair_df["ckpt_upd"] == final_upd)
        & (pair_df["metric"] == "success_rate")
        & (
            ((pair_df["arm_a"] == "transformer_vicreg") & (pair_df["arm_b"].isin(["jepa_joint", "jepa_detached"])))
            | ((pair_df["arm_b"] == "transformer_vicreg") & (pair_df["arm_a"].isin(["jepa_joint", "jepa_detached"])))
        )
    ]
    h2_all_ns = bool((h2_pairs["holm_p_perm"] >= 0.05).all()) if len(h2_pairs) else False
    h2_any_ns = bool((h2_pairs["holm_p_perm"] >= 0.05).any()) if len(h2_pairs) else False
    h2_verdict = "**Supported**" if h2_all_ns else ("**Partially Supported**" if h2_any_ns else "**Not Supported**")
    h2_detail = "; ".join(
        f"{r['arm_b']} - {r['arm_a']}: {100*r['diff_mean']:+.2f} pp "
        f"(95% boot CI [{100*r['boot_ci_lo']:+.2f}, {100*r['boot_ci_hi']:+.2f}] pp, "
        f"raw p={r['raw_p_perm']:.4f}, Holm p={r['holm_p_perm']:.4f}, Cliff δ={r['cliffs_delta']:+.2f})"
        for _, r in h2_pairs.iterrows()
    )
    lines.append(f"- **H2 (Regularizer vs. Prediction):** {h2_verdict} — {h2_detail}.")

    # H3
    h3_map = {r["metric"]: r for _, r in h3_df.iterrows()}
    jl_ok = (
        "final_jepa_loss" in h3_map
        and h3_map["final_jepa_loss"]["diff_detached_minus_joint"] < 0
        and h3_map["final_jepa_loss"]["raw_p_perm"] < 0.05
    )
    er_ok = (
        "final_effective_rank" in h3_map
        and h3_map["final_effective_rank"]["diff_detached_minus_joint"] > 0
        and h3_map["final_effective_rank"]["raw_p_perm"] < 0.05
    )
    sr_ns = "final_unseen_target_sr" in h3_map and h3_map["final_unseen_target_sr"]["raw_p_perm"] >= 0.05
    n_h3_ok = int(jl_ok) + int(er_ok) + int(sr_ns)
    h3_verdict = "**Supported**" if n_h3_ok == 3 else ("**Partially Supported**" if n_h3_ok >= 1 else "**Not Supported**")
    h3_detail = "; ".join(
        f"{m}: detached={r['mean_detached']:.4f} vs joint={r['mean_joint']:.4f} "
        f"(diff={r['diff_detached_minus_joint']:+.4f}, p={r['raw_p_perm']:.4f}, Cliff δ={r['cliffs_delta']:+.2f})"
        for m, r in h3_map.items()
    )
    lines.append(f"- **H3 (Detachment):** {h3_verdict} — {h3_detail}.")

    # H4
    arm_rolling = train_df.groupby("arm")["final_rolling_sr"].mean()
    arm_rolling_ge35 = train_df.groupby("arm")["final_rolling_sr"].apply(lambda s: int((s >= 0.35).sum()))
    best_roll_arm = str(arm_rolling.idxmax())
    best_roll_val = float(arm_rolling.max())
    final_agg_t = agg_df[
        (agg_df["ckpt_upd"] == final_upd) & (agg_df["suite"] == "target_11x11_1e") & (agg_df["deterministic"] == 0)
    ].set_index("arm")
    max_unseen_kills = float(final_agg_t["seed_mean_kills"].max())
    if best_roll_val >= 0.35:
        h4_verdict = "**Supported**"
    elif int(arm_rolling_ge35.max()) > 0:
        h4_verdict = "**Partially Supported** (arm mean < 35%, though individual seed(s) reached >= 35%)"
    else:
        h4_verdict = "**Not Supported**"
    lines.append(
        f"- **H4 (Learning the Task >= 35%):** {h4_verdict} — highest arm-mean final Stage 2 rolling SR is "
        f"`{best_roll_arm}` at **{100*best_roll_val:.1f}%** (unseen target SR = **{100*final_agg_t.loc[best_roll_arm, 'seed_mean_sr']:.1f}%**; "
        f"seeds >= 35% rolling SR: { {k: int(v) for k, v in arm_rolling_ge35.items()} }). "
        f"Max arm-mean unseen enemy kills/episode = **{max_unseen_kills:.4f}** "
        f"({'non-zero' if max_unseen_kills > 0 else 'ZERO across all unseen target episodes'})."
    )

    # H5
    if len(h5_df):
        shrunk_all = bool((h5_df["gap_change_final_minus_mid"] < 0).all())
        shrunk_any = bool((h5_df["gap_change_final_minus_mid"] < 0).any())
        h5_verdict = "**Supported**" if shrunk_all else ("**Partially Supported**" if shrunk_any else "**Not Supported**")
        h5_detail = "; ".join(
            f"vs {r['reg_arm']}: gap {100*r['gap_mid']:+.2f} pp (u{int(r['mid_upd'])}) -> "
            f"{100*r['gap_final']:+.2f} pp (u{int(r['final_upd'])}) (Δ={100*r['gap_change_final_minus_mid']:+.2f} pp)"
            for _, r in h5_df.iterrows()
        )
    else:
        h5_verdict = "**Not Evaluated** (single checkpoint)"
        h5_detail = "only one checkpoint available"
    lines.append(f"- **H5 (Instability Is Transient):** {h5_verdict} — {h5_detail}.\n")

    # Section 2: Aggregated Seed-Level Table at Final Checkpoint
    lines.append(f"## 2. Primary Seed-Level Results at Final Checkpoint (`u{final_upd}`, `{final_upd*8192:,}` Steps)\n")
    lines.append("| Arm / Baseline | Target `11x11/1e` SR (Seed Mean ± SD) | Seed 95% Boot CI | Target `det=True` SR | Mean Return | Guns/ep | Kills/ep | St1 `11x11/0e` Ret. | `15x15/1e` Transfer | `21x21/3e` Transfer |")
    lines.append("|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| `Random` | {100*baselines['random']['target_11x11_1e']['success_rate']:.1f}% | — | — | "
        f"{baselines['random']['target_11x11_1e']['mean_return']:+.2f} | "
        f"{baselines['random']['target_11x11_1e']['mean_guns_picked_up']:.2f} | "
        f"{baselines['random']['target_11x11_1e']['mean_enemies_killed']:.3f} | "
        f"{100*baselines['random']['retention_11x11_0e']['success_rate']:.1f}% | "
        f"{100*baselines['random']['transfer_15x15_1e']['success_rate']:.1f}% | "
        f"{100*baselines['random']['transfer_21x21_3e']['success_rate']:.1f}% |"
    )
    for arm in arms:
        def _get(suite: str, det: int = 0) -> pd.Series:
            return agg_df[
                (agg_df["ckpt_upd"] == final_upd)
                & (agg_df["suite"] == suite)
                & (agg_df["deterministic"] == det)
                & (agg_df["arm"] == arm)
            ].iloc[0]

        rt = _get("target_11x11_1e", 0)
        rdet = _get("target_11x11_1e", 1)
        rs1 = _get("retention_11x11_0e", 0)
        r15 = _get("transfer_15x15_1e", 0)
        r21 = _get("transfer_21x21_3e", 0)
        lines.append(
            f"| `{arm}` | **{100*rt['seed_mean_sr']:.1f}%** ± {100*rt['seed_std_sr']:.1f}% | "
            f"[{100*rt['boot_95_lo']:.1f}%, {100*rt['boot_95_hi']:.1f}%] | "
            f"{100*rdet['seed_mean_sr']:.1f}% | {rt['seed_mean_return']:+.2f} | "
            f"{rt['seed_mean_guns']:.2f} | {rt['seed_mean_kills']:.3f} | "
            f"{100*rs1['seed_mean_sr']:.1f}% | {100*r15['seed_mean_sr']:.1f}% | {100*r21['seed_mean_sr']:.1f}% |"
        )
    lines.append(
        f"| `BFS Oracle` | {100*baselines['bfs']['target_11x11_1e']['success_rate']:.1f}% | — | — | "
        f"{baselines['bfs']['target_11x11_1e']['mean_return']:+.2f} | "
        f"{baselines['bfs']['target_11x11_1e']['mean_guns_picked_up']:.2f} | "
        f"{baselines['bfs']['target_11x11_1e']['mean_enemies_killed']:.3f} | "
        f"{100*baselines['bfs']['retention_11x11_0e']['success_rate']:.1f}% | "
        f"{100*baselines['bfs']['transfer_15x15_1e']['success_rate']:.1f}% | "
        f"{100*baselines['bfs']['transfer_21x21_3e']['success_rate']:.1f}% |\n"
    )

    # Section 3: Primary Pairwise Seed-Level Tests
    lines.append(f"## 3. Primary Pairwise Comparisons (Seed-Level Exact Permutation, Holm-Corrected, `u{final_upd}`)\n")
    lines.append("| Pair (`B` vs `A`) | Diff `B - A` (pp) | Seed 95% Boot CI (pp) | Cliff's δ | Raw Perm `p` | Holm `p` |")
    lines.append("|---|---:|:---:|---:|---:|---:|")
    sr_pairs = pair_df[(pair_df["ckpt_upd"] == final_upd) & (pair_df["metric"] == "success_rate")]
    for _, r in sr_pairs.iterrows():
        lines.append(
            f"| `{r['arm_b']}` vs `{r['arm_a']}` | {100*r['diff_mean']:+.2f} | "
            f"[{100*r['boot_ci_lo']:+.2f}, {100*r['boot_ci_hi']:+.2f}] | "
            f"{r['cliffs_delta']:+.2f} | {r['raw_p_perm']:.4f} | **{r['holm_p_perm']:.4f}** |"
        )
    lines.append("")

    # Section 4: Collapse Table
    lines.append("## 4. Seed Collapse Rates (Pre-Registered: Final Target SR < 50% of Peak St2 Rolling SR)\n")
    lines.append("| Arm | Collapsed Seeds (Floored `peak >= 5%`) | Collapsed Seeds (Raw Unfloored) | Mean Peak St2 Rolling SR | Mean Final Unseen SR |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, r in collapse_df.iterrows():
        lines.append(
            f"| `{r['arm']}` | **{int(r['collapsed_floored'])}/{int(r['n_seeds'])}** ({100*r['collapse_rate_floored']:.0f}%) | "
            f"{int(r['collapsed_raw'])}/{int(r['n_seeds'])} ({100*r['collapse_rate_raw']:.0f}%) | "
            f"{100*r['mean_peak_rolling_sr']:.1f}% | {100*r['mean_final_unseen_sr']:.1f}% |"
        )
    lines.append("")

    # Section 5: Secondary Pooled-Episode Diagnostics
    lines.append("## 5. Secondary Pooled-Episode Diagnostics (Non-Independent, Non-Headline Only)\n")
    lines.append("> **Warning:** Episodes within a training seed are correlated; these pooled-episode statistics are reported strictly as secondary diagnostics for continuity with earlier tables.\n")
    lines.append("| Arm | Pooled Wins / Episodes (`11x11/1e`, `u" + str(final_upd) + "`) | Pooled SR | Wilson 95% CI |")
    lines.append("|---|---:|---:|:---:|")
    for arm in arms:
        r = final_agg_t.loc[arm]
        lines.append(
            f"| `{arm}` | {int(r['pooled_wins'])} / {int(r['pooled_n'])} | "
            f"{100*r['pooled_sr']:.2f}% | [{100*r['wilson_95_lo']:.2f}%, {100*r['wilson_95_hi']:.2f}%] |"
        )
    lines.append("")
    lines.append("| Pair (`B` vs `A`) | Pooled McNemar Exact `p` | Paired Episode-Return Boot `p` |")
    lines.append("|---|---:|---:|")
    for _, r in sr_pairs.iterrows():
        lines.append(f"| `{r['arm_b']}` vs `{r['arm_a']}` | {r['secondary_mcnemar_p']:.4g} | {r['secondary_paired_ret_boot_p']:.4g} |")
    lines.append("")

    lines.append("## 6. Generated Artifacts\n")
    lines.append("- `per_seed_eval.csv`, `per_seed_training_summary.csv`, `aggregated_results.csv`")
    lines.append("- `pairwise_primary_tests.csv`, `collapse_table.csv`, `collapse_fisher_tests.csv`, `h3_detachment_tests.csv`, `h5_transience_table.csv`")
    lines.append("- `training_curves_per_seed.png`, `success_vs_checkpoint.png`, `per_seed_dotplots.png`, `retention_and_transfer.png`\n")

    (out_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 evaluation, seed-level stats, figures & RESULTS.md.")
    parser.add_argument("--config", type=str, default="configs/target_11x11_1e.yaml")
    parser.add_argument("--ckpt-root", type=str, default="checkpoints/target_11x11_1e")
    parser.add_argument("--out-dir", type=str, default="results/target_11x11_1e")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--ckpt-updates", type=int, nargs="*", default=None)
    parser.add_argument("--batch-envs", type=int, default=64)
    parser.add_argument("--quick", action="store_true", help="Small episode counts for smoke testing.")
    parser.add_argument("--fallback-latest", action="store_true", help="Fallback to latest.pt if ckpt_upd{u}.pt is missing.")
    parser.add_argument("--regenerate-only", action="store_true", help="Recompute stats/plots/RESULTS.md from existing eval_cache.json.")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    ckpt_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "eval_cache.json"

    seeds = args.seeds if args.seeds is not None else list(range(10))
    ckpt_updates = args.ckpt_updates if args.ckpt_updates is not None else [20, 62, 124]
    final_upd = max(ckpt_updates)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    suites = build_eval_suites(dict(cfg["env"]), quick=args.quick)
    cache: Dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {"baselines": {}, "runs": {}}

    # 1. Baselines (Random & BFS Oracle) on identical unseen seeds
    if not args.regenerate_only:
        for bname in ("random", "bfs"):
            cache["baselines"].setdefault(bname, {})
            for sk, sinfo in suites.items():
                if sk in cache["baselines"][bname]:
                    continue
                t0 = time.perf_counter()
                res = evaluate_baseline(bname, sinfo["env_cfg"], sinfo["seeds"])
                cache["baselines"][bname][sk] = {
                    "success_rate": float(res["success_rate"]),
                    "mean_return": float(res["mean_return"]),
                    "mean_guns_picked_up": float(res["mean_guns_picked_up"]),
                    "mean_enemies_killed": float(res["mean_enemies_killed"]),
                    "num_episodes": int(res["num_episodes"]),
                }
                _save_cache(cache_path, cache)
                print(
                    f"[BASELINE] {bname:6s} | {sk:20s} | SR={100*res['success_rate']:5.1f}% "
                    f"ret={res['mean_return']:+.2f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    # 2. Evaluate all (arm, seed, ckpt_upd, suite) with resumable caching
    total_evals = len(ARMS) * len(seeds) * (len(ckpt_updates) * len(suites) + 1)
    done_evals = 0
    t_eval_start = time.perf_counter()
    if not args.regenerate_only:
        print(f"Running Phase 3 eval on device={device} (total units={total_evals}, cached={len(cache['runs'])})", flush=True)
        for upd in ckpt_updates:
            for arm in ARMS:
                for s in seeds:
                    ckpt_p = _resolve_ckpt_path(ckpt_root / f"{arm}_seed{s}", upd, fallback_latest=args.fallback_latest)
                    eval_specs: List[Tuple[str, bool]] = [(sk, False) for sk in suites.keys()]
                    if upd == final_upd:
                        eval_specs.append(("target_11x11_1e", True))
                    for sk, det in eval_specs:
                        key = f"{arm}|s{s}|u{upd}|{sk}|det{int(det)}"
                        done_evals += 1
                        if key in cache["runs"]:
                            continue
                        t0 = time.perf_counter()
                        summary, records = evaluate_checkpoint_detailed(
                            ckpt_p,
                            suites[sk]["env_cfg"],
                            suites[sk]["seeds"],
                            batch_envs=args.batch_envs,
                            device=device,
                            deterministic=det,
                            policy_rng_seed=2026,
                        )
                        cache["runs"][key] = _compact_eval_entry(summary, records)
                        _save_cache(cache_path, cache)
                        elapsed = time.perf_counter() - t0
                        print(
                            f"[{done_evals:4d}/{total_evals}] {key:45s} | SR={100*summary['success_rate']:5.1f}% "
                            f"ret={summary['mean_return']:+.2f} kills={summary['mean_enemies_killed']:.3f} ({elapsed:.1f}s)",
                            flush=True,
                        )
        print(f"Phase 3 evaluation finished in {(time.perf_counter()-t_eval_start)/60.0:.1f} min.", flush=True)

    # 3. Assemble per_seed_eval.csv
    per_seed_rows: List[Dict[str, Any]] = []
    for upd in ckpt_updates:
        for arm in ARMS:
            for s in seeds:
                specs = [(sk, False) for sk in suites.keys()]
                if upd == final_upd:
                    specs.append(("target_11x11_1e", True))
                for sk, det in specs:
                    key = f"{arm}|s{s}|u{upd}|{sk}|det{int(det)}"
                    rec = cache["runs"][key]
                    per_seed_rows.append(
                        {
                            "arm": arm,
                            "seed": int(s),
                            "ckpt_upd": int(upd),
                            "ckpt_steps": int(upd * 8192),
                            "suite": sk,
                            "deterministic": int(det),
                            "success_rate": float(rec["success_rate"]),
                            "wins": int(rec["wins"]),
                            "num_episodes": int(rec["num_episodes"]),
                            "mean_return": float(rec["mean_return"]),
                            "death_rate": float(rec["death_rate"]),
                            "timeout_rate": float(rec["timeout_rate"]),
                            "mean_guns": float(rec["mean_guns"]),
                            "mean_kills": float(rec["mean_kills"]),
                            "mean_steps": float(rec["mean_steps"]),
                            "trainable_params": int(rec["trainable_params"]),
                        }
                    )
    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(out_dir / "per_seed_eval.csv", index=False)

    # 4. Extract training curves & collapse indicators
    final_target_sr_map = {
        (arm, s): float(cache["runs"][f"{arm}|s{s}|u{final_upd}|target_11x11_1e|det0"]["success_rate"])
        for arm in ARMS
        for s in seeds
    }
    train_df, curves = extract_training_summary(ckpt_root, ARMS, seeds, final_upd, final_target_sr_map)
    train_df.to_csv(out_dir / "per_seed_training_summary.csv", index=False)

    # 5. Aggregated seed-level + secondary pooled-episode table
    agg_rows: List[Dict[str, Any]] = []
    for (upd, sk, det, arm), grp in per_seed_df.groupby(["ckpt_upd", "suite", "deterministic", "arm"]):
        sr_boot = bootstrap_seed_ci(grp["success_rate"].values, n_boot=10_000, seed=2026)
        ret_boot = bootstrap_seed_ci(grp["mean_return"].values, n_boot=10_000, seed=2026)
        pw = int(grp["wins"].sum())
        pn = int(grp["num_episodes"].sum())
        w_lo, w_hi = wilson_ci(pw, pn)
        agg_rows.append(
            {
                "ckpt_upd": int(upd),
                "ckpt_steps": int(upd * 8192),
                "suite": sk,
                "deterministic": int(det),
                "arm": arm,
                "n_seeds": int(len(grp)),
                "seed_mean_sr": sr_boot["mean"],
                "seed_std_sr": sr_boot["std"],
                "boot_95_lo": sr_boot["ci_lo"],
                "boot_95_hi": sr_boot["ci_hi"],
                "seed_mean_return": ret_boot["mean"],
                "seed_std_return": ret_boot["std"],
                "ret_boot_95_lo": ret_boot["ci_lo"],
                "ret_boot_95_hi": ret_boot["ci_hi"],
                "seed_mean_guns": float(grp["mean_guns"].mean()),
                "seed_mean_kills": float(grp["mean_kills"].mean()),
                "seed_mean_death_rate": float(grp["death_rate"].mean()),
                "seed_mean_timeout_rate": float(grp["timeout_rate"].mean()),
                "pooled_wins": pw,
                "pooled_n": pn,
                "pooled_sr": pw / max(1, pn),
                "wilson_95_lo": w_lo,
                "wilson_95_hi": w_hi,
            }
        )
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_dir / "aggregated_results.csv", index=False)

    # 6. Primary Pairwise Seed-Level Tests (exact permutation + Holm + seed bootstrap CI + Cliff's delta)
    #    + Secondary Pooled-Episode McNemar & paired return bootstrap
    pair_rows: List[Dict[str, Any]] = []
    for upd in ckpt_updates:
        sub = per_seed_df[
            (per_seed_df["ckpt_upd"] == upd) & (per_seed_df["suite"] == "target_11x11_1e") & (per_seed_df["deterministic"] == 0)
        ]
        for metric in ("success_rate", "mean_return"):
            raw_ps: List[float] = []
            tmp_rows: List[Dict[str, Any]] = []
            for arm_a, arm_b in itertools.combinations(ARMS, 2):
                va = sub[sub["arm"] == arm_a].sort_values("seed")[metric].values
                vb = sub[sub["arm"] == arm_b].sort_values("seed")[metric].values
                perm = exact_permutation_test(va, vb)
                bdiff = bootstrap_seed_diff_ci(va, vb, n_boot=10_000, seed=2026)
                cd = cliffs_delta(va, vb)
                # Secondary pooled-episode stats (aligned by seed & episode index)
                ep_wa = [w for s in seeds for w in cache["runs"][f"{arm_a}|s{s}|u{upd}|target_11x11_1e|det0"]["ep_wins"]]
                ep_wb = [w for s in seeds for w in cache["runs"][f"{arm_b}|s{s}|u{upd}|target_11x11_1e|det0"]["ep_wins"]]
                ep_ra = [r for s in seeds for r in cache["runs"][f"{arm_a}|s{s}|u{upd}|target_11x11_1e|det0"]["ep_returns"]]
                ep_rb = [r for s in seeds for r in cache["runs"][f"{arm_b}|s{s}|u{upd}|target_11x11_1e|det0"]["ep_returns"]]
                mc = mcnemar_exact_p(ep_wa, ep_wb)
                prb = paired_bootstrap_ci(ep_ra, ep_rb, n_boot=5000, seed=2026)
                raw_ps.append(perm["p_value"])
                tmp_rows.append(
                    {
                        "ckpt_upd": int(upd),
                        "metric": metric,
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "mean_a": perm["mean_a"],
                        "mean_b": perm["mean_b"],
                        "diff_mean": perm["diff_b_minus_a"],
                        "boot_ci_lo": bdiff["ci_lo"],
                        "boot_ci_hi": bdiff["ci_hi"],
                        "cliffs_delta": cd,
                        "raw_p_perm": perm["p_value"],
                        "num_permutations": perm["num_permutations"],
                        "secondary_mcnemar_p": mc["p_value"],
                        "secondary_paired_ret_boot_p": prb["p_value"],
                    }
                )
            holm_ps = holm_correction(raw_ps)
            for row, hp in zip(tmp_rows, holm_ps):
                row["holm_p_perm"] = hp
                pair_rows.append(row)
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "pairwise_primary_tests.csv", index=False)

    # 7. Collapse Table & H1 Fisher's Exact Tests (Holm across 3 transformer-vs-regularized pairs)
    collapse_rows: List[Dict[str, Any]] = []
    for arm in ARMS:
        sub = train_df[train_df["arm"] == arm]
        n = len(sub)
        cf = int(sub["collapsed_floored"].sum())
        cr = int(sub["collapsed_raw"].sum())
        collapse_rows.append(
            {
                "arm": arm,
                "n_seeds": n,
                "collapsed_floored": cf,
                "collapse_rate_floored": cf / max(1, n),
                "collapsed_raw": cr,
                "collapse_rate_raw": cr / max(1, n),
                "mean_peak_rolling_sr": float(sub["peak_stage2_rolling_sr"].mean()),
                "mean_final_unseen_sr": float(sub["final_unseen_target_sr"].mean()),
            }
        )
    collapse_df = pd.DataFrame(collapse_rows)
    collapse_df.to_csv(out_dir / "collapse_table.csv", index=False)

    c_idx = collapse_df.set_index("arm")
    h1_test_rows: List[Dict[str, Any]] = []
    h1_raw_ps: List[float] = []
    for reg_arm in ("transformer_vicreg", "jepa_joint", "jepa_detached"):
        fe = fisher_exact_collapse(
            int(c_idx.loc["transformer", "collapsed_floored"]),
            int(c_idx.loc["transformer", "n_seeds"]),
            int(c_idx.loc[reg_arm, "collapsed_floored"]),
            int(c_idx.loc[reg_arm, "n_seeds"]),
        )
        fe_raw = fisher_exact_collapse(
            int(c_idx.loc["transformer", "collapsed_raw"]),
            int(c_idx.loc["transformer", "n_seeds"]),
            int(c_idx.loc[reg_arm, "collapsed_raw"]),
            int(c_idx.loc[reg_arm, "n_seeds"]),
        )
        h1_raw_ps.append(fe["p_value"])
        h1_test_rows.append(
            {
                "arm_a": "transformer",
                "arm_b": reg_arm,
                "rate_a_floored": fe["rate_a"],
                "rate_b_floored": fe["rate_b"],
                "raw_p_fisher": fe["p_value"],
                "raw_p_fisher_unfloored": fe_raw["p_value"],
            }
        )
    for row, hp in zip(h1_test_rows, holm_correction(h1_raw_ps)):
        row["holm_p_fisher"] = hp
    collapse_tests_df = pd.DataFrame(h1_test_rows)
    collapse_tests_df.to_csv(out_dir / "collapse_fisher_tests.csv", index=False)

    # 8. H3 Detachment tests (jepa_detached vs jepa_joint)
    h3_rows: List[Dict[str, Any]] = []
    j_joint = train_df[train_df["arm"] == "jepa_joint"].sort_values("seed")
    j_det = train_df[train_df["arm"] == "jepa_detached"].sort_values("seed")
    for col in ("final_jepa_loss", "final_effective_rank", "final_unseen_target_sr"):
        va = j_joint[col].values
        vb = j_det[col].values
        perm = exact_permutation_test(va, vb)
        bdiff = bootstrap_seed_diff_ci(va, vb, n_boot=10_000, seed=2026)
        h3_rows.append(
            {
                "metric": col,
                "mean_joint": perm["mean_a"],
                "mean_detached": perm["mean_b"],
                "diff_detached_minus_joint": perm["diff_b_minus_a"],
                "boot_ci_lo": bdiff["ci_lo"],
                "boot_ci_hi": bdiff["ci_hi"],
                "cliffs_delta": cliffs_delta(va, vb),
                "raw_p_perm": perm["p_value"],
            }
        )
    h3_df = pd.DataFrame(h3_rows)
    h3_df.to_csv(out_dir / "h3_detachment_tests.csv", index=False)

    # 9. H5 Transience table (mid checkpoint vs final checkpoint gap)
    h5_rows: List[Dict[str, Any]] = []
    if len(ckpt_updates) >= 2:
        mid_upd = sorted(ckpt_updates)[-2]
        for reg_arm in ("transformer_vicreg", "jepa_joint", "jepa_detached"):
            tf_mid = float(
                agg_df[
                    (agg_df["ckpt_upd"] == mid_upd)
                    & (agg_df["suite"] == "target_11x11_1e")
                    & (agg_df["deterministic"] == 0)
                    & (agg_df["arm"] == "transformer")
                ]["seed_mean_sr"].iloc[0]
            )
            reg_mid = float(
                agg_df[
                    (agg_df["ckpt_upd"] == mid_upd)
                    & (agg_df["suite"] == "target_11x11_1e")
                    & (agg_df["deterministic"] == 0)
                    & (agg_df["arm"] == reg_arm)
                ]["seed_mean_sr"].iloc[0]
            )
            tf_fin = float(
                agg_df[
                    (agg_df["ckpt_upd"] == final_upd)
                    & (agg_df["suite"] == "target_11x11_1e")
                    & (agg_df["deterministic"] == 0)
                    & (agg_df["arm"] == "transformer")
                ]["seed_mean_sr"].iloc[0]
            )
            reg_fin = float(
                agg_df[
                    (agg_df["ckpt_upd"] == final_upd)
                    & (agg_df["suite"] == "target_11x11_1e")
                    & (agg_df["deterministic"] == 0)
                    & (agg_df["arm"] == reg_arm)
                ]["seed_mean_sr"].iloc[0]
            )
            gap_mid = reg_mid - tf_mid
            gap_fin = reg_fin - tf_fin
            h5_rows.append(
                {
                    "reg_arm": reg_arm,
                    "mid_upd": int(mid_upd),
                    "final_upd": int(final_upd),
                    "tf_mid_sr": tf_mid,
                    "reg_mid_sr": reg_mid,
                    "gap_mid": gap_mid,
                    "tf_final_sr": tf_fin,
                    "reg_final_sr": reg_fin,
                    "gap_final": gap_fin,
                    "gap_change_final_minus_mid": gap_fin - gap_mid,
                }
            )
    h5_df = pd.DataFrame(h5_rows)
    h5_df.to_csv(out_dir / "h5_transience_table.csv", index=False)

    # 10. Figures & RESULTS.md
    plot_figures(out_dir, ARMS, seeds, ckpt_updates, final_upd, curves, per_seed_df, agg_df, train_df, cache["baselines"])
    write_results_markdown(
        out_dir, ARMS, seeds, ckpt_updates, final_upd, agg_df, pair_df, collapse_df, collapse_tests_df, h3_df, h5_df, train_df, cache["baselines"]
    )
    print(f"\nAll Phase 3 tables, figures, and RESULTS.md written to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
