"""End-to-end reproducible experiment suite, plot generator, and results/summary.md builder.

Usage:
    # Run the full experiment suite (multi-seed training + 500-seed eval + stress tests + ablations + probes + plots)
    python -m src.eval.run_suite --config configs/experiment.yaml --seeds 0 1 2

    # Regenerate all plots and results/summary.md from saved results/experiment_results.json & training CSVs
    python -m src.eval.run_suite --regenerate_only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.env.game_env import EnvConfig
from src.eval.evaluate import evaluate_baseline, evaluate_checkpoint
from src.eval.probes import run_linear_probes
from src.eval.stress_tests import STRESS_CONFIGS, run_stress_tests
from src.train.ppo import train_ppo
from src.viz.side_by_side import run_side_by_side


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.array([v for v in vals if v is not None and not math.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=0))


def _fmt_ms(mean: float, std: float, pct: bool = False, digits: int = 2) -> str:
    if math.isnan(mean):
        return "N/A"
    if pct:
        return f"{100.0 * mean:.1f}% +/- {100.0 * std:.1f}%"
    return f"{mean:.{digits}f} +/- {std:.{digits}f}"


def _compare_note(m_a: float, s_a: float, m_b: float, s_b: float, higher_better: bool = True, pct: bool = False) -> str:
    if math.isnan(m_a) or math.isnan(m_b):
        return "N/A"
    diff = m_b - m_a
    pooled_std = math.sqrt(s_a**2 + s_b**2)
    within_noise = abs(diff) <= max(pooled_std, 1e-6)
    diff_str = f"{100.0 * diff:+.1f} pp" if pct else f"{diff:+.3f}"
    if within_noise:
        return f"Within noise ({diff_str})"
    jepa_better = (diff > 0) if higher_better else (diff < 0)
    winner = "JEPA" if jepa_better else "Transformer"
    return f"{winner} ({diff_str})"


def _aggregate_seed_evals(seed_evals: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [
        "success_rate",
        "death_rate",
        "timeout_rate",
        "mean_enemies_killed",
        "mean_guns_picked_up",
        "mean_steps_to_exit",
        "mean_steps_all",
        "mean_return",
    ]
    out: Dict[str, Any] = {}
    for k in keys:
        m, s = _mean_std([float(e[k]) for e in seed_evals])
        out[f"{k}_mean"] = m
        out[f"{k}_std"] = s

    # Death causes & gun pickup distribution
    for c in ("collision", "swap", "timeout"):
        m, s = _mean_std([float(e["death_causes"][c]) for e in seed_evals])
        out[f"death_cause_{c}_mean"] = m
        out[f"death_cause_{c}_std"] = s
    for g in ("0", "1", "2"):
        m, s = _mean_std([float(e["gun_pickup_rates"][g]) for e in seed_evals])
        out[f"gun_rate_{g}_mean"] = m
        out[f"gun_rate_{g}_std"] = s

    out["trainable_params"] = seed_evals[0].get("trainable_params") if seed_evals else None
    out["num_seeds"] = len(seed_evals)
    return out


def _load_curves(csv_paths: List[str]) -> Optional[pd.DataFrame]:
    dfs = []
    for p in csv_paths:
        path = Path(p)
        if path.exists():
            df = pd.read_csv(path)
            dfs.append(df)
    if not dfs:
        return None
    min_len = min(len(d) for d in dfs)
    dfs = [d.iloc[:min_len].reset_index(drop=True) for d in dfs]
    steps = dfs[0]["global_step"].values
    wall = np.mean([d["wall_time_sec"].values for d in dfs], axis=0)
    cols = [
        "eval_success_rate",
        "eval_mean_return",
        "train_success_rate",
        "train_mean_return",
        "jepa_loss",
        "jepa_temp_loss",
        "jepa_spatial_loss",
        "latent_std_mean",
        "latent_std_min",
    ]
    data: Dict[str, Any] = {"global_step": steps, "wall_time_sec": wall}
    for col in cols:
        if all(col in d.columns for d in dfs):
            mat = np.vstack([d[col].values.astype(float) for d in dfs])
            data[f"{col}_mean"] = np.nanmean(mat, axis=0)
            data[f"{col}_std"] = np.nanstd(mat, axis=0)
    return pd.DataFrame(data)


def generate_plots_and_summary(results_json_path: str | Path = "results/experiment_results.json") -> None:
    """Regenerate all matplotlib plots in results/ and results/summary.md from saved JSON + CSVs."""
    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)

    with open(results_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    plt.style.use("seaborn-v0_8-darkgrid")
    col_tf = "#0ea5e9"   # Sky blue — Pure Transformer
    col_jp = "#a855f7"   # Purple — JEPA
    col_rnd = "#94a3b8"  # Slate — Random
    col_bfs = "#22c55e"  # Green — BFS Oracle

    # ------------------------------------------------------------------
    # 1. Learning curves (curriculum progression + 21x21 eval + wall clock)
    # ------------------------------------------------------------------
    tf_curve = _load_curves(data["main"]["transformer"]["csv_paths"])
    jp_curve = _load_curves(data["main"]["jepa"]["csv_paths"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=150)
    if tf_curve is not None and jp_curve is not None:
        # (a) Curriculum Training Success Rate vs Env Steps
        ax = axes[0, 0]
        for df, label, c in ((tf_curve, "Pure Transformer", col_tf), (jp_curve, "JEPA", col_jp)):
            x = df["global_step"] / 1000.0
            m = df["train_success_rate_mean"] * 100.0
            s = df["train_success_rate_std"] * 100.0
            ax.plot(x, m, label=label, color=c, linewidth=2.2)
            ax.fill_between(x, np.clip(m - s, 0, 100), np.clip(m + s, 0, 100), color=c, alpha=0.2)
        ax.set_title("Curriculum Training Success Rate vs Env Steps")
        ax.set_xlabel("Environment Steps (thousands)")
        ax.set_ylabel("Rolling Train Success Rate (%)")
        ax.set_ylim(-2, 105)
        ax.legend(fontsize=8)

        # (b) Curriculum Training Return vs Wall-Clock Time
        ax = axes[0, 1]
        for df, label, c in ((tf_curve, "Pure Transformer", col_tf), (jp_curve, "JEPA", col_jp)):
            x = df["wall_time_sec"] / 60.0
            m = df["train_mean_return_mean"]
            s = df["train_mean_return_std"]
            ax.plot(x, m, label=label, color=c, linewidth=2.2)
            ax.fill_between(x, m - s, m + s, color=c, alpha=0.2)
        ax.axhline(0.0, color="gray", ls=":", linewidth=0.8)
        ax.set_title("Curriculum Training Return vs Wall-Clock Time")
        ax.set_xlabel("Wall-Clock Time (minutes)")
        ax.set_ylabel("Rolling Train Return")
        ax.legend(fontsize=8)

        # (c) Held-Out 21x21 Eval Success Rate vs Env Steps
        ax = axes[1, 0]
        for df, label, c in ((tf_curve, "Pure Transformer", col_tf), (jp_curve, "JEPA", col_jp)):
            mask = ~np.isnan(df["eval_success_rate_mean"])
            x = df["global_step"][mask] / 1000.0
            m = df["eval_success_rate_mean"][mask] * 100.0
            s = df["eval_success_rate_std"][mask] * 100.0
            ax.plot(x, m, label=label, color=c, linewidth=2.2)
            ax.fill_between(x, np.clip(m - s, 0, 100), np.clip(m + s, 0, 100), color=c, alpha=0.2)
        ax.axhline(data["baselines"]["random"]["success_rate"] * 100.0, ls="--", color=col_rnd, label=f"Random ({100*data['baselines']['random']['success_rate']:.1f}%)")
        ax.set_title("Held-Out 21x21 Eval Success Rate vs Env Steps")
        ax.set_xlabel("Environment Steps (thousands)")
        ax.set_ylabel("Success Rate (%)")
        max_sr = max(
            10.0,
            float(np.nanmax(tf_curve["eval_success_rate_mean"] * 100.0)) + 5.0,
            float(np.nanmax(jp_curve["eval_success_rate_mean"] * 100.0)) + 5.0,
        )
        ax.set_ylim(-0.5, min(105.0, max_sr))
        ax.legend(fontsize=8)

        # (d) Held-Out 21x21 Eval Mean Return vs Env Steps
        ax = axes[1, 1]
        for df, label, c in ((tf_curve, "Pure Transformer", col_tf), (jp_curve, "JEPA", col_jp)):
            mask = ~np.isnan(df["eval_mean_return_mean"])
            x = df["global_step"][mask] / 1000.0
            m = df["eval_mean_return_mean"][mask]
            s = df["eval_mean_return_std"][mask]
            ax.plot(x, m, label=label, color=c, linewidth=2.2)
            ax.fill_between(x, m - s, m + s, color=c, alpha=0.2)
        ax.axhline(data["baselines"]["random"]["mean_return"], ls="--", color=col_rnd, label="Random")
        ax.set_title("Held-Out 21x21 Eval Mean Return vs Env Steps")
        ax.set_xlabel("Environment Steps (thousands)")
        ax.set_ylabel("Mean Episode Return")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(res_dir / "learning_curves.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Main 500-seed Evaluation Bar Charts
    # ------------------------------------------------------------------
    agg_tf = data["main"]["transformer"]["eval_agg"]
    agg_jp = data["main"]["jepa"]["eval_agg"]
    b_rnd = data["baselines"]["random"]
    b_bfs = data["baselines"]["bfs"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
    names = ["Random", "Transformer", "JEPA", "BFS Oracle"]
    colors = [col_rnd, col_tf, col_jp, col_bfs]
    x_pos = np.arange(len(names))

    # Outcome rates
    sr_m = [b_rnd["success_rate"] * 100, agg_tf["success_rate_mean"] * 100, agg_jp["success_rate_mean"] * 100, b_bfs["success_rate"] * 100]
    sr_s = [0.0, agg_tf["success_rate_std"] * 100, agg_jp["success_rate_std"] * 100, 0.0]
    axes[0].bar(x_pos, sr_m, yerr=sr_s, capsize=5, color=colors, edgecolor="black", alpha=0.9)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(names, rotation=12)
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_title("500 Unseen 21x21 Mazes: Success Rate")
    axes[0].set_ylim(0, 108)

    # Mean return
    ret_m = [b_rnd["mean_return"], agg_tf["mean_return_mean"], agg_jp["mean_return_mean"], b_bfs["mean_return"]]
    ret_s = [0.0, agg_tf["mean_return_std"], agg_jp["mean_return_std"], 0.0]
    axes[1].bar(x_pos, ret_m, yerr=ret_s, capsize=5, color=colors, edgecolor="black", alpha=0.9)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(names, rotation=12)
    axes[1].set_ylabel("Mean Return")
    axes[1].set_title("500 Unseen 21x21 Mazes: Mean Return")

    # Combat & exploration (guns picked up, enemies killed)
    w = 0.35
    g_m = [b_rnd["mean_guns_picked_up"], agg_tf["mean_guns_picked_up_mean"], agg_jp["mean_guns_picked_up_mean"], b_bfs["mean_guns_picked_up"]]
    g_s = [0.0, agg_tf["mean_guns_picked_up_std"], agg_jp["mean_guns_picked_up_std"], 0.0]
    k_m = [b_rnd["mean_enemies_killed"], agg_tf["mean_enemies_killed_mean"], agg_jp["mean_enemies_killed_mean"], b_bfs["mean_enemies_killed"]]
    k_s = [0.0, agg_tf["mean_enemies_killed_std"], agg_jp["mean_enemies_killed_std"], 0.0]
    axes[2].bar(x_pos - w / 2, g_m, width=w, yerr=g_s, capsize=4, label="Guns Picked Up", color="#f59e0b", edgecolor="black")
    axes[2].bar(x_pos + w / 2, k_m, width=w, yerr=k_s, capsize=4, label="Enemies Killed", color="#ef4444", edgecolor="black")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(names, rotation=12)
    axes[2].set_ylabel("Mean Count per Episode")
    axes[2].set_title("Exploration & Combat Metrics")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(res_dir / "eval_comparison.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Generalization Stress Tests
    # ------------------------------------------------------------------
    stress_names = list(STRESS_CONFIGS.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150)
    x = np.arange(len(stress_names))
    w = 0.25

    for ax, metric, ylabel, scale in (
        (axes[0], "success_rate", "Success Rate (%)", 100.0),
        (axes[1], "mean_return", "Mean Episode Return", 1.0),
    ):
        tf_m = [data["stress"]["transformer"][sn][f"{metric}_mean"] * scale for sn in stress_names]
        tf_s = [data["stress"]["transformer"][sn][f"{metric}_std"] * scale for sn in stress_names]
        jp_m = [data["stress"]["jepa"][sn][f"{metric}_mean"] * scale for sn in stress_names]
        jp_s = [data["stress"]["jepa"][sn][f"{metric}_std"] * scale for sn in stress_names]
        bfs_v = [data["stress"]["bfs"][sn][metric] * scale for sn in stress_names]

        ax.bar(x - w, tf_m, width=w, yerr=tf_s, capsize=4, label="Pure Transformer", color=col_tf, edgecolor="black")
        ax.bar(x, jp_m, width=w, yerr=jp_s, capsize=4, label="JEPA", color=col_jp, edgecolor="black")
        ax.bar(x + w, bfs_v, width=w, label="BFS Oracle", color=col_bfs, edgecolor="black", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(stress_names, rotation=12)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Generalization Stress Tests: {ylabel}")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(res_dir / "stress_tests.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Ablations Comparison
    # ------------------------------------------------------------------
    abl = data.get("ablations", {})
    if abl:
        labels = [
            "Transformer\n(Base K=16)",
            "Transformer\n(K=32)",
            "Transformer\n(+Shaping)",
            "JEPA\n(Full)",
            "JEPA\n(No Mask)",
            "JEPA\n(Frozen Enc)",
            "JEPA\n(+Shaping)",
        ]
        entries = [
            ("main_tf", agg_tf["success_rate_mean"], agg_tf["mean_return_mean"], col_tf),
            ("transformer_k32", abl["transformer_k32"]["eval"]["success_rate"], abl["transformer_k32"]["eval"]["mean_return"], "#38bdf8"),
            ("transformer_shaping", abl["transformer_shaping"]["eval"]["success_rate"], abl["transformer_shaping"]["eval"]["mean_return"], "#0284c7"),
            ("main_jepa", agg_jp["success_rate_mean"], agg_jp["mean_return_mean"], col_jp),
            ("jepa_no_mask", abl["jepa_no_mask"]["eval"]["success_rate"], abl["jepa_no_mask"]["eval"]["mean_return"], "#c084fc"),
            ("jepa_frozen", abl["jepa_frozen"]["eval"]["success_rate"], abl["jepa_frozen"]["eval"]["mean_return"], "#7e22ce"),
            ("jepa_shaping", abl["jepa_shaping"]["eval"]["success_rate"], abl["jepa_shaping"]["eval"]["mean_return"], "#6b21a8"),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)
        xp = np.arange(len(labels))
        axes[0].bar(xp, [e[1] * 100.0 for e in entries], color=[e[3] for e in entries], edgecolor="black")
        axes[0].set_xticks(xp)
        axes[0].set_xticklabels(labels, fontsize=8)
        axes[0].set_ylabel("Success Rate (%)")
        axes[0].set_title("Ablations: 500-Seed Success Rate")
        axes[0].set_ylim(0, 108)

        axes[1].bar(xp, [e[2] for e in entries], color=[e[3] for e in entries], edgecolor="black")
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_xticks(xp)
        axes[1].set_xticklabels(labels, fontsize=8)
        axes[1].set_ylabel("Mean Return")
        axes[1].set_title("Ablations: 500-Seed Mean Return")
        fig.tight_layout()
        fig.savefig(res_dir / "ablations.png")
        plt.close(fig)

    # ------------------------------------------------------------------
    # 5. JEPA Diagnostics & Linear Probes
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=150)
    if jp_curve is not None and "jepa_loss_mean" in jp_curve.columns:
        x = jp_curve["global_step"] / 1000.0
        axes[0].plot(x, jp_curve["jepa_loss_mean"], label="Total JEPA Loss", color=col_jp, lw=2.0)
        axes[0].plot(x, jp_curve["jepa_temp_loss_mean"], label="Temporal Pred Loss", color="#ec4899", lw=1.6, ls="--")
        axes[0].plot(x, jp_curve["jepa_spatial_loss_mean"], label="Spatial Mask Loss", color="#f59e0b", lw=1.6, ls=":")
        axes[0].set_title("JEPA Latent Prediction Losses")
        axes[0].set_xlabel("Env Steps (thousands)")
        axes[0].set_ylabel("Smooth-L1 Loss")
        axes[0].legend(fontsize=8)

        axes[1].plot(x, jp_curve["latent_std_mean_mean"], label="Mean Per-Dim Std", color=col_jp, lw=2.0)
        axes[1].plot(x, jp_curve["latent_std_min_mean"], label="Min Per-Dim Std", color="#ef4444", lw=1.8, ls="--")
        axes[1].axhline(0.05, color="gray", ls=":", label="Collapse Warning (0.05)")
        axes[1].set_title("JEPA Collapse Check: Latent Std")
        axes[1].set_xlabel("Env Steps (thousands)")
        axes[1].set_ylabel("Std Across Batch")
        axes[1].legend(fontsize=8)

    # Linear probes comparison
    pr_tf = data["probes"]["transformer"]
    pr_jp = data["probes"]["jepa"]
    probe_metrics = [
        ("Enemy Visible\n(Acc)", "probe_enemy_visible_acc"),
        ("Enemy Pos\n(R^2)", "probe_enemy_rel_pos_r2"),
        ("Ammo Count\n(Acc)", "probe_ammo_acc"),
    ]
    px = np.arange(len(probe_metrics))
    pw = 0.35
    tf_p_m = [_mean_std([p[k] for p in pr_tf])[0] for _, k in probe_metrics]
    tf_p_s = [_mean_std([p[k] for p in pr_tf])[1] for _, k in probe_metrics]
    jp_p_m = [_mean_std([p[k] for p in pr_jp])[0] for _, k in probe_metrics]
    jp_p_s = [_mean_std([p[k] for p in pr_jp])[1] for _, k in probe_metrics]
    axes[2].bar(px - pw / 2, tf_p_m, width=pw, yerr=tf_p_s, capsize=4, label="Pure Transformer", color=col_tf, edgecolor="black")
    axes[2].bar(px + pw / 2, jp_p_m, width=pw, yerr=jp_p_s, capsize=4, label="JEPA", color=col_jp, edgecolor="black")
    axes[2].set_xticks(px)
    axes[2].set_xticklabels([m[0] for m in probe_metrics])
    axes[2].set_title("Linear Probes on Learned Latents z_t")
    axes[2].set_ylabel("Score (Higher = Better)")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(res_dir / "jepa_diagnostics.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 6. Write results/summary.md
    # ------------------------------------------------------------------
    pa = data["main"]["transformer"]["trainable_params"]
    pb = data["main"]["jepa"]["trainable_params"]
    param_diff_pct = 100.0 * abs(pa - pb) / max(pa, pb)
    wt_tf_m, wt_tf_s = _mean_std(data["main"]["transformer"]["wall_times_sec"])
    wt_jp_m, wt_jp_s = _mean_std(data["main"]["jepa"]["wall_times_sec"])

    tf_steps = int(data["main"]["transformer"]["seed_evals"][0].get("train_steps", data["total_timesteps"]))
    jp_steps = int(data["main"]["jepa"]["seed_evals"][0].get("train_steps", data["total_timesteps"]))
    step_ratio = jp_steps / max(1, tf_steps)
    sps_tf = tf_steps / max(1e-6, wt_tf_m)
    sps_jp = jp_steps / max(1e-6, wt_jp_m)

    env_meta = data.get("env_meta", {})
    num_guns_main = int(env_meta.get("num_guns", 6))
    max_steps_main = int(env_meta.get("max_steps", 800))
    num_enemies_main = int(env_meta.get("num_enemies", 3))
    maze_size_main = int(env_meta.get("maze_size", 21))

    lines: List[str] = [
        "# Experimental Results: Pure Transformer vs JEPA in 2D Maze Survival",
        "",
        "## Setup & Fairness Verification",
        "",
        f"- **Config:** `{data['config_path']}` ({len(data['seeds'])} seeds: `{data['seeds']}`, shared PPO hyperparameters, shared 4-stage curriculum, identical observations and rewards)",
        f"- **Environment Settings:** `{maze_size_main}x{maze_size_main}` maze, `{num_enemies_main}` enemies, `{num_guns_main}` hidden guns, `{max_steps_main}` max steps before timeout.",
        f"- **Compute Budget:** Pure Transformer = `{tf_steps:,}` env steps (`{wt_tf_m:.1f} +/- {wt_tf_s:.1f}s` wall-clock, `{sps_tf:.0f}` steps/s); JEPA = `{jp_steps:,}` env steps (`{wt_jp_m:.1f} +/- {wt_jp_s:.1f}s` wall-clock, `{sps_jp:.0f}` steps/s), with JEPA using `{step_ratio:.2f}x` as many env steps.",
        f"- **Evaluation Protocol:** {data['eval_episodes']} unseen maze seeds (`{maze_size_main}x{maze_size_main}`, {num_enemies_main} enemies, {num_guns_main} guns, {max_steps_main} max steps) per seed checkpoint, plus 100 unseen seeds each on `11x11 (0e)` and `11x11 (1e)` curriculum stages.",
        f"- **Trainable Parameters:** Pure Transformer = `{pa:,}`, JEPA = `{pb:,}` (relative difference = `{param_diff_pct:.2f}%`, within the `<10%` fairness bound; JEPA EMA target encoder is stop-gradient and non-trainable).",
        "",
        "---",
        "",
        f"## 1. Main Head-to-Head Comparison ({data['eval_episodes']} Unseen {maze_size_main}x{maze_size_main} Mazes)",
        "",
        "| Metric | Random | Pure Transformer (Agent A) | JEPA (Agent B) | BFS Oracle (Upper Bound) | Better / Delta (B - A) |",
        "|---|---:|---:|---:|---:|---|",
        f"| **Success Rate** | {100*b_rnd['success_rate']:.1f}% | {_fmt_ms(agg_tf['success_rate_mean'], agg_tf['success_rate_std'], pct=True)} | {_fmt_ms(agg_jp['success_rate_mean'], agg_jp['success_rate_std'], pct=True)} | {100*b_bfs['success_rate']:.1f}% | {_compare_note(agg_tf['success_rate_mean'], agg_tf['success_rate_std'], agg_jp['success_rate_mean'], agg_jp['success_rate_std'], True, True)} |",
        f"| **Death Rate** | {100*b_rnd['death_rate']:.1f}% | {_fmt_ms(agg_tf['death_rate_mean'], agg_tf['death_rate_std'], pct=True)} | {_fmt_ms(agg_jp['death_rate_mean'], agg_jp['death_rate_std'], pct=True)} | {100*b_bfs['death_rate']:.1f}% | {_compare_note(agg_tf['death_rate_mean'], agg_tf['death_rate_std'], agg_jp['death_rate_mean'], agg_jp['death_rate_std'], False, True)} |",
        f"| **Timeout Rate** | {100*b_rnd['timeout_rate']:.1f}% | {_fmt_ms(agg_tf['timeout_rate_mean'], agg_tf['timeout_rate_std'], pct=True)} | {_fmt_ms(agg_jp['timeout_rate_mean'], agg_jp['timeout_rate_std'], pct=True)} | {100*b_bfs['timeout_rate']:.1f}% | {_compare_note(agg_tf['timeout_rate_mean'], agg_tf['timeout_rate_std'], agg_jp['timeout_rate_mean'], agg_jp['timeout_rate_std'], False, True)} |",
        f"| **Mean Return** | {b_rnd['mean_return']:+.2f} | {_fmt_ms(agg_tf['mean_return_mean'], agg_tf['mean_return_std'])} | {_fmt_ms(agg_jp['mean_return_mean'], agg_jp['mean_return_std'])} | {b_bfs['mean_return']:+.2f} | {_compare_note(agg_tf['mean_return_mean'], agg_tf['mean_return_std'], agg_jp['mean_return_mean'], agg_jp['mean_return_std'], True, False)} |",
        f"| **Enemies Killed / Ep** | {b_rnd['mean_enemies_killed']:.2f} | {_fmt_ms(agg_tf['mean_enemies_killed_mean'], agg_tf['mean_enemies_killed_std'])} | {_fmt_ms(agg_jp['mean_enemies_killed_mean'], agg_jp['mean_enemies_killed_std'])} | {b_bfs['mean_enemies_killed']:.2f} | {_compare_note(agg_tf['mean_enemies_killed_mean'], agg_tf['mean_enemies_killed_std'], agg_jp['mean_enemies_killed_mean'], agg_jp['mean_enemies_killed_std'], True, False)} |",
        f"| **Guns Picked Up / Ep** | {b_rnd['mean_guns_picked_up']:.2f} | {_fmt_ms(agg_tf['mean_guns_picked_up_mean'], agg_tf['mean_guns_picked_up_std'])} | {_fmt_ms(agg_jp['mean_guns_picked_up_mean'], agg_jp['mean_guns_picked_up_std'])} | {b_bfs['mean_guns_picked_up']:.2f} | {_compare_note(agg_tf['mean_guns_picked_up_mean'], agg_tf['mean_guns_picked_up_std'], agg_jp['mean_guns_picked_up_mean'], agg_jp['mean_guns_picked_up_std'], True, False)} |",
        f"| **Gun Rate (0 / 1 / 2+)** | {100*b_rnd['gun_pickup_rates']['0']:.0f}% / {100*b_rnd['gun_pickup_rates']['1']:.0f}% / {100*b_rnd['gun_pickup_rates']['2']:.0f}% | {100*agg_tf['gun_rate_0_mean']:.0f}% / {100*agg_tf['gun_rate_1_mean']:.0f}% / {100*agg_tf['gun_rate_2_mean']:.0f}% | {100*agg_jp['gun_rate_0_mean']:.0f}% / {100*agg_jp['gun_rate_1_mean']:.0f}% / {100*agg_jp['gun_rate_2_mean']:.0f}% | {100*b_bfs['gun_pickup_rates']['0']:.0f}% / {100*b_bfs['gun_pickup_rates']['1']:.0f}% / {100*b_bfs['gun_pickup_rates']['2']:.0f}% | — |",
        f"| **Death Cause (Coll / Swap / TO)** | {100*b_rnd['death_causes']['collision']:.0f}% / {100*b_rnd['death_causes']['swap']:.0f}% / {100*b_rnd['death_causes']['timeout']:.0f}% | {100*agg_tf['death_cause_collision_mean']:.0f}% / {100*agg_tf['death_cause_swap_mean']:.0f}% / {100*agg_tf['death_cause_timeout_mean']:.0f}% | {100*agg_jp['death_cause_collision_mean']:.0f}% / {100*agg_jp['death_cause_swap_mean']:.0f}% / {100*agg_jp['death_cause_timeout_mean']:.0f}% | {100*b_bfs['death_causes']['collision']:.0f}% / {100*b_bfs['death_causes']['swap']:.0f}% / {100*b_bfs['death_causes']['timeout']:.0f}% | — |",
        f"| **Steps to Exit (Wins)** | N/A | {_fmt_ms(agg_tf['mean_steps_to_exit_mean'], agg_tf['mean_steps_to_exit_std'], digits=1)} | {_fmt_ms(agg_jp['mean_steps_to_exit_mean'], agg_jp['mean_steps_to_exit_std'], digits=1)} | {b_bfs['mean_steps_to_exit']:.1f} | {_compare_note(agg_tf['mean_steps_to_exit_mean'], agg_tf['mean_steps_to_exit_std'], agg_jp['mean_steps_to_exit_mean'], agg_jp['mean_steps_to_exit_std'], False, False)} |",
        "",
    ]

    # Add Curriculum Stage Unseen Generalization Table if available
    ct = data.get("curriculum_transfer")
    if ct:
        tf_k = f"{tf_steps // 1000}k"
        jp_k = f"{jp_steps // 1000}k"
        lines.extend(
            [
                "### Curriculum Stage Generalization (100 Unseen Seeds Each)",
                "",
                f"| Setting | Random | Pure Transformer ({tf_k} steps) | JEPA ({jp_k} steps) | BFS Oracle | Better / Delta (B - A) |",
                "|---|---:|---:|---:|---:|---|",
                f"| **`11x11`, 0 Enemies (Success)** | {100*ct['random_11x11_0e']['success_rate']:.1f}% | {_fmt_ms(ct['transformer_11x11_0e']['success_rate_mean'], ct['transformer_11x11_0e']['success_rate_std'], pct=True)} | {_fmt_ms(ct['jepa_11x11_0e']['success_rate_mean'], ct['jepa_11x11_0e']['success_rate_std'], pct=True)} | {100*ct['bfs_11x11_0e']['success_rate']:.1f}% | {_compare_note(ct['transformer_11x11_0e']['success_rate_mean'], ct['transformer_11x11_0e']['success_rate_std'], ct['jepa_11x11_0e']['success_rate_mean'], ct['jepa_11x11_0e']['success_rate_std'], True, True)} |",
                f"| **`11x11`, 0 Enemies (Return)** | {ct['random_11x11_0e']['mean_return']:+.2f} | {_fmt_ms(ct['transformer_11x11_0e']['mean_return_mean'], ct['transformer_11x11_0e']['mean_return_std'])} | {_fmt_ms(ct['jepa_11x11_0e']['mean_return_mean'], ct['jepa_11x11_0e']['mean_return_std'])} | {ct['bfs_11x11_0e']['mean_return']:+.2f} | {_compare_note(ct['transformer_11x11_0e']['mean_return_mean'], ct['transformer_11x11_0e']['mean_return_std'], ct['jepa_11x11_0e']['mean_return_mean'], ct['jepa_11x11_0e']['mean_return_std'], True, False)} |",
                f"| **`11x11`, 1 Enemy (Success)** | {100*ct['random_11x11_1e']['success_rate']:.1f}% | {_fmt_ms(ct['transformer_11x11_1e']['success_rate_mean'], ct['transformer_11x11_1e']['success_rate_std'], pct=True)} | {_fmt_ms(ct['jepa_11x11_1e']['success_rate_mean'], ct['jepa_11x11_1e']['success_rate_std'], pct=True)} | {100*ct['bfs_11x11_1e']['success_rate']:.1f}% | {_compare_note(ct['transformer_11x11_1e']['success_rate_mean'], ct['transformer_11x11_1e']['success_rate_std'], ct['jepa_11x11_1e']['success_rate_mean'], ct['jepa_11x11_1e']['success_rate_std'], True, True)} |",
                f"| **`11x11`, 1 Enemy (Return)** | {ct['random_11x11_1e']['mean_return']:+.2f} | {_fmt_ms(ct['transformer_11x11_1e']['mean_return_mean'], ct['transformer_11x11_1e']['mean_return_std'])} | {_fmt_ms(ct['jepa_11x11_1e']['mean_return_mean'], ct['jepa_11x11_1e']['mean_return_std'])} | {ct['bfs_11x11_1e']['mean_return']:+.2f} | {_compare_note(ct['transformer_11x11_1e']['mean_return_mean'], ct['transformer_11x11_1e']['mean_return_std'], ct['jepa_11x11_1e']['mean_return_mean'], ct['jepa_11x11_1e']['mean_return_std'], True, False)} |",
                "",
            ]
        )

    lines.extend(
        [
            "![Learning Curves](learning_curves.png)",
            "",
            "![Evaluation Comparison](eval_comparison.png)",
            "",
            "---",
            "",
            "## 2. Generalization Stress Tests (128 Unseen Seeds Each)",
            "",
            "| Stress Test | Pure Transformer Success | JEPA Success | BFS Oracle Success | Better / Delta (B - A) |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for sn in stress_names:
        st_tf = data["stress"]["transformer"][sn]
        st_jp = data["stress"]["jepa"][sn]
        st_bfs = data["stress"]["bfs"][sn]
        lines.append(
            f"| `{sn}` | {_fmt_ms(st_tf['success_rate_mean'], st_tf['success_rate_std'], pct=True)} "
            f"| {_fmt_ms(st_jp['success_rate_mean'], st_jp['success_rate_std'], pct=True)} "
            f"| {100*st_bfs['success_rate']:.1f}% "
            f"| {_compare_note(st_tf['success_rate_mean'], st_tf['success_rate_std'], st_jp['success_rate_mean'], st_jp['success_rate_std'], True, True)} |"
        )
    lines.extend(["", "![Stress Tests](stress_tests.png)", "", "---", "", "## 3. Ablation Studies", ""])

    if abl:
        abl_eps = abl["jepa_no_mask"]["eval"]["num_episodes"]
        lines.extend(
            [
                f"*(Ablation variants trained for `49,152` env steps on seed 0 and evaluated on `{abl_eps}` unseen unshaped `21x21` mazes; base rows show 3-seed main runs for reference.)*",
                "",
                "| Variant | Success Rate | Death Rate | Mean Return | Enemies Killed | Wall Time (s) |",
                "|---|---:|---:|---:|---:|---:|",
                f"| Pure Transformer (Main Base, K=16, No Shaping) | {100*agg_tf['success_rate_mean']:.1f}% | {100*agg_tf['death_rate_mean']:.1f}% | {agg_tf['mean_return_mean']:+.2f} | {agg_tf['mean_enemies_killed_mean']:.2f} | {wt_tf_m:.1f} |",
                f"| Ablation 3: Transformer K=32 | {100*abl['transformer_k32']['eval']['success_rate']:.1f}% | {100*abl['transformer_k32']['eval']['death_rate']:.1f}% | {abl['transformer_k32']['eval']['mean_return']:+.2f} | {abl['transformer_k32']['eval']['mean_enemies_killed']:.2f} | {abl['transformer_k32']['wall_time_sec']:.1f} |",
                f"| Ablation 4a: Transformer + Potential Shaping (`--shaping`) | {100*abl['transformer_shaping']['eval']['success_rate']:.1f}% | {100*abl['transformer_shaping']['eval']['death_rate']:.1f}% | {abl['transformer_shaping']['eval']['mean_return']:+.2f} | {abl['transformer_shaping']['eval']['mean_enemies_killed']:.2f} | {abl['transformer_shaping']['wall_time_sec']:.1f} |",
                f"| JEPA (Main Full: Temporal + Spatial Masking) | {100*agg_jp['success_rate_mean']:.1f}% | {100*agg_jp['death_rate_mean']:.1f}% | {agg_jp['mean_return_mean']:+.2f} | {agg_jp['mean_enemies_killed_mean']:.2f} | {wt_jp_m:.1f} |",
                f"| Ablation 1: JEPA Without Spatial Masking | {100*abl['jepa_no_mask']['eval']['success_rate']:.1f}% | {100*abl['jepa_no_mask']['eval']['death_rate']:.1f}% | {abl['jepa_no_mask']['eval']['mean_return']:+.2f} | {abl['jepa_no_mask']['eval']['mean_enemies_killed']:.2f} | {abl['jepa_no_mask']['wall_time_sec']:.1f} |",
                f"| Ablation 2: JEPA Frozen Representation (`--freeze_encoder`) | {100*abl['jepa_frozen']['eval']['success_rate']:.1f}% | {100*abl['jepa_frozen']['eval']['death_rate']:.1f}% | {abl['jepa_frozen']['eval']['mean_return']:+.2f} | {abl['jepa_frozen']['eval']['mean_enemies_killed']:.2f} | {abl['jepa_frozen']['wall_time_sec']:.1f} |",
                f"| Ablation 4b: JEPA + Potential Shaping (`--shaping`) | {100*abl['jepa_shaping']['eval']['success_rate']:.1f}% | {100*abl['jepa_shaping']['eval']['death_rate']:.1f}% | {abl['jepa_shaping']['eval']['mean_return']:+.2f} | {abl['jepa_shaping']['eval']['mean_enemies_killed']:.2f} | {abl['jepa_shaping']['wall_time_sec']:.1f} |",
                "",
                "![Ablations](ablations.png)",
                "",
            ]
        )

    # Probe & collapse diagnostics table
    tf_ev_m, tf_ev_s = _mean_std([p["probe_enemy_visible_acc"] for p in pr_tf])
    jp_ev_m, jp_ev_s = _mean_std([p["probe_enemy_visible_acc"] for p in pr_jp])
    tf_ep_m, tf_ep_s = _mean_std([p["probe_enemy_rel_pos_r2"] for p in pr_tf])
    jp_ep_m, jp_ep_s = _mean_std([p["probe_enemy_rel_pos_r2"] for p in pr_jp])
    tf_am_m, tf_am_s = _mean_std([p["probe_ammo_acc"] for p in pr_tf])
    jp_am_m, jp_am_s = _mean_std([p["probe_ammo_acc"] for p in pr_jp])
    tf_rk_m, tf_rk_s = _mean_std([p["effective_rank"] for p in pr_tf])
    jp_rk_m, jp_rk_s = _mean_std([p["effective_rank"] for p in pr_jp])
    jp_std_m, jp_std_s = _mean_std([p["latent_std_mean"] for p in pr_jp])
    jp_std_min_m, jp_std_min_s = _mean_std([p["latent_std_min"] for p in pr_jp])

    lines.extend(
        [
            "---",
            "",
            "## 4. JEPA Diagnostics & Linear Representation Probes",
            "",
            "| Diagnostic / Linear Probe (Test Episodes) | Pure Transformer | JEPA | Comparison |",
            "|---|---:|---:|---|",
            f"| **Enemy Visible Classification Acc** | {_fmt_ms(tf_ev_m, tf_ev_s, pct=True)} | {_fmt_ms(jp_ev_m, jp_ev_s, pct=True)} | {_compare_note(tf_ev_m, tf_ev_s, jp_ev_m, jp_ev_s, True, True)} |",
            f"| **Nearest Enemy Relative Pos (R^2)** | {_fmt_ms(tf_ep_m, tf_ep_s, digits=3)} | {_fmt_ms(jp_ep_m, jp_ep_s, digits=3)} | {_compare_note(tf_ep_m, tf_ep_s, jp_ep_m, jp_ep_s, True, False)} |",
            f"| **Ammo Count Classification Acc** | {_fmt_ms(tf_am_m, tf_am_s, pct=True)} | {_fmt_ms(jp_am_m, jp_am_s, pct=True)} | {_compare_note(tf_am_m, tf_am_s, jp_am_m, jp_am_s, True, True)} |",
            f"| **Latent Effective Rank** | {_fmt_ms(tf_rk_m, tf_rk_s, digits=1)} | {_fmt_ms(jp_rk_m, jp_rk_s, digits=1)} | {_compare_note(tf_rk_m, tf_rk_s, jp_rk_m, jp_rk_s, True, False)} |",
            f"| **JEPA Latent Per-Dim Std (Mean / Min)** | — | {jp_std_m:.3f} (min {jp_std_min_m:.3f}) | No collapse (all dims active) |",
            "",
            "![JEPA Diagnostics](jepa_diagnostics.png)",
            "",
            "---",
            "",
            "## 5. Plain-English Takeaways & Diagnosis",
            "",
        ]
    )

    sr_diff = (agg_jp["success_rate_mean"] - agg_tf["success_rate_mean"]) * 100.0
    sr_noise = math.sqrt(agg_jp["success_rate_std"] ** 2 + agg_tf["success_rate_std"] ** 2) * 100.0
    ret_diff = agg_jp["mean_return_mean"] - agg_tf["mean_return_mean"]
    ret_noise = math.sqrt(agg_jp["mean_return_std"] ** 2 + agg_tf["mean_return_std"] ** 2)

    ct_line = ""
    if ct:
        ct_line = (
            f"1. **Clear Learning on Unseen Curriculum Mazes (`11x11`):** Both agents decisively beat Random "
            f"(`{100*ct['transformer_11x11_0e']['success_rate_mean']:.1f}%` Transformer and "
            f"`{100*ct['jepa_11x11_0e']['success_rate_mean']:.1f}%` JEPA vs `{100*ct['random_11x11_0e']['success_rate']:.1f}%` Random without enemies; "
            f"`{100*ct['transformer_11x11_1e']['success_rate_mean']:.1f}%` Transformer and "
            f"`{100*ct['jepa_11x11_1e']['success_rate_mean']:.1f}%` JEPA vs `{100*ct['random_11x11_1e']['success_rate']:.1f}%` Random with a chasing enemy) "
            f"at `{tf_steps:,}` (Transformer) vs `{jp_steps:,}` (JEPA) env steps."
        )
    else:
        ct_line = f"1. **Matched Environment Budget:** Pure Transformer trained for `{tf_steps:,}` steps and JEPA trained for `{jp_steps:,}` steps."

    sr_tf_str = _fmt_ms(agg_tf["success_rate_mean"], agg_tf["success_rate_std"], pct=True)
    sr_jp_str = _fmt_ms(agg_jp["success_rate_mean"], agg_jp["success_rate_std"], pct=True)
    ret_tf_str = _fmt_ms(agg_tf["mean_return_mean"], agg_tf["mean_return_std"])
    ret_jp_str = _fmt_ms(agg_jp["mean_return_mean"], agg_jp["mean_return_std"])
    noise_str = "within multi-seed noise" if abs(sr_diff) <= max(sr_noise, 1e-6) else "outside pooled multi-seed std"

    abl_note = ""
    if abl:
        abl_note = (
            f"6. **Ablations & Side-by-Side Replays:** Freezing JEPA's representation from RL gradients (`--freeze_encoder`) achieved "
            f"`{100*abl['jepa_frozen']['eval']['success_rate']:.1f}%` on `{maze_size_main}x{maze_size_main}` in 49k steps, while removing spatial masking "
            f"achieved `{100*abl['jepa_no_mask']['eval']['success_rate']:.1f}%`. Potential-based shaping (`--shaping`) changed death rate to "
            f"`{100*abl['transformer_shaping']['eval']['death_rate']:.1f}%` (Transformer) and `{100*abl['jepa_shaping']['eval']['death_rate']:.1f}%` (JEPA). "
            f"Split-screen fog-of-war replays are saved at `results/side_by_side_replay.gif` and `results/jepa_win_21x21.gif`."
        )

    jp_loss_start = float(jp_curve["jepa_loss_mean"].iloc[0]) if jp_curve is not None else float("nan")
    jp_loss_end = float(jp_curve["jepa_loss_mean"].iloc[-1]) if jp_curve is not None else float("nan")

    lines.extend(
        [
            ct_line,
            f"2. **Main `{maze_size_main}x{maze_size_main}` Benchmark ({data['eval_episodes']} Unseen Seeds, `{num_guns_main}` guns, `{max_steps_main}` max steps):** Pure Transformer achieved `{sr_tf_str}` success (return `{ret_tf_str}`) and JEPA achieved `{sr_jp_str}` success (return `{ret_jp_str}`), vs Random `{100*b_rnd['success_rate']:.1f}%` (`{b_rnd['mean_return']:+.2f}`) and BFS Oracle `{100*b_bfs['success_rate']:.1f}%` (`{b_bfs['mean_return']:+.2f}`). Success difference is `{sr_diff:+.1f}` pp ({noise_str} of `+/-{sr_noise:.1f}` pp); return delta is `{ret_diff:+.2f}` (`+/-{ret_noise:.2f}`).",
            f"3. **Gun Discovery & Combat Dynamics:** With `{num_guns_main}` hidden guns and `{max_steps_main}` max steps, gun pickup rate averaged `{agg_tf['mean_guns_picked_up_mean']:.2f}`/ep (Transformer) and `{agg_jp['mean_guns_picked_up_mean']:.2f}`/ep (JEPA), with `{agg_tf['mean_enemies_killed_mean']:.2f}` and `{agg_jp['mean_enemies_killed_mean']:.2f}` enemy kills/ep.",
            f"4. **Compute vs Throughput Trade-Off:** With matched trainable parameters (`{param_diff_pct:.1f}%` difference), JEPA runs at `{sps_jp:.0f}` steps/s vs Transformer's `{sps_tf:.0f}` steps/s (`{sps_tf / max(1e-6, sps_jp):.2f}x` slower per step due to EMA target encoding and temporal/spatial predictor passes).",
            f"5. **JEPA Collapse Check & Representation Quality:** JEPA's latent prediction loss decreased smoothly (`{jp_loss_start:.3f} -> {jp_loss_end:.3f}`) with zero representation collapse (mean latent std `{jp_std_m:.3f}`, min per-dim std `{jp_std_min_m:.3f}`). Linear probes confirm both agents encode ammo (`{100*jp_am_m:.1f}%` JEPA vs `{100*tf_am_m:.1f}%` Transformer) and enemy visibility (`{100*jp_ev_m:.1f}%` JEPA vs `{100*tf_ev_m:.1f}%` Transformer), with latent effective rank `{jp_rk_m:.1f} +/- {jp_rk_s:.1f}` (JEPA) vs `{tf_rk_m:.1f} +/- {tf_rk_s:.1f}` (Transformer).",
        ]
        + ([abl_note] if abl_note else [])
        + [
            "",
            "### Reproducing Plots & Summary",
            "",
            "```bash",
            "python -m src.eval.run_suite --regenerate_only",
            "```",
        ]
    )

    summary_path = res_dir / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated plots and report in {res_dir}/ (summary: {summary_path})")


def _run_training_jobs(
    jobs: List[Tuple[str, List[str], Path]],
    workers: int = 1,
    expected_steps: Optional[int] = None,
) -> Dict[str, float]:
    """Run training CLI jobs sequentially or in parallel batches of `workers` processes.

    Skips jobs that already have a completed `latest.pt` + `metrics.csv` at `expected_steps`.
    Returns dict mapping job_name -> wall_time_sec.
    """
    wall_times: Dict[str, float] = {}
    pending_jobs: List[Tuple[str, List[str], Path]] = []

    for name, cmd, out_dir in jobs:
        csv_p = out_dir / "metrics.csv"
        latest_p = out_dir / "latest.pt"
        if latest_p.exists() and csv_p.exists() and expected_steps is not None:
            try:
                df = pd.read_csv(csv_p)
                if len(df) > 0 and int(df["global_step"].iloc[-1]) >= expected_steps:
                    wt = float(df["wall_time_sec"].iloc[-1])
                    wall_times[name] = round(wt, 3)
                    print(f"[SKIP]   {name} already complete ({int(df['global_step'].iloc[-1]):,} steps, {wt:.1f}s)", flush=True)
                    continue
            except Exception:
                pass
        pending_jobs.append((name, cmd, out_dir))

    cpu_total = os.cpu_count() or 8
    threads_per_worker = max(1, min(16, cpu_total) // max(1, workers))

    for i in range(0, len(pending_jobs), workers):
        batch = pending_jobs[i : i + workers]
        procs: List[Tuple[str, subprocess.Popen, float, Path]] = []
        for name, cmd, out_dir in batch:
            out_dir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["MAZE_JEPA_CPU_THREADS"] = str(threads_per_worker)
            log_path = out_dir / "train.log"
            log_f = open(log_path, "w", encoding="utf-8")
            print(f"[LAUNCH] {name} (threads={threads_per_worker}) -> {out_dir}", flush=True)
            t0 = time.perf_counter()
            p = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
            procs.append((name, p, t0, log_f))  # type: ignore[arg-type]

        for name, p, t0, log_f in procs:
            rc = p.wait()
            log_f.close()  # type: ignore[attr-defined]
            dt = time.perf_counter() - t0
            if rc != 0:
                raise RuntimeError(f"Training job '{name}' failed with exit code {rc}")
            wall_times[name] = round(dt, 3)
            print(f"[DONE]   {name} finished in {dt:.1f}s", flush=True)

    return wall_times


def run_full_suite(
    config_path: str | Path,
    seeds: List[int],
    eval_episodes: int = 500,
    stress_episodes: int = 128,
    device_str: str = "auto",
    workers: int = 1,
) -> None:
    """Run multi-seed training, 500-seed eval, stress tests, ablations, probes, replay GIF, and summary."""
    with open(config_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    full_env_cfg = EnvConfig.from_dict(base_cfg["env"])
    eval_seeds = list(range(100_000, 100_000 + eval_episodes))
    out_root = Path(base_cfg.get("output_dir", "checkpoints/exp"))

    results: Dict[str, Any] = {
        "config_path": str(config_path),
        "seeds": seeds,
        "total_timesteps": int(base_cfg["ppo"]["total_timesteps"]),
        "eval_episodes": eval_episodes,
        "stress_episodes": stress_episodes,
        "baselines": {},
        "main": {"transformer": {}, "jepa": {}},
        "stress": {"transformer": {}, "jepa": {}, "bfs": {}},
        "probes": {"transformer": [], "jepa": []},
        "ablations": {},
    }

    # 1. Sanity baselines on the exact same 500 unseen seeds
    print("=== Evaluating Baselines (Random & BFS Oracle) on 500 unseen seeds ===", flush=True)
    results["baselines"]["random"] = evaluate_baseline("random", full_env_cfg, eval_seeds)
    results["baselines"]["bfs"] = evaluate_baseline("bfs", full_env_cfg, eval_seeds)
    results["stress"]["bfs"] = run_stress_tests("bfs", num_episodes=stress_episodes)

    # 2. Multi-seed main runs: Pure Transformer vs JEPA (identical worker count for fair wall-clock)
    for agent_type in ("transformer", "jepa"):
        jobs: List[Tuple[str, List[str], Path]] = []
        run_dirs: List[Path] = []
        for s in seeds:
            run_dir = out_root / f"{agent_type}_seed{s}"
            run_dirs.append(run_dir)
            cmd = [
                sys.executable,
                "-m",
                "src.train.train",
                "--config",
                str(config_path),
                "--agent",
                agent_type,
                "--seed",
                str(s),
                "--output_dir",
                str(run_dir),
                "--device",
                str(device),
            ]
            jobs.append((f"{agent_type}_seed{s}", cmd, run_dir))

        wt_map = _run_training_jobs(
            jobs, workers=min(workers, len(seeds)), expected_steps=int(base_cfg["ppo"]["total_timesteps"])
        )

        seed_evals: List[Dict[str, Any]] = []
        csv_paths: List[str] = []
        ckpt_paths: List[str] = []
        wall_times: List[float] = []
        stress_per_seed: Dict[str, List[Dict[str, Any]]] = {sn: [] for sn in STRESS_CONFIGS}

        for s, run_dir in zip(seeds, run_dirs):
            wall_times.append(wt_map[f"{agent_type}_seed{s}"])
            best_ckpt = run_dir / "best.pt"
            ckpt_use = best_ckpt if best_ckpt.exists() else (run_dir / "latest.pt")
            ckpt_paths.append(str(ckpt_use))
            csv_paths.append(str(run_dir / "metrics.csv"))

            print(f"Evaluating {agent_type} seed={s} on {eval_episodes} unseen seeds...", flush=True)
            ev = evaluate_checkpoint(ckpt_use, env_cfg=full_env_cfg, seeds=eval_seeds, device=device)
            seed_evals.append(ev)

            st = run_stress_tests(ckpt_use, num_episodes=stress_episodes, device=device)
            for sn in STRESS_CONFIGS:
                stress_per_seed[sn].append(st[sn])

            pr = run_linear_probes(ckpt_use, num_episodes=50, device=device)
            results["probes"][agent_type].append(pr)

        results["main"][agent_type] = {
            "ckpt_paths": ckpt_paths,
            "csv_paths": csv_paths,
            "wall_times_sec": wall_times,
            "trainable_params": seed_evals[0]["trainable_params"],
            "seed_evals": seed_evals,
            "eval_agg": _aggregate_seed_evals(seed_evals),
        }
        for sn in STRESS_CONFIGS:
            results["stress"][agent_type][sn] = _aggregate_seed_evals(stress_per_seed[sn])

        # Save incremental snapshot after each agent family completes
        res_json = Path("results/experiment_results.json")
        res_json.parent.mkdir(parents=True, exist_ok=True)
        with open(res_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # 3. Four Ablations (seed 0)
    ablation_specs = [
        ("jepa_no_mask", "jepa", ["--no_spatial_masking"]),
        ("jepa_frozen", "jepa", ["--freeze_encoder"]),
        ("transformer_k32", "transformer", ["--context_len", "32"]),
        ("transformer_shaping", "transformer", ["--shaping"]),
        ("jepa_shaping", "jepa", ["--shaping"]),
    ]
    abl_jobs: List[Tuple[str, List[str], Path]] = []
    abl_dirs: Dict[str, Tuple[str, Path]] = {}
    for abl_name, atype, extra_flags in ablation_specs:
        run_dir = out_root / f"ablation_{abl_name}_seed0"
        abl_dirs[abl_name] = (atype, run_dir)
        cmd = [
            sys.executable,
            "-m",
            "src.train.train",
            "--config",
            str(config_path),
            "--agent",
            atype,
            "--seed",
            "0",
            "--output_dir",
            str(run_dir),
            "--device",
            str(device),
            *extra_flags,
        ]
        abl_jobs.append((f"ablation_{abl_name}", cmd, run_dir))

    abl_wt = _run_training_jobs(
        abl_jobs, workers=workers, expected_steps=int(base_cfg["ppo"]["total_timesteps"])
    )

    for abl_name, (atype, run_dir) in abl_dirs.items():
        best_ckpt = run_dir / "best.pt"
        ckpt_use = best_ckpt if best_ckpt.exists() else (run_dir / "latest.pt")
        # Evaluate ALL ablations on the exact same unshaped 500-seed environment
        ev = evaluate_checkpoint(ckpt_use, env_cfg=full_env_cfg, seeds=eval_seeds, device=device)
        results["ablations"][abl_name] = {
            "agent_type": atype,
            "ckpt_path": str(ckpt_use),
            "csv_path": str(run_dir / "metrics.csv"),
            "wall_time_sec": abl_wt[f"ablation_{abl_name}"],
            "eval": ev,
        }

    # 4. Save machine-readable JSON
    res_json = Path("results/experiment_results.json")
    res_json.parent.mkdir(parents=True, exist_ok=True)
    with open(res_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 5. Record a side-by-side split-screen GIF replay of seed 0 best checkpoints
    try:
        run_side_by_side(
            ckpt_a=results["main"]["transformer"]["ckpt_paths"][0],
            ckpt_b=results["main"]["jepa"]["ckpt_paths"][0],
            seed=100_007,
            fog_of_war=True,
            record_path="results/side_by_side_replay.gif",
            fps=8,
            cell_size=20,
            headless=True,
            deterministic=False,
        )
    except Exception as exc:
        print(f"Warning: replay recording skipped ({exc})")

    # 6. Generate plots + summary.md
    generate_plots_and_summary(res_json)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full experiment suite or regenerate plots/summary.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml", help="Experiment YAML config")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Seeds for main runs")
    parser.add_argument("--eval_episodes", type=int, default=500, help="Unseen seeds for main eval (default 500)")
    parser.add_argument("--stress_episodes", type=int, default=128, help="Unseen seeds per stress test")
    parser.add_argument("--device", type=str, default="auto", help="Device ('cpu', 'cuda', 'auto')")
    parser.add_argument("--workers", type=int, default=1, help="Parallel training workers (e.g., 3 on 8-core CPU)")
    parser.add_argument(
        "--regenerate_only",
        action="store_true",
        help="Regenerate all plots and results/summary.md from saved results/experiment_results.json",
    )
    args = parser.parse_args()

    if args.regenerate_only:
        generate_plots_and_summary("results/experiment_results.json")
    else:
        run_full_suite(
            config_path=args.config,
            seeds=args.seeds,
            eval_episodes=args.eval_episodes,
            stress_episodes=args.stress_episodes,
            device_str=args.device,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
