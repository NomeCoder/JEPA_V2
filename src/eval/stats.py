"""Statistical inference, paired evaluation, and PPO-vs-JEPA gradient alignment diagnostics.

Implements:
- Wilson 95% confidence intervals for binomial proportions (success rates).
- Exact two-sided McNemar's test for paired binary outcomes on identical unseen maze seeds.
- Paired bootstrap 95% CIs and p-values for episode return differences.
- Exact two-sided permutation tests across n >= 5 seeds.
- Paired vectorized checkpoint evaluation returning raw per-episode arrays (for both stochastic and deterministic checks).
- Direct cosine similarity measurement between PPO and JEPA gradients on the shared context encoder.
"""

from __future__ import annotations

import itertools
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import fisher_exact, permutation_test as scipy_permutation_test
import torch

from src.agents.factory import ObsHistoryBuffer, load_checkpoint
from src.env.game_env import EnvConfig
from src.env.vec_env import VecMazeEnv
from src.eval.evaluate import _summarize_episodes
from src.train.ppo import _extract_jepa_clips


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Return Wilson score 95% CI (lo, hi) in [0, 1] for k successes out of n trials."""
    if n <= 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(wins_a: Sequence[int], wins_b: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar's test on paired binary win indicators."""
    a = np.asarray(wins_a, dtype=np.int64)
    b = np.asarray(wins_b, dtype=np.int64)
    assert len(a) == len(b)
    both_win = int(np.sum((a == 1) & (b == 1)))
    only_a = int(np.sum((a == 1) & (b == 0)))
    only_b = int(np.sum((a == 0) & (b == 1)))
    both_lose = int(np.sum((a == 0) & (b == 0)))
    n_disc = only_a + only_b
    if n_disc == 0:
        p_val = 1.0
    else:
        # Exact two-sided binomial p-value for min(only_a, only_b) ~ Bin(n_disc, 0.5)
        k_min = min(only_a, only_b)
        log2_n = n_disc * math.log(0.5)
        tail = sum(math.exp(math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log2_n) for i in range(k_min + 1))
        p_val = min(1.0, 2.0 * tail)
    return {
        "n": int(len(a)),
        "wins_a": int(np.sum(a)),
        "wins_b": int(np.sum(b)),
        "both_win": both_win,
        "only_a": only_a,
        "only_b": only_b,
        "both_lose": both_lose,
        "p_value": float(p_val),
    }


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 5000,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI and two-sided p-value for mean(B - A)."""
    diff = np.asarray(vals_b, dtype=np.float64) - np.asarray(vals_a, dtype=np.float64)
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided sign bootstrap p-value
    p_pos = float(np.mean(boot_means >= 0.0))
    p_neg = float(np.mean(boot_means <= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"diff_mean": obs, "ci_lo": float(lo), "ci_hi": float(hi), "p_value": float(p_val)}


def exact_permutation_test(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, float]:
    """Exact two-sided permutation test for difference in means across independent seeds.

    Uses SciPy's vectorized exact permutation test so n=10 per arm (184,756 permutations)
    runs quickly without Monte Carlo approximation.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    na, nb = len(a), len(b)
    n_comb = math.comb(na + nb, na)
    if na < 2 or nb < 2:
        return {
            "mean_a": float(a.mean()) if na else float("nan"),
            "mean_b": float(b.mean()) if nb else float("nan"),
            "diff_b_minus_a": float(b.mean() - a.mean()) if (na and nb) else float("nan"),
            "p_value": 1.0,
            "num_permutations": int(n_comb),
        }
    res = scipy_permutation_test(
        (b, a),
        statistic=lambda x, y, axis: np.mean(x, axis=axis) - np.mean(y, axis=axis),
        permutation_type="independent",
        vectorized=True,
        n_resamples=np.inf,
        alternative="two-sided",
    )
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff_b_minus_a": float(b.mean() - a.mean()),
        "p_value": float(res.pvalue),
        "num_permutations": int(n_comb),
    }


def bootstrap_seed_ci(vals: Sequence[float], n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Nonparametric bootstrap 95% CI over independent training seeds."""
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci_lo": float(lo), "ci_hi": float(hi)}


def bootstrap_seed_diff_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, float]:
    """Independent two-sample bootstrap 95% CI over seeds for mean(B) - mean(A)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    diffs = b[ib].mean(axis=1) - a[ia].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff_mean": float(b.mean() - a.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def cliffs_delta(vals_a: Sequence[float], vals_b: Sequence[float]) -> float:
    """Cliff's delta effect size in [-1, 1] for B relative to A (positive => B tends larger than A)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = b[:, None] - a[None, :]
    gt = int(np.sum(diff > 0))
    lt = int(np.sum(diff < 0))
    return float((gt - lt) / max(1, len(a) * len(b)))


def holm_correction(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p_values[int(idx)]) * float(m - rank)
        running_max = max(running_max, val)
        adjusted[int(idx)] = min(1.0, running_max)
    return [float(x) for x in adjusted]


def fisher_exact_collapse(collapsed_a: int, total_a: int, collapsed_b: int, total_b: int) -> Dict[str, float]:
    """Two-sided Fisher's exact test comparing seed collapse fractions between two arms."""
    table = [[collapsed_a, total_a - collapsed_a], [collapsed_b, total_b - collapsed_b]]
    odds, p_val = fisher_exact(table, alternative="two-sided")
    return {
        "rate_a": collapsed_a / max(1, total_a),
        "rate_b": collapsed_b / max(1, total_b),
        "odds_ratio": float(odds),
        "p_value": float(p_val),
    }


@torch.no_grad()
def evaluate_checkpoint_detailed(
    ckpt_path: str | os.PathLike[str],
    env_cfg: EnvConfig,
    seeds: Sequence[int],
    batch_envs: int = 64,
    device: Optional[torch.device] = None,
    deterministic: bool = False,
    policy_rng_seed: int = 2026,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate a checkpoint with fixed policy RNG seed and return (summary_dict, per_episode_records)."""
    t0 = time.perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(policy_rng_seed)
    model, ckpt = load_checkpoint(ckpt_path, device=device)
    records: List[Dict[str, Any]] = []
    idx = 0
    total = len(seeds)

    while idx < total:
        n_batch = min(batch_envs, total - idx)
        batch_seeds = [int(s) for s in seeds[idx : idx + n_batch]]
        vec = VecMazeEnv(num_envs=n_batch, config=env_cfg, seed=batch_seeds[0])
        grids, scalars = vec.reset(seeds=batch_seeds)
        buf = ObsHistoryBuffer(
            num_envs=n_batch,
            context_len=model.context_len,
            obs_channels=env_cfg.obs_channels,
            obs_window=env_cfg.obs_window,
            scalar_dim=env_cfg.scalar_dim,
        )
        buf.push(grids, scalars)
        finished = np.zeros(n_batch, dtype=bool)
        batch_records: List[Optional[Dict[str, Any]]] = [None] * n_batch

        while not np.all(finished):
            active_idx = np.flatnonzero(~finished)
            g_t = torch.from_numpy(buf.grids[active_idx]).to(device)
            s_t = torch.from_numpy(buf.scalars[active_idx]).to(device)
            v_t = torch.from_numpy(buf.valid[active_idx]).to(device)
            actions_act, _, _, _ = model.act(g_t, s_t, valid_steps=v_t, deterministic=deterministic)
            acts_np = actions_act.cpu().numpy()

            for local_j, i in enumerate(active_idx):
                obs, _, term, trunc, info = vec.envs[i].step(int(acts_np[local_j]))
                if term or trunc:
                    finished[i] = True
                    batch_records[i] = {
                        "seed": batch_seeds[i],
                        "outcome": info["outcome"],
                        "win": 1 if info["outcome"] == "win" else 0,
                        "death_cause": info["death_cause"],
                        "steps": int(info["steps"]),
                        "episode_return": float(info["episode_return"]),
                        "enemies_killed": int(info["enemies_killed"]),
                        "guns_picked_up": int(info["guns_picked_up"]),
                    }
                else:
                    if buf.context_len > 1:
                        buf.grids[i, :-1] = buf.grids[i, 1:]
                        buf.scalars[i, :-1] = buf.scalars[i, 1:]
                        buf.valid[i, :-1] = buf.valid[i, 1:]
                    buf.grids[i, -1] = obs["grid"]
                    buf.scalars[i, -1] = obs["scalars"]
                    buf.valid[i, -1] = True

        records.extend([r for r in batch_records if r is not None])
        idx += n_batch

    summary = _summarize_episodes(records, time.perf_counter() - t0)
    wins = int(sum(r["win"] for r in records))
    ci_lo, ci_hi = wilson_ci(wins, len(records))
    summary["wins"] = wins
    summary["wilson_95_lo"] = ci_lo
    summary["wilson_95_hi"] = ci_hi
    summary["agent_type"] = ckpt.get("agent_type")
    summary["trainable_params"] = model.parameter_counts()["trainable"]
    summary["ckpt_path"] = str(ckpt_path)
    summary["deterministic"] = deterministic
    return summary, records


def measure_ppo_jepa_gradient_cosine(
    ckpt_path: str | os.PathLike[str],
    env_cfg: EnvConfig,
    num_envs: int = 32,
    rollout_steps: int = 48,
    seed: int = 777,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Directly measure cosine similarity between PPO and JEPA gradients on JEPA's shared context encoder.

    Collects a short on-policy rollout from the checkpoint, computes grad_ppo and grad_jepa separately
    on `model.context_encoder.parameters()`, and returns cosine similarity and gradient norm ratio.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)
    model, ckpt = load_checkpoint(ckpt_path, device=device)
    model.train()
    orig_stop = model.stop_rl_grad_to_encoder
    model.stop_rl_grad_to_encoder = False  # enable grad flow to measure alignment directly

    k_ctx = model.context_len
    vec = VecMazeEnv(num_envs=num_envs, config=env_cfg, seed=seed)
    obs_g, obs_s = vec.reset()
    buf = ObsHistoryBuffer(num_envs, k_ctx, env_cfg.obs_channels, env_cfg.obs_window, env_cfg.scalar_dim)
    buf.push(obs_g, obs_s)

    prefix_len = max(0, k_ctx - 1)
    tape_grids = np.zeros((prefix_len + rollout_steps, num_envs, env_cfg.obs_channels, env_cfg.obs_window, env_cfg.obs_window), dtype=np.float32)
    tape_scalars = np.zeros((prefix_len + rollout_steps, num_envs, env_cfg.scalar_dim), dtype=np.float32)
    tape_ep_ids = np.full((prefix_len + rollout_steps, num_envs), -1, dtype=np.int64)
    r_actions = np.zeros((rollout_steps, num_envs), dtype=np.int64)
    r_logprobs = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    r_rewards = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    r_dones = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    r_values = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    cur_ep_ids = np.arange(num_envs, dtype=np.int64)
    next_ep = num_envs

    for t in range(rollout_steps):
        tape_grids[prefix_len + t] = obs_g
        tape_scalars[prefix_len + t] = obs_s
        tape_ep_ids[prefix_len + t] = cur_ep_ids
        with torch.no_grad():
            g_t, s_t, v_t = buf.as_tensors(device)
            act, lp, _, val = model.act(g_t, s_t, valid_steps=v_t, deterministic=False)
        acts_np = act.cpu().numpy()
        r_actions[t] = acts_np
        r_logprobs[t] = lp.cpu().numpy()
        r_values[t] = val.cpu().numpy()
        obs_g, obs_s, rew, done, _ = vec.step(acts_np)
        r_rewards[t] = rew
        r_dones[t] = done.astype(np.float32)
        for i in range(num_envs):
            if done[i]:
                cur_ep_ids[i] = next_ep
                next_ep += 1
        buf.push(obs_g, obs_s, dones=done)

    # GAE
    advantages = np.zeros_like(r_rewards)
    last_gae = np.zeros(num_envs, dtype=np.float32)
    for t in reversed(range(rollout_steps)):
        non_term = 1.0 - r_dones[t]
        next_val = r_values[t + 1] if t + 1 < rollout_steps else np.zeros(num_envs, dtype=np.float32)
        delta = r_rewards[t] + 0.99 * next_val * non_term - r_values[t]
        last_gae = delta + 0.99 * 0.95 * non_term * last_gae
        advantages[t] = last_gae
    returns = advantages + r_values

    # Build one PPO chunk minibatch and one JEPA clip minibatch
    stride = max(1, k_ctx // 2)
    eval_start = k_ctx - stride
    t0 = rollout_steps - stride
    cg_b = np.transpose(tape_grids[prefix_len + t0 - eval_start : prefix_len + rollout_steps], (1, 0, 2, 3, 4))
    cs_b = np.transpose(tape_scalars[prefix_len + t0 - eval_start : prefix_len + rollout_steps], (1, 0, 2))
    ce_b = np.transpose(tape_ep_ids[prefix_len + t0 - eval_start : prefix_len + rollout_steps], (1, 0))

    enc_params = [p for p in model.context_encoder.parameters() if p.requires_grad]

    # 1. PPO gradient on shared encoder
    model.zero_grad(set_to_none=True)
    new_lp, ent, new_val = model.evaluate_chunk(
        torch.from_numpy(cg_b).to(device),
        torch.from_numpy(cs_b).to(device),
        torch.from_numpy(ce_b).to(device),
        torch.from_numpy(r_actions[t0:rollout_steps].T).to(device),
        eval_start=eval_start,
    )
    adv_t = torch.from_numpy(advantages[t0:rollout_steps].T).to(device).reshape(-1)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    ret_t = torch.from_numpy(returns[t0:rollout_steps].T).to(device).reshape(-1)
    old_lp = torch.from_numpy(r_logprobs[t0:rollout_steps].T).to(device).reshape(-1)
    ratio = torch.exp(new_lp.reshape(-1) - old_lp)
    pg_loss = torch.max(-adv_t * ratio, -adv_t * torch.clamp(ratio, 0.8, 1.2)).mean()
    vf_loss = 0.5 * ((new_val.reshape(-1) - ret_t) ** 2).mean()
    ppo_loss = pg_loss - 0.015 * ent.mean() + 0.5 * vf_loss
    g_ppo = torch.autograd.grad(ppo_loss, enc_params, allow_unused=True)
    v_ppo = torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(g_ppo, enc_params)])

    # 2. JEPA gradient on shared encoder
    jepa_h = model.pred_horizon
    max_t = rollout_steps - jepa_h
    t_pool = np.repeat(np.arange(max_t, dtype=np.int64), num_envs)
    e_pool = np.tile(np.arange(num_envs, dtype=np.int64), max_t)
    sel = np.random.randint(0, len(t_pool), size=min(64, len(t_pool)))
    cg, cs, cv, fa, fg, fs, fv, fmask = _extract_jepa_clips(
        tape_grids, tape_scalars, tape_ep_ids, r_actions, t_pool[sel], e_pool[sel], prefix_len, k_ctx, jepa_h
    )
    jepa_loss, _ = model.compute_jepa_loss(
        torch.from_numpy(cg).to(device),
        torch.from_numpy(cs).to(device),
        torch.from_numpy(cv).to(device),
        torch.from_numpy(fa).to(device),
        torch.from_numpy(fg).to(device),
        torch.from_numpy(fs).to(device),
        torch.from_numpy(fv).to(device),
        torch.from_numpy(fmask).to(device),
    )
    g_jepa = torch.autograd.grad(jepa_loss, enc_params, allow_unused=True)
    v_jepa = torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(g_jepa, enc_params)])

    model.stop_rl_grad_to_encoder = orig_stop

    norm_ppo = float(v_ppo.norm().item())
    norm_jepa = float(v_jepa.norm().item())
    cos = float(torch.dot(v_ppo, v_jepa).item() / max(1e-12, norm_ppo * norm_jepa))
    return {
        "grad_cosine_ppo_jepa": cos,
        "grad_norm_ppo": norm_ppo,
        "grad_norm_jepa": norm_jepa,
        "grad_norm_ratio_ppo_over_jepa": norm_ppo / max(1e-12, norm_jepa),
    }

