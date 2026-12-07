"""PPO + JEPA trainer with sliding-window sequence support, curriculum, TensorBoard & CSV logging."""

from __future__ import annotations

import csv
import math
import os
import pickle
import random
import subprocess
import sys
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn


class _NoOpWriter:
    def add_scalar(self, *args: Any, **kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


def _make_writer(tb_dir: Path) -> Any:
    if os.environ.get("MAZE_JEPA_DISABLE_TB", "0") == "1":
        return _NoOpWriter()
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir=str(tb_dir))

from src.agents.factory import ObsHistoryBuffer, build_agent
from src.agents.jepa_agent import JEPAAgent
from src.agents.transformer_agent import PureTransformerAgent
from src.env.game_env import ACTION_SHOOT, EnvConfig, MazeSurvivalEnv
from src.env.vec_env import VecMazeEnv
from src.train.curriculum import CurriculumManager


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _package_versions() -> Dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "gymnasium": gym.__version__,
    }


def _compute_effective_rank(z: torch.Tensor) -> float:
    x = z.detach().float().reshape(-1, z.shape[-1])
    if x.shape[0] < 2:
        return float("nan")
    xc = x - x.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(xc)
    s2 = svals * svals
    denom = float(s2.sum().item())
    if denom <= 1e-12:
        return 1.0
    p = (s2 / denom).clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_windows_from_tape(
    tape_grids: np.ndarray,
    tape_scalars: np.ndarray,
    tape_episode_ids: np.ndarray,
    t_indices: np.ndarray,
    e_indices: np.ndarray,
    prefix_len: int,
    context_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct (B, K, ...) observation windows ending at tape positions `prefix_len + t_indices`.

    `tape_*` has shape `(prefix_len + T, N, ...)`.
    `tape_episode_ids` has shape `(prefix_len + T, N)` integer episode IDs so valid_mask
    is True iff a slot belongs to the SAME episode as the current step `prefix_len + t`.
    """
    b = len(t_indices)
    # offsets: (K,) = [-(K-1), ..., -1, 0]
    offsets = np.arange(-(context_len - 1), 1, dtype=np.int64)
    center = prefix_len + t_indices.astype(np.int64)  # (B,)
    pos = center[:, None] + offsets[None, :]  # (B, K)
    envs = e_indices.astype(np.int64)[:, None]  # (B, 1)

    w_grids = tape_grids[pos, envs]  # (B, K, C, 9, 9)
    w_scalars = tape_scalars[pos, envs]  # (B, K, 12)
    cur_ep = tape_episode_ids[center, e_indices.astype(np.int64)][:, None]  # (B, 1)
    w_ep = tape_episode_ids[pos, envs]  # (B, K)
    w_valid = (w_ep == cur_ep) & (w_ep >= 0)  # (B, K)
    # Zero-out invalid slots for clean inputs
    w_grids = np.where(w_valid[:, :, None, None, None], w_grids, 0.0)
    w_scalars = np.where(w_valid[:, :, None], w_scalars, 0.0)
    return w_grids, w_scalars, w_valid


def _extract_jepa_clips(
    tape_grids: np.ndarray,
    tape_scalars: np.ndarray,
    tape_episode_ids: np.ndarray,
    rollout_actions: np.ndarray,
    t_indices: np.ndarray,
    e_indices: np.ndarray,
    prefix_len: int,
    context_len: int,
    pred_horizon: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (ctx_window, future_actions, full_clip[K+H], future_step_mask) for JEPA training.

    Requires t_indices <= T - 1 - pred_horizon so future steps t+1..t+H exist in tape.
    """
    b = len(t_indices)
    k = context_len
    h = pred_horizon
    center = prefix_len + t_indices.astype(np.int64)  # (B,)
    envs_1d = e_indices.astype(np.int64)
    envs = envs_1d[:, None]

    # Full clip offsets: [-(K-1), ..., 0, +1, ..., +H] -> length K + H
    full_offsets = np.arange(-(k - 1), h + 1, dtype=np.int64)
    full_pos = center[:, None] + full_offsets[None, :]  # (B, K+H)

    full_grids = tape_grids[full_pos, envs]
    full_scalars = tape_scalars[full_pos, envs]
    cur_ep = tape_episode_ids[center, envs_1d][:, None]
    full_ep = tape_episode_ids[full_pos, envs]
    full_valid = (full_ep == cur_ep) & (full_ep >= 0)

    full_grids = np.where(full_valid[:, :, None, None, None], full_grids, 0.0)
    full_scalars = np.where(full_valid[:, :, None], full_scalars, 0.0)

    ctx_grids = full_grids[:, :k]
    ctx_scalars = full_scalars[:, :k]
    ctx_valid = full_valid[:, :k]
    future_step_mask = full_valid[:, k:]  # (B, H)

    # Actions a_t, a_{t+1}, ..., a_{t+H-1}
    act_offsets = np.arange(0, h, dtype=np.int64)
    act_t = t_indices.astype(np.int64)[:, None] + act_offsets[None, :]  # (B, H)
    future_actions = rollout_actions[act_t, envs]  # (B, H)

    return (
        ctx_grids,
        ctx_scalars,
        ctx_valid,
        future_actions,
        full_grids,
        full_scalars,
        full_valid,
        future_step_mask,
    )


@torch.no_grad()
def quick_eval_agent(
    model: Union[PureTransformerAgent, JEPAAgent],
    env_cfg: EnvConfig,
    num_episodes: int,
    seed_offset: int,
    device: torch.device,
) -> Dict[str, float]:
    """Run deterministic held-out evaluation episodes (vectorized for speed)."""
    was_training = model.training
    model.eval()
    eval_envs = min(num_episodes, 32)
    vec = VecMazeEnv(num_envs=eval_envs, config=env_cfg, seed=seed_offset)
    seeds = [seed_offset + i for i in range(num_episodes)]

    wins = 0
    deaths = 0
    timeouts = 0
    returns: List[float] = []
    win_steps: List[int] = []
    kills: List[int] = []
    guns: List[int] = []

    idx = 0
    while idx < num_episodes:
        batch_n = min(eval_envs, num_episodes - idx)
        batch_seeds = seeds[idx : idx + batch_n]
        if batch_n < eval_envs:
            vec = VecMazeEnv(num_envs=batch_n, config=env_cfg, seed=seed_offset + idx)
        grids, scalars = vec.reset(seeds=batch_seeds)
        buf = ObsHistoryBuffer(
            num_envs=batch_n,
            context_len=model.context_len,
            obs_channels=env_cfg.obs_channels,
            obs_window=env_cfg.obs_window,
            scalar_dim=env_cfg.scalar_dim,
        )
        buf.push(grids, scalars)
        finished = np.zeros(batch_n, dtype=bool)

        while not np.all(finished):
            active_idx = np.flatnonzero(~finished)
            g_t = torch.from_numpy(buf.grids[active_idx]).to(device)
            s_t = torch.from_numpy(buf.scalars[active_idx]).to(device)
            v_t = torch.from_numpy(buf.valid[active_idx]).to(device)
            actions_act, _, _, _ = model.act(g_t, s_t, valid_steps=v_t, deterministic=False)
            acts_act_np = actions_act.cpu().numpy()
            for local_j, i in enumerate(active_idx):
                obs, _, term, trunc, inf = vec.envs[i].step(int(acts_act_np[local_j]))
                if term or trunc:
                    finished[i] = True
                    outcome = inf["outcome"]
                    if outcome == "win":
                        wins += 1
                        win_steps.append(int(inf["steps"]))
                    elif outcome == "death":
                        deaths += 1
                    else:
                        timeouts += 1
                    returns.append(float(inf["episode_return"]))
                    kills.append(int(inf["enemies_killed"]))
                    guns.append(int(inf["guns_picked_up"]))
                else:
                    if buf.context_len > 1:
                        buf.grids[i, :-1] = buf.grids[i, 1:]
                        buf.scalars[i, :-1] = buf.scalars[i, 1:]
                        buf.valid[i, :-1] = buf.valid[i, 1:]
                    buf.grids[i, -1] = obs["grid"]
                    buf.scalars[i, -1] = obs["scalars"]
                    buf.valid[i, -1] = True

        idx += batch_n

    if was_training:
        model.train()

    n = max(1, num_episodes)
    return {
        "eval_success_rate": wins / n,
        "eval_death_rate": deaths / n,
        "eval_timeout_rate": timeouts / n,
        "eval_mean_return": float(np.mean(returns)) if returns else 0.0,
        "eval_mean_kills": float(np.mean(kills)) if kills else 0.0,
        "eval_mean_guns": float(np.mean(guns)) if guns else 0.0,
        "eval_win_steps": float(np.mean(win_steps)) if win_steps else float(env_cfg.max_steps),
    }


def train_ppo(
    cfg: Dict[str, Any],
    agent_type: str,
    seed: int = 0,
    output_dir: str | Path = "checkpoints/run",
    resume_path: Optional[str | Path] = None,
    device_str: str = "auto",
) -> Path:
    """Train Agent A (transformer) or Agent B (jepa) with PPO (+ JEPA objective for Agent B)."""
    set_global_seeds(seed)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    if device.type == "cpu":
        env_threads = os.environ.get("MAZE_JEPA_CPU_THREADS")
        if env_threads is not None:
            torch.set_num_threads(max(1, int(env_threads)))
        else:
            cpu_n = os.cpu_count() or 8
            torch.set_num_threads(min(16, cpu_n))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = out_dir / "tb"
    writer = _make_writer(tb_dir)
    csv_path = out_dir / "metrics.csv"

    ppo_cfg = cfg["ppo"]
    acfg = cfg["agent"]
    gamma = float(ppo_cfg["gamma"])
    gae_lambda = float(ppo_cfg["gae_lambda"])
    num_envs = int(ppo_cfg["num_envs"])
    rollout_steps = int(ppo_cfg["rollout_steps"])
    total_timesteps = int(ppo_cfg["total_timesteps"])
    batch_size = num_envs * rollout_steps
    num_updates = max(1, math.ceil(total_timesteps / batch_size))
    minibatch_size = min(int(ppo_cfg["minibatch_size"]), batch_size)
    update_epochs = int(ppo_cfg["update_epochs"])
    base_lr = float(ppo_cfg["learning_rate"])
    min_lr = float(ppo_cfg.get("min_lr", base_lr * 0.1))
    lr_schedule = str(ppo_cfg.get("lr_schedule", "cosine"))
    clip_coef = float(ppo_cfg["clip_coef"])
    ent_coef = float(ppo_cfg["ent_coef"])
    vf_coef = float(ppo_cfg["vf_coef"])
    max_grad_norm = float(ppo_cfg["max_grad_norm"])
    norm_adv = bool(ppo_cfg.get("normalize_advantages", True))
    eval_interval = int(ppo_cfg.get("eval_interval_updates", 10))
    eval_episodes = int(ppo_cfg.get("eval_episodes", 32))
    ckpt_interval = int(ppo_cfg.get("checkpoint_interval_updates", 20))

    jepa_lambda = float(acfg.get("jepa_loss_weight", 1.0))
    jepa_batch_size = int(acfg.get("jepa_batch_size", 256))

    # Full target env config (used for held-out evaluation)
    full_env_cfg = EnvConfig.from_dict(cfg["env"], gamma=gamma)
    curriculum = CurriculumManager(cfg)

    # Active training env config starts at curriculum stage 0
    train_env_cfg = deepcopy(full_env_cfg)
    for k, v in curriculum.current_stage.to_env_kwargs().items():
        setattr(train_env_cfg, k, v)

    model = build_agent(cfg, agent_type=agent_type, env_cfg=full_env_cfg).to(device)
    is_jepa = isinstance(model, JEPAAgent)
    pcounts = model.parameter_counts()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        eps=1e-5,
        weight_decay=1e-4,
    )

    start_update = 0
    global_step = 0
    best_eval_sr = -1.0
    start_wall_offset = 0.0
    resumed_ckpt: Optional[Dict[str, Any]] = None

    if resume_path is not None:
        resumed_ckpt = torch.load(Path(resume_path), map_location=device, weights_only=False)
        model.load_state_dict(resumed_ckpt["model_state_dict"])
        if "optimizer_state_dict" in resumed_ckpt:
            optimizer.load_state_dict(resumed_ckpt["optimizer_state_dict"])
        if "curriculum_state" in resumed_ckpt:
            curriculum.load_state_dict(resumed_ckpt["curriculum_state"])
            for k, v in curriculum.current_stage.to_env_kwargs().items():
                setattr(train_env_cfg, k, v)
        start_update = int(resumed_ckpt.get("update", 0))
        global_step = int(resumed_ckpt.get("global_step", 0))
        best_eval_sr = float(resumed_ckpt.get("best_eval_sr", -1.0))
        start_wall_offset = float(resumed_ckpt.get("wall_time_sec", 0.0))

    git_commit = _get_git_commit()
    pkg_versions = _package_versions()
    print(
        f"[{agent_type.upper()} | seed={seed}] device={device} | git={git_commit} | "
        f"trainable_params={pcounts['trainable']:,} (total={pcounts['total']:,}) | "
        f"updates={num_updates} ({num_updates * batch_size:,} steps) | "
        f"stage={curriculum.current_stage.name}"
    )

    k_ctx = model.context_len
    prefix_len = k_ctx - 1
    history_buf = ObsHistoryBuffer(
        num_envs=num_envs,
        context_len=k_ctx,
        obs_channels=full_env_cfg.obs_channels,
        obs_window=full_env_cfg.obs_window,
        scalar_dim=full_env_cfg.scalar_dim,
    )
    prefix_grids = np.zeros(
        (prefix_len, num_envs, full_env_cfg.obs_channels, full_env_cfg.obs_window, full_env_cfg.obs_window),
        dtype=np.float32,
    )
    prefix_scalars = np.zeros((prefix_len, num_envs, full_env_cfg.scalar_dim), dtype=np.float32)
    prefix_ep_ids = np.full((prefix_len, num_envs), -1, dtype=np.int64)
    cur_ep_ids = np.arange(num_envs, dtype=np.int64)
    next_ep_id = num_envs

    recent_returns: Deque[float] = deque(maxlen=64)
    recent_steps: Deque[int] = deque(maxlen=64)
    recent_kills: Deque[int] = deque(maxlen=64)
    recent_guns: Deque[int] = deque(maxlen=64)
    recent_wins: Deque[float] = deque(maxlen=64)
    recent_deaths: Deque[float] = deque(maxlen=64)
    recent_timeouts: Deque[float] = deque(maxlen=64)

    last_eval: Dict[str, float] = {
        "eval_success_rate": float("nan"),
        "eval_death_rate": float("nan"),
        "eval_timeout_rate": float("nan"),
        "eval_mean_return": float("nan"),
        "eval_mean_kills": float("nan"),
        "eval_mean_guns": float("nan"),
        "eval_win_steps": float("nan"),
    }

    if resumed_ckpt is not None and "vec_env_pickle" in resumed_ckpt:
        vec_env = pickle.loads(resumed_ckpt["vec_env_pickle"])
        obs_g = resumed_ckpt["obs_g"].copy()
        obs_s = resumed_ckpt["obs_s"].copy()
        hb = resumed_ckpt["history_buf_state"]
        history_buf.grids = hb["grids"].copy()
        history_buf.scalars = hb["scalars"].copy()
        history_buf.valid = hb["valid"].copy()
        ps = resumed_ckpt["prefix_state"]
        prefix_grids = ps["prefix_grids"].copy()
        prefix_scalars = ps["prefix_scalars"].copy()
        prefix_ep_ids = ps["prefix_ep_ids"].copy()
        cur_ep_ids = ps["cur_ep_ids"].copy()
        next_ep_id = int(ps["next_ep_id"])
        rq = resumed_ckpt.get("recent_queues", {})
        recent_returns = deque(rq.get("returns", []), maxlen=64)
        recent_steps = deque(rq.get("steps", []), maxlen=64)
        recent_kills = deque(rq.get("kills", []), maxlen=64)
        recent_guns = deque(rq.get("guns", []), maxlen=64)
        recent_wins = deque(rq.get("wins", []), maxlen=64)
        recent_deaths = deque(rq.get("deaths", []), maxlen=64)
        recent_timeouts = deque(rq.get("timeouts", []), maxlen=64)
        if "last_eval" in resumed_ckpt:
            last_eval = dict(resumed_ckpt["last_eval"])
        # Restore exact RNG states last so subsequent steps match uninterrupted execution
        rs = resumed_ckpt.get("rng_state")
        if rs is not None:
            random.setstate(rs["python"])
            np.random.set_state(rs["numpy"])
            torch.set_rng_state(rs["torch_cpu"].cpu())
            if torch.cuda.is_available() and rs.get("torch_cuda") is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in rs["torch_cuda"]])
    else:
        vec_env = VecMazeEnv(num_envs=num_envs, config=train_env_cfg, seed=seed * 1000 + 17)
        obs_g, obs_s = vec_env.reset()
        history_buf.push(obs_g, obs_s)

    csv_fields = [
        "update",
        "global_step",
        "wall_time_sec",
        "fps",
        "stage_idx",
        "stage_name",
        "lr",
        "train_success_rate",
        "train_death_rate",
        "train_timeout_rate",
        "train_mean_return",
        "train_mean_steps",
        "train_mean_kills",
        "train_mean_guns",
        "train_shoot_freq",
        "policy_loss",
        "value_loss",
        "entropy",
        "jepa_loss",
        "jepa_temp_loss",
        "jepa_spatial_loss",
        "jepa_var_loss",
        "latent_std_mean",
        "latent_std_min",
        "latent_std_max",
        "latent_effective_rank",
        "ema_tau",
        "eval_success_rate",
        "eval_death_rate",
        "eval_timeout_rate",
        "eval_mean_return",
        "eval_mean_kills",
        "eval_mean_guns",
        "eval_win_steps",
        "trainable_params",
    ]
    write_header = not (resume_path is not None and csv_path.exists())
    csv_file = open(csv_path, "a" if not write_header else "w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    if write_header:
        csv_writer.writeheader()

    t0 = time.perf_counter()
    checkpoint_updates = set(int(u) for u in ppo_cfg.get("checkpoint_updates", []))
    save_latest_every_update = bool(ppo_cfg.get("save_latest_every_update", False))

    # Rollout storage arrays
    r_grids = np.zeros(
        (rollout_steps, num_envs, full_env_cfg.obs_channels, full_env_cfg.obs_window, full_env_cfg.obs_window),
        dtype=np.float32,
    )
    r_scalars = np.zeros((rollout_steps, num_envs, full_env_cfg.scalar_dim), dtype=np.float32)
    r_ep_ids = np.zeros((rollout_steps, num_envs), dtype=np.int64)
    r_actions = np.zeros((rollout_steps, num_envs), dtype=np.int64)
    r_logprobs = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    r_rewards = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    r_dones = np.zeros((rollout_steps, num_envs), dtype=bool)
    r_values = np.zeros((rollout_steps, num_envs), dtype=np.float32)

    def _save_ckpt(filename: str, upd: int, include_resume_state: bool = False) -> Path:
        path = out_dir / filename
        payload: Dict[str, Any] = {
            "agent_type": agent_type,
            "config": cfg,
            "seed": seed,
            "git_commit": git_commit,
            "package_versions": pkg_versions,
            "update": upd,
            "global_step": global_step,
            "wall_time_sec": start_wall_offset + (time.perf_counter() - t0),
            "best_eval_sr": best_eval_sr,
            "parameter_counts": pcounts,
            "curriculum_state": curriculum.state_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        if include_resume_state:
            payload["vec_env_pickle"] = pickle.dumps(vec_env)
            payload["obs_g"] = obs_g.copy()
            payload["obs_s"] = obs_s.copy()
            payload["history_buf_state"] = {
                "grids": history_buf.grids.copy(),
                "scalars": history_buf.scalars.copy(),
                "valid": history_buf.valid.copy(),
            }
            payload["prefix_state"] = {
                "prefix_grids": prefix_grids.copy(),
                "prefix_scalars": prefix_scalars.copy(),
                "prefix_ep_ids": prefix_ep_ids.copy(),
                "cur_ep_ids": cur_ep_ids.copy(),
                "next_ep_id": next_ep_id,
            }
            payload["recent_queues"] = {
                "returns": list(recent_returns),
                "steps": list(recent_steps),
                "kills": list(recent_kills),
                "guns": list(recent_guns),
                "wins": list(recent_wins),
                "deaths": list(recent_deaths),
                "timeouts": list(recent_timeouts),
            }
            payload["last_eval"] = dict(last_eval)
            payload["rng_state"] = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(path)
        return path

    try:
        for update in range(start_update + 1, num_updates + 1):
            # Learning rate schedule
            progress = float(update - 1) / float(max(1, num_updates))
            if lr_schedule == "cosine":
                cur_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
            else:
                cur_lr = base_lr
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # 1. Collect rollout of `rollout_steps` across `num_envs`
            model.eval()
            for step in range(rollout_steps):
                r_grids[step] = obs_g
                r_scalars[step] = obs_s
                r_ep_ids[step] = cur_ep_ids

                with torch.no_grad():
                    g_t, s_t, v_t = history_buf.as_tensors(device)
                    act_t, lp_t, _, val_t = model.act(g_t, s_t, valid_steps=v_t, deterministic=False)

                acts_np = act_t.cpu().numpy()
                r_actions[step] = acts_np
                r_logprobs[step] = lp_t.cpu().numpy()
                r_values[step] = val_t.cpu().numpy()

                next_g, next_s, rews, dones, infos = vec_env.step(acts_np)
                r_rewards[step] = rews
                r_dones[step] = dones
                global_step += num_envs

                for i in range(num_envs):
                    if dones[i]:
                        inf = infos[i]
                        won = inf["final_outcome"] == "win"
                        died = inf["final_outcome"] == "death"
                        timed_out = inf["final_outcome"] == "timeout"
                        curriculum.record_episode(won)
                        recent_wins.append(1.0 if won else 0.0)
                        recent_deaths.append(1.0 if died else 0.0)
                        recent_timeouts.append(1.0 if timed_out else 0.0)
                        recent_returns.append(float(inf["final_return"]))
                        recent_steps.append(int(inf["final_steps"]))
                        recent_kills.append(int(inf["final_enemies_killed"]))
                        recent_guns.append(int(inf["final_guns_picked_up"]))
                        cur_ep_ids[i] = next_ep_id
                        next_ep_id += 1

                history_buf.push(next_g, next_s, dones=dones)
                obs_g, obs_s = next_g, next_s

            # Bootstrap last value for GAE
            with torch.no_grad():
                g_t, s_t, v_t = history_buf.as_tensors(device)
                _, next_val_t, _ = model.forward(g_t, s_t, valid_steps=v_t)
                next_values = next_val_t.cpu().numpy()

            # Compute GAE advantages and returns
            advantages = np.zeros((rollout_steps, num_envs), dtype=np.float32)
            last_gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(rollout_steps)):
                non_term = (~r_dones[t]).astype(np.float32)
                next_v = next_values if t == rollout_steps - 1 else r_values[t + 1]
                delta = r_rewards[t] + gamma * next_v * non_term - r_values[t]
                last_gae = delta + gamma * gae_lambda * non_term * last_gae
                advantages[t] = last_gae
            returns = advantages + r_values

            # Concatenate prefix + rollout tape for exact window reconstruction
            tape_grids = np.concatenate([prefix_grids, r_grids], axis=0)
            tape_scalars = np.concatenate([prefix_scalars, r_scalars], axis=0)
            tape_ep_ids = np.concatenate([prefix_ep_ids, r_ep_ids], axis=0)

            # Update prefix for next rollout
            if prefix_len > 0:
                prefix_grids = tape_grids[-prefix_len:].copy()
                prefix_scalars = tape_scalars[-prefix_len:].copy()
                prefix_ep_ids = tape_ep_ids[-prefix_len:].copy()

            # 2. Chunked Causal PPO (+ JEPA) optimization epochs
            # Split each env's rollout into chunks of length `chunk_len = k_ctx` with stride
            # `stride = max(1, k_ctx // 2)` so every transition is evaluated once per epoch
            # with >= (k_ctx - stride) steps of causal warm-up history.
            model.train()
            stride = max(1, k_ctx // 2)
            eval_start = k_ctx - stride  # warm-up steps before evaluated suffix

            chunk_starts_t = list(range(0, rollout_steps, stride))
            chunk_grids_list = []
            chunk_scalars_list = []
            chunk_ep_list = []
            chunk_act_list = []
            chunk_oldlp_list = []
            chunk_adv_list = []
            chunk_ret_list = []
            chunk_mask_list = []

            for t0_s in chunk_starts_t:
                t1_s = min(rollout_steps, t0_s + stride)
                actual_s = t1_s - t0_s
                # Window in tape covers [prefix_len + t0_s - eval_start : prefix_len + t0_s + stride]
                # If tail chunk is shorter than stride, shift window left and mask already-covered steps
                if actual_s < stride:
                    end_t = rollout_steps
                    start_t = max(0, end_t - stride)
                    valid_tail = np.zeros(stride, dtype=bool)
                    valid_tail[stride - actual_s :] = True
                else:
                    start_t = t0_s
                    end_t = t1_s
                    valid_tail = np.ones(stride, dtype=bool)

                tape_start = prefix_len + start_t - eval_start
                tape_end = prefix_len + end_t
                # (K, N, ...) -> transpose to (N, K, ...)
                cg_b = np.transpose(tape_grids[tape_start:tape_end], (1, 0, 2, 3, 4))
                cs_b = np.transpose(tape_scalars[tape_start:tape_end], (1, 0, 2))
                ce_b = np.transpose(tape_ep_ids[tape_start:tape_end], (1, 0))

                chunk_grids_list.append(cg_b)
                chunk_scalars_list.append(cs_b)
                chunk_ep_list.append(ce_b)
                chunk_act_list.append(r_actions[start_t:end_t].T)
                chunk_oldlp_list.append(r_logprobs[start_t:end_t].T)
                chunk_adv_list.append(advantages[start_t:end_t].T)
                chunk_ret_list.append(returns[start_t:end_t].T)
                chunk_mask_list.append(np.broadcast_to(valid_tail[None, :], (num_envs, stride)).copy())

            all_c_grids = np.concatenate(chunk_grids_list, axis=0)      # (M, K, C, 9, 9)
            all_c_scalars = np.concatenate(chunk_scalars_list, axis=0)  # (M, K, 12)
            all_c_eps = np.concatenate(chunk_ep_list, axis=0)           # (M, K)
            all_c_acts = np.concatenate(chunk_act_list, axis=0)         # (M, S)
            all_c_oldlp = np.concatenate(chunk_oldlp_list, axis=0)      # (M, S)
            all_c_adv = np.concatenate(chunk_adv_list, axis=0)          # (M, S)
            all_c_ret = np.concatenate(chunk_ret_list, axis=0)          # (M, S)
            all_c_mask = np.concatenate(chunk_mask_list, axis=0)        # (M, S)
            num_chunks = all_c_grids.shape[0]
            mb_chunks = max(1, min(num_chunks, minibatch_size // max(1, stride)))

            # Eligible indices for JEPA multi-step future prediction (t <= T - 1 - H)
            jepa_h = model.pred_horizon if is_jepa else 0
            jepa_max_t = rollout_steps - jepa_h
            if is_jepa and jepa_max_t > 0:
                jepa_t_pool = np.repeat(np.arange(jepa_max_t, dtype=np.int64), num_envs)
                jepa_e_pool = np.tile(np.arange(num_envs, dtype=np.int64), jepa_max_t)
                jepa_pool_n = len(jepa_t_pool)
            else:
                jepa_pool_n = 0

            pg_losses: List[float] = []
            vf_losses: List[float] = []
            ent_vals: List[float] = []
            jepa_metrics_accum: Dict[str, List[float]] = {
                "jepa_loss": [],
                "jepa_temp_loss": [],
                "jepa_spatial_loss": [],
                "jepa_var_loss": [],
                "latent_std_mean": [],
                "latent_std_min": [],
                "latent_std_max": [],
            }
            last_tau = float("nan")

            chunk_indices = np.arange(num_chunks)
            for _ in range(update_epochs):
                np.random.shuffle(chunk_indices)
                for start in range(0, num_chunks, mb_chunks):
                    mb = chunk_indices[start : start + mb_chunks]

                    cg_t = torch.from_numpy(all_c_grids[mb]).to(device)
                    cs_t = torch.from_numpy(all_c_scalars[mb]).to(device)
                    ce_t = torch.from_numpy(all_c_eps[mb]).to(device)
                    act_t = torch.from_numpy(all_c_acts[mb]).to(device)
                    old_lp_t = torch.from_numpy(all_c_oldlp[mb]).to(device)
                    adv_t = torch.from_numpy(all_c_adv[mb]).to(device)
                    ret_t = torch.from_numpy(all_c_ret[mb]).to(device)
                    mask_t = torch.from_numpy(all_c_mask[mb]).to(device)

                    use_vicreg_aux = (not is_jepa) and getattr(model, "use_vicreg_aux", False)
                    if use_vicreg_aux:
                        new_lp, entropy, new_val, z_eval_chunk = model.evaluate_chunk(
                            cg_t, cs_t, ce_t, act_t, eval_start=eval_start, return_latents=True
                        )
                    else:
                        new_lp, entropy, new_val = model.evaluate_chunk(cg_t, cs_t, ce_t, act_t, eval_start=eval_start)
                        z_eval_chunk = None

                    # Flatten valid transitions in this minibatch
                    m_flat = mask_t.reshape(-1)
                    lp_f = new_lp.reshape(-1)[m_flat]
                    old_lp_f = old_lp_t.reshape(-1)[m_flat]
                    ent_f = entropy.reshape(-1)[m_flat]
                    val_f = new_val.reshape(-1)[m_flat]
                    adv_f = adv_t.reshape(-1)[m_flat]
                    ret_f = ret_t.reshape(-1)[m_flat]

                    if norm_adv and len(adv_f) > 1:
                        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)

                    log_ratio = lp_f - old_lp_f
                    ratio = torch.exp(log_ratio)

                    pg_loss1 = -adv_f * ratio
                    pg_loss2 = -adv_f * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    v_loss = 0.5 * ((val_f - ret_f) ** 2).mean()
                    ent_loss = ent_f.mean()
                    ppo_loss = pg_loss - ent_coef * ent_loss + vf_coef * v_loss

                    total_loss = ppo_loss
                    if use_vicreg_aux and z_eval_chunk is not None:
                        total_loss = total_loss + model.compute_vicreg_loss(z_eval_chunk)

                    # Agent B: add JEPA latent-prediction objective
                    if is_jepa and jepa_pool_n > 0:
                        jb = min(jepa_batch_size, jepa_pool_n)
                        j_sel = np.random.randint(0, jepa_pool_n, size=jb)
                        (
                            cg, cs, cv, fa, fg, fs, fv, fmask
                        ) = _extract_jepa_clips(
                            tape_grids,
                            tape_scalars,
                            tape_ep_ids,
                            r_actions,
                            jepa_t_pool[j_sel],
                            jepa_e_pool[j_sel],
                            prefix_len,
                            k_ctx,
                            jepa_h,
                        )
                        jepa_loss, j_metrics = model.compute_jepa_loss(
                            ctx_grids=torch.from_numpy(cg).to(device),
                            ctx_scalars=torch.from_numpy(cs).to(device),
                            ctx_valid=torch.from_numpy(cv).to(device),
                            future_actions=torch.from_numpy(fa).to(device),
                            target_grids=torch.from_numpy(fg).to(device),
                            target_scalars=torch.from_numpy(fs).to(device),
                            target_valid=torch.from_numpy(fv).to(device),
                            future_step_mask=torch.from_numpy(fmask).to(device),
                        )
                        total_loss = total_loss + jepa_lambda * jepa_loss
                        for mk, mv in j_metrics.items():
                            jepa_metrics_accum[mk].append(mv)

                    optimizer.zero_grad(set_to_none=True)
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], max_grad_norm
                    )
                    optimizer.step()

                    if is_jepa:
                        last_tau = model.update_target_encoder(progress)

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(v_loss.item()))
                    ent_vals.append(float(ent_loss.item()))

            # 3. Curriculum advancement check
            advanced_stage = curriculum.maybe_advance(rollout_steps=rollout_steps, num_envs=num_envs)
            if advanced_stage is not None:
                print(
                    f"[{agent_type.upper()} | seed={seed}] Update {update}: "
                    f"Advancing curriculum -> {advanced_stage.name} "
                    f"({advanced_stage.maze_size}x{advanced_stage.maze_size}, "
                    f"{advanced_stage.num_enemies} enemies)"
                )
                obs_g, obs_s = vec_env.update_config(**advanced_stage.to_env_kwargs())
                history_buf.reset_all()
                history_buf.push(obs_g, obs_s)
                prefix_grids.fill(0.0)
                prefix_scalars.fill(0.0)
                prefix_ep_ids.fill(-1)
                cur_ep_ids = np.arange(next_ep_id, next_ep_id + num_envs, dtype=np.int64)
                next_ep_id += num_envs
                recent_wins.clear()
                recent_deaths.clear()
                recent_timeouts.clear()
                recent_returns.clear()

            # Compute per-update latent effective rank & std diagnostics on a small sample from latest rollout
            with torch.no_grad():
                model.eval()
                diag_n = min(64, num_chunks)
                diag_g = torch.from_numpy(all_c_grids[:diag_n]).to(device)
                diag_s = torch.from_numpy(all_c_scalars[:diag_n]).to(device)
                diag_v = torch.from_numpy(all_c_eps[:diag_n] == all_c_eps[:diag_n, -1:]).to(device)
                z_diag = model.get_latent(diag_g, diag_s, valid_steps=diag_v)
                latent_eff_rank = _compute_effective_rank(z_diag)
                if not is_jepa:
                    d_std = z_diag.std(dim=0, unbiased=False)
                    jepa_metrics_accum["latent_std_mean"].append(float(d_std.mean().item()))
                    jepa_metrics_accum["latent_std_min"].append(float(d_std.min().item()))
                    jepa_metrics_accum["latent_std_max"].append(float(d_std.max().item()))

            # 4. Periodic held-out evaluation on the target environment (isolate RNG so eval doesn't disturb training RNG!)
            if update == 1 or (update % eval_interval == 0) or update == num_updates:
                py_rng = random.getstate()
                np_rng = np.random.get_state()
                th_rng = torch.get_rng_state()
                cu_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                last_eval = quick_eval_agent(
                    model=model,
                    env_cfg=full_env_cfg,
                    num_episodes=eval_episodes,
                    seed_offset=900_000,
                    device=device,
                )
                random.setstate(py_rng)
                np.random.set_state(np_rng)
                torch.set_rng_state(th_rng)
                if cu_rng is not None:
                    torch.cuda.set_rng_state_all(cu_rng)
                if last_eval["eval_success_rate"] >= best_eval_sr:
                    best_eval_sr = last_eval["eval_success_rate"]
                    _save_ckpt("best.pt", update, include_resume_state=False)

            if update == 6 and num_updates > 6 and not checkpoint_updates:
                _save_ckpt("ckpt_49k.pt", update, include_resume_state=False)
            if update in checkpoint_updates:
                _save_ckpt(f"ckpt_upd{update}.pt", update, include_resume_state=False)

            if save_latest_every_update or (update % ckpt_interval == 0) or update == num_updates:
                _save_ckpt("latest.pt", update, include_resume_state=True)

            # 5. Logging (TensorBoard + CSV + stdout)
            wall_time = start_wall_offset + (time.perf_counter() - t0)
            fps = global_step / max(1e-6, wall_time)
            train_sr = float(np.mean(recent_wins)) if recent_wins else 0.0
            train_dr = float(np.mean(recent_deaths)) if recent_deaths else 0.0
            train_tr = float(np.mean(recent_timeouts)) if recent_timeouts else 0.0
            train_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
            train_steps = float(np.mean(recent_steps)) if recent_steps else 0.0
            train_kills = float(np.mean(recent_kills)) if recent_kills else 0.0
            train_guns = float(np.mean(recent_guns)) if recent_guns else 0.0
            train_shoot_freq = float(np.mean(r_actions == ACTION_SHOOT))

            row: Dict[str, Any] = {
                "update": update,
                "global_step": global_step,
                "wall_time_sec": round(wall_time, 3),
                "fps": round(fps, 1),
                "stage_idx": curriculum.stage_idx,
                "stage_name": curriculum.current_stage.name,
                "lr": cur_lr,
                "train_success_rate": train_sr,
                "train_death_rate": train_dr,
                "train_timeout_rate": train_tr,
                "train_mean_return": train_ret,
                "train_mean_steps": train_steps,
                "train_mean_kills": train_kills,
                "train_mean_guns": train_guns,
                "train_shoot_freq": train_shoot_freq,
                "policy_loss": float(np.mean(pg_losses)),
                "value_loss": float(np.mean(vf_losses)),
                "entropy": float(np.mean(ent_vals)),
                "jepa_loss": float(np.mean(jepa_metrics_accum["jepa_loss"])) if jepa_metrics_accum["jepa_loss"] else float("nan"),
                "jepa_temp_loss": float(np.mean(jepa_metrics_accum["jepa_temp_loss"])) if jepa_metrics_accum["jepa_temp_loss"] else float("nan"),
                "jepa_spatial_loss": float(np.mean(jepa_metrics_accum["jepa_spatial_loss"])) if jepa_metrics_accum["jepa_spatial_loss"] else float("nan"),
                "jepa_var_loss": float(np.mean(jepa_metrics_accum["jepa_var_loss"])) if jepa_metrics_accum["jepa_var_loss"] else float("nan"),
                "latent_std_mean": float(np.mean(jepa_metrics_accum["latent_std_mean"])) if jepa_metrics_accum["latent_std_mean"] else float("nan"),
                "latent_std_min": float(np.mean(jepa_metrics_accum["latent_std_min"])) if jepa_metrics_accum["latent_std_min"] else float("nan"),
                "latent_std_max": float(np.mean(jepa_metrics_accum["latent_std_max"])) if jepa_metrics_accum["latent_std_max"] else float("nan"),
                "latent_effective_rank": latent_eff_rank,
                "ema_tau": last_tau,
                "trainable_params": pcounts["trainable"],
                **last_eval,
            }
            csv_writer.writerow(row)
            csv_file.flush()

            writer.add_scalar("train/success_rate", train_sr, global_step)
            writer.add_scalar("train/mean_return", train_ret, global_step)
            writer.add_scalar("train/policy_loss", row["policy_loss"], global_step)
            writer.add_scalar("train/value_loss", row["value_loss"], global_step)
            writer.add_scalar("train/entropy", row["entropy"], global_step)
            writer.add_scalar("train/stage_idx", curriculum.stage_idx, global_step)
            writer.add_scalar("perf/fps", fps, global_step)
            if not math.isnan(last_eval["eval_success_rate"]):
                writer.add_scalar("eval/success_rate", last_eval["eval_success_rate"], global_step)
                writer.add_scalar("eval/mean_return", last_eval["eval_mean_return"], global_step)
            if is_jepa and jepa_metrics_accum["jepa_loss"]:
                writer.add_scalar("jepa/total_loss", row["jepa_loss"], global_step)
                writer.add_scalar("jepa/temp_loss", row["jepa_temp_loss"], global_step)
                writer.add_scalar("jepa/spatial_loss", row["jepa_spatial_loss"], global_step)
                writer.add_scalar("jepa/latent_std_mean", row["latent_std_mean"], global_step)
                writer.add_scalar("jepa/latent_std_min", row["latent_std_min"], global_step)

            if update == 1 or update % max(1, int(ppo_cfg.get("log_interval_updates", 1))) == 0 or update == num_updates:
                jepa_str = (
                    f" | jepa={row['jepa_loss']:.3f} std=[{row['latent_std_min']:.2f},{row['latent_std_mean']:.2f}]"
                    if is_jepa and not math.isnan(row["jepa_loss"])
                    else ""
                )
                print(
                    f"upd {update:3d}/{num_updates} | step {global_step:7d} | {wall_time:5.1f}s ({fps:5.0f} sps) | "
                    f"st={curriculum.stage_idx} | tr_sr={train_sr:.2f} ret={train_ret:+.2f} | "
                    f"ev_sr={last_eval['eval_success_rate']:.2f} ev_ret={last_eval['eval_mean_return']:+.2f}{jepa_str}",
                    flush=True,
                )
    finally:
        csv_file.close()
        writer.close()

    return out_dir / "latest.pt"
