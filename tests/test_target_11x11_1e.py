"""Unit tests for the 11x11/1e target study: curriculum, Option B obs, resume equivalence, and seed stats."""

from __future__ import annotations

import itertools
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.agents.factory import build_agent
from src.env.game_env import ACTION_DOWN, ACTION_RIGHT, EnvConfig, MazeSurvivalEnv
from src.env.maze import FLOOR
from src.eval.stats import (
    bootstrap_seed_ci,
    bootstrap_seed_diff_ci,
    cliffs_delta,
    exact_permutation_test,
    fisher_exact_collapse,
    holm_correction,
)
from src.train.curriculum import CurriculumManager
from src.train.ppo import train_ppo


def test_target_11x11_1e_config_and_curriculum_transitions() -> None:
    """Verify 3-stage curriculum transitions and that Stage 2 (11x11/1e) is the final stage."""
    cfg = yaml.safe_load(open("configs/target_11x11_1e.yaml", "r", encoding="utf-8"))
    cm = CurriculumManager(cfg)
    assert len(cm.stages) == 3
    assert cm.current_stage.maze_size == 7
    assert cm.current_stage.num_enemies == 0
    assert not cm.is_final_stage

    # Stage 0 requires steps_in_stage >= 200 + 128 = 328 (3 updates of 128), 64 episodes, >= 0.75
    for _ in range(64):
        cm.record_episode(True)
    assert cm.maybe_advance(rollout_steps=128, num_envs=64) is None  # upd 1
    assert cm.maybe_advance(rollout_steps=128, num_envs=64) is None  # upd 2
    st1 = cm.maybe_advance(rollout_steps=128, num_envs=64)           # upd 3 -> advances to Stage 1
    assert st1 is not None and st1.maze_size == 11 and st1.num_enemies == 0 and st1.num_guns == 3

    # Stage 1 requires steps_in_stage >= 400 + 128 = 528 (5 updates of 128), 64 episodes, >= 0.55
    for i in range(64):
        cm.record_episode(i < 40)  # 62.5% >= 55%
    for _ in range(4):
        assert cm.maybe_advance(rollout_steps=128, num_envs=64) is None
    st2 = cm.maybe_advance(rollout_steps=128, num_envs=64)
    assert st2 is not None and st2.maze_size == 11 and st2.num_enemies == 1 and st2.num_guns == 4 and st2.max_steps == 450
    assert cm.is_final_stage

    # Stage 2 must NEVER promote further even with 100% success
    for _ in range(64):
        cm.record_episode(True)
    for _ in range(10):
        assert cm.maybe_advance(rollout_steps=128, num_envs=64) is None
    assert cm.stage_idx == 2


def test_option_b_visited_channel_gun_radius_and_param_counts() -> None:
    """Verify Option B 7th visited channel, gun_visible_radius=4, and exact parameter parity."""
    cfg = yaml.safe_load(open("configs/target_11x11_1e.yaml", "r", encoding="utf-8"))
    env_cfg = EnvConfig.from_dict(cfg["env"])
    assert env_cfg.obs_channels == 7
    assert env_cfg.include_visited_channel is True
    assert env_cfg.enemy_detection_range == 5
    assert env_cfg.gun_visible_radius == 4

    env = MazeSurvivalEnv(env_cfg)
    obs, _ = env.reset(seed=7)
    assert obs["grid"].shape == (7, 9, 9)
    half = env_cfg.obs_window // 2
    # Start tile (center of egocentric window) is visited immediately
    assert obs["grid"][6, half, half] == 1.0

    # Open interior to test visited trail and gun visibility at Manhattan dist 4
    env.grid[1:-1, 1:-1] = FLOOR
    env.enemies = []
    env.agent_pos = (5, 5)
    env.visited[:, :] = False
    env.visited[5, 5] = True
    env.guns = [(5, 9), (1, 9)]  # dist 4 (visible inside 9x9) and dist 8 (out of window / hidden)
    env.guns_collected = [False, False]
    obs0 = env._get_obs()
    assert obs0["grid"][3, half, half + 4] == 1.0  # dist 4 gun visible!

    obs1, _, _, _, _ = env.step(ACTION_RIGHT)  # moves (5,5) -> (5,6)
    assert obs1["grid"][6, half, half] == 1.0      # current tile (5,6) visited
    assert obs1["grid"][6, half, half - 1] == 1.0  # previous tile (5,5) visited
    assert obs1["grid"][6, half, half + 1] == 0.0  # unvisited tile (5,7)

    # Exact parameter counts across all 4 arms
    tf = build_agent(cfg, agent_type="transformer")
    cfg_vr = deepcopy(cfg)
    cfg_vr["agent"]["use_vicreg_aux"] = True
    tf_vr = build_agent(cfg_vr, agent_type="transformer")
    jp = build_agent(cfg, agent_type="jepa")
    cfg_det = deepcopy(cfg)
    cfg_det["agent"]["stop_rl_grad_to_encoder"] = True
    jp_det = build_agent(cfg_det, agent_type="jepa")

    pa = tf.parameter_counts()["trainable"]
    pb = jp.parameter_counts()["trainable"]
    assert pa == 103_991
    assert tf_vr.parameter_counts()["trainable"] == 103_991
    assert pb == 109_992
    assert jp_det.parameter_counts()["trainable"] == 109_992
    assert abs(pb - pa) / max(pa, pb) < 0.10


@pytest.mark.parametrize("agent_type", ["transformer", "jepa"])
def test_resume_from_checkpoint_exact_equivalence(tmp_path: Path, agent_type: str) -> None:
    """An uninterrupted 2-update run and a 1-update + resumed-1-update run must match bit-for-bit."""
    cfg = yaml.safe_load(open("configs/target_11x11_1e.yaml", "r", encoding="utf-8"))
    cfg["ppo"]["num_envs"] = 8
    cfg["ppo"]["rollout_steps"] = 16
    cfg["ppo"]["minibatch_size"] = 64
    cfg["ppo"]["update_epochs"] = 1
    cfg["ppo"]["eval_interval_updates"] = 10
    cfg["ppo"]["eval_episodes"] = 4
    cfg["ppo"]["checkpoint_updates"] = [1, 2]
    cfg["ppo"]["save_latest_every_update"] = True
    cfg["agent"]["context_len"] = 4
    cfg["agent"]["pred_horizon"] = 2
    cfg["agent"]["pred_context_steps"] = 2
    cfg["agent"]["jepa_batch_size"] = 16

    # Uninterrupted 2-update run (256 steps)
    cfg_full = deepcopy(cfg)
    cfg_full["ppo"]["total_timesteps"] = 256
    dir_full = tmp_path / f"{agent_type}_full"
    train_ppo(cfg_full, agent_type=agent_type, seed=42, output_dir=dir_full, device_str="cpu")

    # Split run: 1 update (128 steps), then resume to 2 updates (256 steps)
    cfg_p1 = deepcopy(cfg)
    cfg_p1["ppo"]["total_timesteps"] = 128
    dir_res = tmp_path / f"{agent_type}_resumed"
    ckpt_p1 = train_ppo(cfg_p1, agent_type=agent_type, seed=42, output_dir=dir_res, device_str="cpu")
    assert (dir_res / "ckpt_upd1.pt").exists()

    cfg_p2 = deepcopy(cfg)
    cfg_p2["ppo"]["total_timesteps"] = 256
    train_ppo(cfg_p2, agent_type=agent_type, seed=42, output_dir=dir_res, resume_path=ckpt_p1, device_str="cpu")
    assert (dir_res / "ckpt_upd2.pt").exists()

    # Compare final weights & CSV metrics exactly
    c_full = torch.load(dir_full / "latest.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(dir_res / "latest.pt", map_location="cpu", weights_only=False)
    for k, v_full in c_full["model_state_dict"].items():
        assert torch.allclose(v_full, c_res["model_state_dict"][k], atol=1e-6), f"Weight mismatch on {k}"

    df_full = pd.read_csv(dir_full / "metrics.csv")
    df_res = pd.read_csv(dir_res / "metrics.csv")
    assert len(df_full) == 2 and len(df_res) == 2
    for col in ("policy_loss", "value_loss", "entropy", "train_shoot_freq", "latent_effective_rank"):
        assert np.allclose(df_full[col].values, df_res[col].values, atol=1e-5, equal_nan=True), f"CSV mismatch on {col}"
    if agent_type == "jepa":
        assert np.allclose(df_full["jepa_loss"].values, df_res["jepa_loss"].values, atol=1e-5)


def test_seed_level_statistics_against_brute_force() -> None:
    """Verify exact_permutation_test matches brute-force enumeration and validate Holm/Cliff/Fisher."""
    a = [0.10, 0.15, 0.20, 0.12]
    b = [0.40, 0.35, 0.50, 0.45]

    # Brute-force reference
    pooled = np.array(a + b, dtype=np.float64)
    obs = abs(np.mean(b) - np.mean(a))
    total, extreme = 0, 0
    for comb in itertools.combinations(range(len(pooled)), len(a)):
        mask = np.zeros(len(pooled), dtype=bool)
        mask[list(comb)] = True
        if abs(pooled[~mask].mean() - pooled[mask].mean()) >= obs - 1e-12:
            extreme += 1
        total += 1
    ref_p = extreme / total

    res = exact_permutation_test(a, b)
    assert res["num_permutations"] == total
    assert pytest.approx(res["p_value"], abs=1e-12) == ref_p

    # Also test overlapping samples with ties
    a2 = [0.2, 0.3, 0.4, 0.5, 0.3]
    b2 = [0.3, 0.4, 0.5, 0.6, 0.4]
    pooled2 = np.array(a2 + b2, dtype=np.float64)
    obs2 = abs(np.mean(b2) - np.mean(a2))
    tot2, ext2 = 0, 0
    for comb in itertools.combinations(range(len(pooled2)), len(a2)):
        mask = np.zeros(len(pooled2), dtype=bool)
        mask[list(comb)] = True
        if abs(pooled2[~mask].mean() - pooled2[mask].mean()) >= obs2 - 1e-12:
            ext2 += 1
        tot2 += 1
    res2 = exact_permutation_test(a2, b2)
    assert pytest.approx(res2["p_value"], abs=1e-12) == ext2 / tot2

    # Cliff's delta = +1.0 when all B > all A
    assert pytest.approx(cliffs_delta(a, b)) == 1.0
    assert pytest.approx(cliffs_delta(b, a)) == -1.0

    # Holm-Bonferroni step-down check
    adj = holm_correction([0.04, 0.005, 0.20, 0.02])
    # Sorted: 0.005*4=0.02, 0.02*3=0.06, 0.04*2=0.08, 0.20*1=0.20
    assert np.allclose(adj, [0.08, 0.02, 0.20, 0.06])

    # Bootstrap CIs & Fisher's exact test
    bci = bootstrap_seed_ci(b, n_boot=2000, seed=0)
    assert bci["ci_lo"] < bci["mean"] < bci["ci_hi"]
    bd = bootstrap_seed_diff_ci(a, b, n_boot=2000, seed=0)
    assert bd["ci_lo"] > 0.0
    fe = fisher_exact_collapse(8, 10, 1, 10)
    assert fe["p_value"] < 0.01
