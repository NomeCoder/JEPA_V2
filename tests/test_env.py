"""Unit tests for the 2D Maze Survival environment and mechanics."""

from __future__ import annotations

import numpy as np
import pytest

from src.env.enemies import Enemy
from src.env.game_env import (
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_SHOOT,
    ACTION_STAY,
    ACTION_UP,
    EnvConfig,
    MazeSurvivalEnv,
    SharedMazeEnv,
)
from src.env.maze import FLOOR, WALL, bfs_distances, bfs_shortest_path, generate_maze
from src.env.vec_env import VecMazeEnv


def test_maze_always_solvable_and_has_loops() -> None:
    """Every generated maze across sizes and seeds must connect start to exit."""
    for size in (11, 21, 31):
        for seed in range(25):
            rng = np.random.default_rng(seed)
            grid = generate_maze(size=size, loop_wall_removal_prob=0.10, rng=rng)
            assert grid.shape == (size, size)
            # Outer border is solid walls
            assert np.all(grid[0, :] == WALL)
            assert np.all(grid[-1, :] == WALL)
            assert np.all(grid[:, 0] == WALL)
            assert np.all(grid[:, -1] == WALL)

            start = (1, 1)
            exit_pos = (size - 2, size - 2)
            assert grid[start] == FLOOR
            assert grid[exit_pos] == FLOOR
            path = bfs_shortest_path(grid, start, exit_pos)
            assert len(path) >= (size - 2) * 2 - 1

    # Check that loop_wall_removal_prob=0.10 creates extra open tiles vs pure tree
    tree_grid = generate_maze(size=21, loop_wall_removal_prob=0.0, rng=np.random.default_rng(42))
    loop_grid = generate_maze(size=21, loop_wall_removal_prob=0.10, rng=np.random.default_rng(42))
    assert int(np.sum(loop_grid == FLOOR)) > int(np.sum(tree_grid == FLOOR))


def test_guns_reachable_and_hidden_outside_radius_2() -> None:
    """Guns must be reachable from start and hidden in obs when Manhattan dist > 2."""
    cfg = EnvConfig(maze_size=21, num_enemies=0, num_guns=2, gun_visible_radius=2)
    env = MazeSurvivalEnv(cfg)

    for seed in range(30):
        env.reset(seed=seed)
        assert len(env.guns) == 2
        assert env.guns[0] != env.guns[1]
        dists = bfs_distances(env.grid, [env.start_pos])
        for gpos in env.guns:
            assert dists[gpos] > 0, f"Gun at {gpos} is unreachable!"

    # Test visibility radius explicitly on a controlled open interior
    env.reset(seed=7)
    env.grid[1:-1, 1:-1] = FLOOR
    env.agent_pos = (10, 10)
    env.guns = [(10, 13), (10, 12)]  # dist 3 (hidden) and dist 2 (visible)
    env.guns_collected = [False, False]

    obs = env._get_obs()
    gun_ch = obs["grid"][3]
    half = cfg.obs_window // 2
    # (10, 13) -> dr=0, dc=+3 (dist 3 -> hidden)
    assert gun_ch[half + 0, half + 3] == 0.0
    # (10, 12) -> dr=0, dc=+2 (dist 2 -> visible)
    assert gun_ch[half + 0, half + 2] == 1.0

    # Diagonal (11, 11) -> dist 2 (visible), (12, 11) -> dist 3 (hidden)
    env.guns = [(11, 11), (12, 11)]
    env.guns_collected = [False, False]
    obs = env._get_obs()
    gun_ch = obs["grid"][3]
    assert gun_ch[half + 1, half + 1] == 1.0
    assert gun_ch[half + 2, half + 1] == 0.0


def test_death_on_collision() -> None:
    """Agent dies when ending a step on the same tile as a living enemy."""
    cfg = EnvConfig(maze_size=11, num_enemies=1, num_guns=0, enemy_speed=0.0)
    env = MazeSurvivalEnv(cfg)
    env.reset(seed=1)
    env.grid[1:-1, 1:-1] = FLOOR
    env.agent_pos = (5, 5)
    env.enemies = [Enemy(row=5, col=6, alive=True)]

    _, rew, term, trunc, info = env.step(ACTION_RIGHT)
    assert term is True
    assert trunc is False
    assert info["outcome"] == "death"
    assert info["death_cause"] == "collision"
    assert info["alive"] is False
    assert pytest.approx(rew) == cfg.rewards.step + cfg.rewards.death


def test_death_on_swap() -> None:
    """Agent dies with cause='swap' if it swaps tiles with an enemy on the same step."""
    cfg = EnvConfig(maze_size=11, num_enemies=1, num_guns=0, enemy_speed=1.0, enemy_detection_range=8)
    env = MazeSurvivalEnv(cfg)
    env.reset(seed=2)
    # Build a 1-tile-wide corridor along row 5 so enemy MUST move LEFT toward old_agent_pos (5,4)
    env.grid[:, :] = WALL
    for c in range(1, 10):
        env.grid[5, c] = FLOOR
    env.start_pos = (5, 1)
    env.exit_pos = (5, 9)
    env.agent_pos = (5, 4)
    env.enemies = [Enemy(row=5, col=5, alive=True)]

    # Agent moves (5,4) -> (5,5) while enemy simultaneously moves (5,5) -> (5,4)
    _, rew, term, trunc, info = env.step(ACTION_RIGHT)
    assert term is True
    assert trunc is False
    assert info["outcome"] == "death"
    assert info["death_cause"] == "swap"
    assert env.agent_pos == (5, 5)
    assert env.enemies[0].pos == (5, 4)
    assert pytest.approx(rew) == cfg.rewards.step + cfg.rewards.death


def test_shooting_kills_first_enemy_respects_walls_and_ammo() -> None:
    """Shooting consumes 1 bullet, stops at walls, kills first enemy in line, ignores 0 ammo."""
    cfg = EnvConfig(
        maze_size=15, num_enemies=0, num_guns=2, bullets_per_gun=2, bullet_range=8, enemy_speed=0.0
    )
    env = MazeSurvivalEnv(cfg)
    env.reset(seed=10)
    env.grid[1:-1, 1:-1] = FLOOR

    # 1. Shooting with 0 ammo does nothing
    env.agent_pos = (5, 2)
    env.facing = ACTION_RIGHT
    env.ammo = 0
    env.enemies = [Enemy(row=5, col=5, alive=True)]
    _, rew, term, _, info = env.step(ACTION_SHOOT)
    assert not term
    assert env.ammo == 0
    assert env.enemies[0].alive is True
    assert env.bullet_trace == []
    assert pytest.approx(rew) == cfg.rewards.step

    # 2. Pick up both guns -> shared ammo = 4 bullets, +1 reward each
    env.guns = [(5, 3), (5, 4)]
    env.guns_collected = [False, False]
    env.enemies = []
    _, rew1, _, _, info1 = env.step(ACTION_RIGHT)  # moves to (5, 3)
    assert env.ammo == 2
    assert info1["guns_picked_up"] == 1
    assert pytest.approx(rew1) == cfg.rewards.step + cfg.rewards.gun_pickup

    _, rew2, _, _, info2 = env.step(ACTION_RIGHT)  # moves to (5, 4)
    assert env.ammo == 4
    assert info2["guns_picked_up"] == 2
    assert pytest.approx(rew2) == cfg.rewards.step + cfg.rewards.gun_pickup

    # Stepping back onto already-collected gun does NOT grant extra ammo or reward
    _, rew_revisit, _, _, _ = env.step(ACTION_LEFT)
    assert env.ammo == 4
    assert pytest.approx(rew_revisit) == cfg.rewards.step

    # 3. Line of two enemies -> bullet kills ONLY the first enemy
    env.agent_pos = (5, 2)
    env.facing = ACTION_RIGHT
    env.enemies = [Enemy(row=5, col=5, alive=True), Enemy(row=5, col=7, alive=True)]
    _, rew_kill, _, _, info_k = env.step(ACTION_SHOOT)
    assert env.ammo == 3
    assert env.enemies[0].alive is False
    assert env.enemies[1].alive is True
    assert info_k["enemies_killed"] == 1
    assert pytest.approx(rew_kill) == cfg.rewards.step + cfg.rewards.enemy_kill
    assert (5, 5) in env.bullet_trace
    assert (5, 6) not in env.bullet_trace

    # 4. Wall blocks bullet from hitting enemy behind wall
    env.grid[5, 6] = WALL
    _, rew_wall, _, _, _ = env.step(ACTION_SHOOT)
    assert env.ammo == 2
    assert env.enemies[1].alive is True
    assert pytest.approx(rew_wall) == cfg.rewards.step
    assert (5, 6) not in env.bullet_trace
    assert (5, 7) not in env.bullet_trace

    # 5. Range limit (bullet_range=8)
    env.grid[5, 6] = FLOOR
    env.enemies = [Enemy(row=5, col=12, alive=True)]  # distance 10 > 8
    env.step(ACTION_SHOOT)
    assert env.ammo == 1
    assert env.enemies[0].alive is True


def test_determinism_per_seed() -> None:
    """Identical seeds and action sequences must produce identical states and observations."""
    cfg = EnvConfig(maze_size=21, num_enemies=3, num_guns=2)
    env1 = MazeSurvivalEnv(cfg)
    env2 = MazeSurvivalEnv(cfg)

    obs1, info1 = env1.reset(seed=12345)
    obs2, info2 = env2.reset(seed=12345)
    assert np.array_equal(env1.grid, env2.grid)
    assert env1.guns == env2.guns
    assert [e.pos for e in env1.enemies] == [e.pos for e in env2.enemies]
    assert np.array_equal(obs1["grid"], obs2["grid"])
    assert np.array_equal(obs1["scalars"], obs2["scalars"])

    rng = np.random.default_rng(999)
    for _ in range(80):
        act = int(rng.integers(0, 6))
        o1, r1, t1, tr1, i1 = env1.step(act)
        o2, r2, t2, tr2, i2 = env2.step(act)
        assert r1 == r2
        assert t1 == t2 and tr1 == tr2
        assert np.array_equal(o1["grid"], o2["grid"])
        assert np.array_equal(o1["scalars"], o2["scalars"])
        assert [e.pos for e in env1.enemies] == [e.pos for e in env2.enemies]
        if t1 or tr1:
            break


def test_shared_map_pvp_shooting() -> None:
    """In shared_map mode with allow_pvp_shooting, Agent A can shoot Agent B."""
    cfg = EnvConfig(maze_size=11, num_enemies=0, num_guns=2, shared_map=True, allow_pvp_shooting=True)
    env = SharedMazeEnv(cfg)
    env.reset(seed=42)
    env.grid[1:-1, 1:-1] = FLOOR
    env.agent_pos = [(5, 2), (5, 5)]
    env.facing = [ACTION_RIGHT, ACTION_LEFT]
    env.ammo = [2, 0]

    _, rewards, dones, _, infos = env.step((ACTION_SHOOT, ACTION_STAY))
    assert env.alive[0] is True
    assert env.alive[1] is False
    assert infos[1]["death_cause"] == "shot_by_agent"
    assert dones[1] is True
    assert rewards[0] > 0.0
    assert rewards[1] < 0.0


def test_vec_env_64_parallel() -> None:
    """VecMazeEnv runs 64 parallel environments and supports live curriculum updates."""
    cfg = EnvConfig(maze_size=11, num_enemies=1, num_guns=1, max_steps=30)
    vec = VecMazeEnv(num_envs=64, config=cfg, seed=0)
    grids, scalars = vec.reset()
    assert grids.shape == (64, cfg.obs_channels, 9, 9)
    assert scalars.shape == (64, 12)

    rng = np.random.default_rng(0)
    saw_done = False
    for _ in range(35):
        acts = rng.integers(0, 6, size=64)
        grids, scalars, rews, dones, infos = vec.step(acts)
        assert grids.shape == (64, cfg.obs_channels, 9, 9)
        assert rews.shape == (64,)
        if np.any(dones):
            saw_done = True
    assert saw_done

    # Live curriculum stage update
    grids2, scalars2 = vec.update_config(maze_size=21, num_enemies=3, num_guns=2, max_steps=400)
    assert grids2.shape == (64, cfg.obs_channels, 9, 9)
    assert vec.envs[0].cfg.maze_size == 21
    assert len(vec.envs[0].enemies) == 3
