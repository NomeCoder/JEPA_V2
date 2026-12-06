"""Sanity-check baselines: Random agent and omniscient full-map scripted BFS agent."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from src.env.game_env import (
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_SHOOT,
    ACTION_STAY,
    ACTION_UP,
    MOVE_DELTAS,
    MazeSurvivalEnv,
)
from src.env.maze import FLOOR, WALL, bfs_distances, bfs_shortest_path


class RandomAgent:
    """Uniform random policy over the 6 discrete actions."""

    name: str = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def select_action(self, env: MazeSurvivalEnv) -> int:
        return int(self.rng.integers(0, 6))


class ScriptedBFSAgent:
    """Upper-bound reference agent with full-map visibility (no learning).

    Strategy:
    - If an enemy is directly in line of sight within bullet_range and agent has ammo:
      turn to face the enemy and shoot.
    - Otherwise navigate along the shortest path to the exit while avoiding enemy danger tiles.
    - If an enemy blocks the path and agent has 0 ammo, route to the nearest uncollected gun
      or retreat away from the enemy.
    """

    name: str = "bfs_oracle"

    def reset(self) -> None:
        pass

    @staticmethod
    def _enemy_in_los(env: MazeSurvivalEnv) -> Optional[int]:
        """If a living enemy is along a cardinal ray within bullet_range (unblocked), return direction."""
        ar, ac = env.agent_pos
        h, w = env.grid.shape
        living = {e.pos for e in env.enemies if e.alive}
        if not living:
            return None
        for d_idx, (dr, dc) in enumerate(MOVE_DELTAS):
            r, c = ar, ac
            for _ in range(env.cfg.bullet_range):
                r += dr
                c += dc
                if not (0 <= r < h and 0 <= c < w) or env.grid[r, c] == WALL:
                    break
                if (r, c) in living:
                    return d_idx
        return None

    @staticmethod
    def _dir_to(src: Tuple[int, int], dst: Tuple[int, int]) -> int:
        dr, dc = dst[0] - src[0], dst[1] - src[1]
        if dr == -1 and dc == 0:
            return ACTION_UP
        if dr == 1 and dc == 0:
            return ACTION_DOWN
        if dr == 0 and dc == -1:
            return ACTION_LEFT
        if dr == 0 and dc == 1:
            return ACTION_RIGHT
        return ACTION_STAY

    def select_action(self, env: MazeSurvivalEnv) -> int:
        ar, ac = env.agent_pos
        h, w = env.grid.shape
        living_enemies = [e.pos for e in env.enemies if e.alive]

        # 1. If we have ammo and a living enemy is in line of sight, aim and shoot
        if env.ammo > 0:
            los_dir = self._enemy_in_los(env)
            if los_dir is not None:
                if env.facing == los_dir:
                    return ACTION_SHOOT
                # Turn toward enemy without stepping onto an enemy tile
                dr, dc = MOVE_DELTAS[los_dir]
                nr, nc = ar + dr, ac + dc
                if (nr, nc) not in living_enemies:
                    # Wait: moving toward enemy when distance > 1 turns and closes 1 tile;
                    # only move if safe (distance to any enemy from (nr, nc) >= 2)
                    min_d = min(abs(nr - er) + abs(nc - ec) for er, ec in living_enemies)
                    if min_d >= 2 or env.grid[nr, nc] == WALL:
                        return los_dir

        # 2. Compute safe grid marking living enemy positions and their immediate neighbors as blocked
        enemy_dist = bfs_distances(env.grid, living_enemies) if living_enemies else np.full((h, w), 999, dtype=np.int32)
        safe_grid = env.grid.copy()
        for er, ec in living_enemies:
            safe_grid[er, ec] = WALL
            for dr, dc in MOVE_DELTAS:
                nr, nc = er + dr, ec + dc
                if 0 <= nr < h and 0 <= nc < w and (nr, nc) != env.agent_pos and (nr, nc) != env.exit_pos:
                    safe_grid[nr, nc] = WALL

        # Try shortest safe path to exit
        path = bfs_shortest_path(safe_grid, env.agent_pos, env.exit_pos)
        if len(path) >= 2:
            return self._dir_to(env.agent_pos, path[1])

        # Relax: avoid only exact enemy tiles
        semi_safe = env.grid.copy()
        for er, ec in living_enemies:
            semi_safe[er, ec] = WALL
        path = bfs_shortest_path(semi_safe, env.agent_pos, env.exit_pos)
        if len(path) >= 2:
            nxt = path[1]
            # Only step there if not walking into an enemy's immediate attack unless it's the exit
            if nxt == env.exit_pos or enemy_dist[nxt] >= 2:
                return self._dir_to(env.agent_pos, nxt)

        # If cornered and have uncollected guns, try heading to a safe neighbor maximizing distance from enemies
        best_act = ACTION_STAY
        best_score = -1e9
        exit_dist = env._exit_dist_map
        for d_idx, (dr, dc) in enumerate(MOVE_DELTAS):
            nr, nc = ar + dr, ac + dc
            if 0 <= nr < h and 0 <= nc < w and env.grid[nr, nc] == FLOOR:
                if (nr, nc) in living_enemies:
                    continue
                ed = int(enemy_dist[nr, nc]) if living_enemies else 20
                gd = int(exit_dist[nr, nc])
                score = min(ed, 4) * 5.0 - gd * 0.5
                if score > best_score:
                    best_score = score
                    best_act = d_idx
        return best_act
