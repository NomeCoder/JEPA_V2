"""Gymnasium-compatible 2D Maze Survival environments (single-agent & shared-map PvP)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env.enemies import Enemy, spawn_enemies, step_enemies
from src.env.maze import FLOOR, WALL, bfs_distances, generate_maze, place_guns

# Discrete action space (6 actions)
ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_SHOOT = 4
ACTION_STAY = 5

ACTION_NAMES = ("UP", "DOWN", "LEFT", "RIGHT", "SHOOT", "STAY")
MOVE_DELTAS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass
class RewardConfig:
    exit: float = 10.0
    death: float = -5.0
    gun_pickup: float = 1.0
    enemy_kill: float = 2.0
    pvp_kill: float = 2.0
    step: float = -0.01
    shaping: bool = False
    shaping_coef: float = 0.5


@dataclass
class EnvConfig:
    maze_size: int = 21
    loop_wall_removal_prob: float = 0.10
    num_enemies: int = 3
    enemy_detection_range: int = 8
    enemy_speed: float = 0.5
    min_enemy_spawn_dist: Optional[int] = None
    num_guns: int = 6
    bullets_per_gun: int = 2
    gun_visible_radius: int = 2
    min_gun_dist_from_start: int = 4
    bullet_range: int = 8
    obs_window: int = 9
    include_bullet_trace: bool = True
    include_visited_channel: bool = False
    max_steps: int = 800
    initial_facing: int = ACTION_RIGHT
    turn_on_wall_bump: bool = True
    shared_map: bool = False
    allow_pvp_shooting: bool = True
    gamma: float = 0.99
    rewards: RewardConfig = field(default_factory=RewardConfig)

    @property
    def obs_channels(self) -> int:
        # wall, floor, enemy, gun, exit [, bullet_trace] [, visited]
        return 5 + int(self.include_bullet_trace) + int(self.include_visited_channel)

    @property
    def scalar_dim(self) -> int:
        # ammo_norm(1) + facing_onehot(4) + prev_action_onehot(6) + steps_rem_norm(1)
        return 12

    @classmethod
    def from_dict(cls, d: Dict[str, Any], gamma: float = 0.99) -> "EnvConfig":
        raw = dict(d)
        rew_dict = raw.pop("rewards", {})
        rewards = RewardConfig(**{k: v for k, v in rew_dict.items() if hasattr(RewardConfig, k)})
        valid = {k: v for k, v in raw.items() if hasattr(cls, k)}
        return cls(rewards=rewards, gamma=gamma, **valid)


def _cast_bullet(
    grid: np.ndarray,
    origin: Tuple[int, int],
    facing: int,
    bullet_range: int,
    enemies: List[Enemy],
    opponent_pos: Optional[Tuple[int, int]] = None,
) -> Tuple[List[Tuple[int, int]], Optional[int], bool]:
    """Cast a hitscan bullet along `facing` up to `bullet_range` tiles.

    Stops at walls, or at the first living enemy (or opponent in PvP mode) hit.

    Returns:
        trace: list of floor tiles traversed by the bullet.
        hit_enemy_idx: index into `enemies` if an enemy was hit, else None.
        hit_opponent: True if `opponent_pos` was hit before any wall/enemy.
    """
    dr, dc = MOVE_DELTAS[facing]
    h, w = grid.shape
    r, c = origin
    trace: List[Tuple[int, int]] = []

    enemy_map: Dict[Tuple[int, int], int] = {
        e.pos: idx for idx, e in enumerate(enemies) if e.alive
    }

    for _ in range(bullet_range):
        r += dr
        c += dc
        if not (0 <= r < h and 0 <= c < w) or grid[r, c] == WALL:
            break
        trace.append((r, c))
        if opponent_pos is not None and (r, c) == opponent_pos:
            return trace, None, True
        if (r, c) in enemy_map:
            return trace, enemy_map[(r, c)], False

    return trace, None, False


def _build_egocentric_obs(
    grid: np.ndarray,
    agent_pos: Tuple[int, int],
    exit_pos: Tuple[int, int],
    enemies: List[Enemy],
    guns: List[Tuple[int, int]],
    guns_collected: List[bool],
    bullet_trace: List[Tuple[int, int]],
    ammo: int,
    facing: int,
    prev_action: int,
    step_count: int,
    cfg: EnvConfig,
    other_agent_pos: Optional[Tuple[int, int]] = None,
    visited: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Construct partial-observability egocentric (C, 9, 9) grid + (12,) scalars."""
    win = cfg.obs_window
    half = win // 2
    c_dim = cfg.obs_channels
    obs_grid = np.zeros((c_dim, win, win), dtype=np.float32)

    h, w = grid.shape
    ar, ac = agent_pos

    # Default out-of-bounds to wall=1
    obs_grid[0, :, :] = 1.0

    # Valid slice intersection between local window and maze grid
    r0 = max(0, ar - half)
    r1 = min(h, ar + half + 1)
    c0 = max(0, ac - half)
    c1 = min(w, ac + half + 1)

    wr0 = r0 - (ar - half)
    wr1 = wr0 + (r1 - r0)
    wc0 = c0 - (ac - half)
    wc1 = wc0 + (c1 - c0)

    sub = grid[r0:r1, c0:c1]
    obs_grid[0, wr0:wr1, wc0:wc1] = (sub == WALL).astype(np.float32)
    obs_grid[1, wr0:wr1, wc0:wc1] = (sub == FLOOR).astype(np.float32)

    # Channel 2: living enemies (plus opponent agent in shared_map mode if visible)
    for e in enemies:
        if e.alive:
            dr = e.row - ar
            dc = e.col - ac
            if -half <= dr <= half and -half <= dc <= half:
                obs_grid[2, dr + half, dc + half] = 1.0
    if other_agent_pos is not None:
        dr = other_agent_pos[0] - ar
        dc = other_agent_pos[1] - ac
        if -half <= dr <= half and -half <= dc <= half:
            obs_grid[2, dr + half, dc + half] = 1.0

    # Channel 3: uncollected guns ONLY within radius cfg.gun_visible_radius (|dr|+|dc| <= R)
    rad = cfg.gun_visible_radius
    for (gr, gc), collected in zip(guns, guns_collected):
        if not collected:
            dr = gr - ar
            dc = gc - ac
            if abs(dr) + abs(dc) <= rad and -half <= dr <= half and -half <= dc <= half:
                obs_grid[3, dr + half, dc + half] = 1.0

    # Channel 4: exit
    er = exit_pos[0] - ar
    ec = exit_pos[1] - ac
    if -half <= er <= half and -half <= ec <= half:
        obs_grid[4, er + half, ec + half] = 1.0

    # Channel 5 (optional): bullet trace from previous step
    if cfg.include_bullet_trace and bullet_trace:
        for br, bc in bullet_trace:
            dr = br - ar
            dc = bc - ac
            if -half <= dr <= half and -half <= dc <= half:
                obs_grid[5, dr + half, dc + half] = 1.0

    # Optional final channel: tiles visited by the agent in the current episode
    if cfg.include_visited_channel and visited is not None:
        vis_ch = 5 + int(cfg.include_bullet_trace)
        obs_grid[vis_ch, wr0:wr1, wc0:wc1] = visited[r0:r1, c0:c1].astype(np.float32)

    # Scalars (12 floats): ammo_norm(1), facing_oh(4), prev_action_oh(6), steps_rem_norm(1)
    scalars = np.zeros(cfg.scalar_dim, dtype=np.float32)
    max_ammo = max(1, cfg.num_guns * cfg.bullets_per_gun)
    scalars[0] = float(ammo) / float(max_ammo)
    scalars[1 + facing] = 1.0
    if 0 <= prev_action < 6:
        scalars[5 + prev_action] = 1.0
    scalars[11] = max(0.0, float(cfg.max_steps - step_count) / float(max(1, cfg.max_steps)))

    return {"grid": obs_grid, "scalars": scalars}


class MazeSurvivalEnv(gym.Env):
    """Single-agent partially observable 2D Maze Survival Gymnasium environment."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, config: Optional[EnvConfig] = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else EnvConfig()

        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.cfg.obs_channels, self.cfg.obs_window, self.cfg.obs_window),
                    dtype=np.float32,
                ),
                "scalars": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.cfg.scalar_dim,),
                    dtype=np.float32,
                ),
            }
        )

        # Episode state (initialized in reset)
        self.episode_seed: int = 0
        self.grid: np.ndarray = np.ones((self.cfg.maze_size, self.cfg.maze_size), dtype=np.uint8)
        self.start_pos: Tuple[int, int] = (1, 1)
        self.exit_pos: Tuple[int, int] = (self.cfg.maze_size - 2, self.cfg.maze_size - 2)
        self.agent_pos: Tuple[int, int] = (1, 1)
        self.facing: int = self.cfg.initial_facing
        self.prev_action: int = -1
        self.ammo: int = 0
        self.guns: List[Tuple[int, int]] = []
        self.guns_collected: List[bool] = []
        self.enemies: List[Enemy] = []
        self.bullet_trace: List[Tuple[int, int]] = []
        self.step_count: int = 0
        self.episode_return: float = 0.0
        self.enemies_killed: int = 0
        self.guns_picked_up: int = 0
        self.alive: bool = True
        self.won: bool = False
        self.outcome: str = "in_progress"
        self.death_cause: Optional[str] = None
        self._enemy_rng: np.random.Generator = np.random.default_rng(0)
        self._exit_dist_map: np.ndarray = np.zeros((1, 1), dtype=np.int32)
        self._max_exit_dist: float = 1.0
        self.visited: np.ndarray = np.zeros((self.cfg.maze_size, self.cfg.maze_size), dtype=np.bool_)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 2**31 - 1))
        self.episode_seed = int(seed)

        # Deterministic split RNGs: layout generation vs runtime enemy AI
        ss = np.random.SeedSequence(self.episode_seed)
        layout_ss, enemy_ss = ss.spawn(2)
        layout_rng = np.random.default_rng(layout_ss)
        self._enemy_rng = np.random.default_rng(enemy_ss)

        size = self.cfg.maze_size
        self.grid = generate_maze(
            size=size,
            loop_wall_removal_prob=self.cfg.loop_wall_removal_prob,
            rng=layout_rng,
        )
        self.start_pos = (1, 1)
        self.exit_pos = (size - 2, size - 2)

        self.guns = place_guns(
            grid=self.grid,
            start=self.start_pos,
            exit_pos=self.exit_pos,
            num_guns=self.cfg.num_guns,
            min_dist_from_start=self.cfg.min_gun_dist_from_start,
            rng=layout_rng,
        )
        self.guns_collected = [False] * len(self.guns)

        self.enemies = spawn_enemies(
            grid=self.grid,
            start=self.start_pos,
            exit_pos=self.exit_pos,
            num_enemies=self.cfg.num_enemies,
            min_spawn_dist=self.cfg.min_enemy_spawn_dist,
            rng=layout_rng,
        )

        self._exit_dist_map = bfs_distances(self.grid, [self.exit_pos])
        max_d = int(np.max(self._exit_dist_map))
        self._max_exit_dist = float(max(1, max_d))

        self.agent_pos = self.start_pos
        self.visited = np.zeros((size, size), dtype=np.bool_)
        self.visited[self.agent_pos] = True
        self.facing = self.cfg.initial_facing
        self.prev_action = -1
        self.ammo = 0
        self.bullet_trace = []
        self.step_count = 0
        self.episode_return = 0.0
        self.enemies_killed = 0
        self.guns_picked_up = 0
        self.alive = True
        self.won = False
        self.outcome = "in_progress"
        self.death_cause = None

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def _potential(self, pos: Tuple[int, int]) -> float:
        d = int(self._exit_dist_map[pos[0], pos[1]])
        if d < 0:
            return -1.0
        return -float(d) / self._max_exit_dist

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        action = int(action)
        if not (0 <= action < 6):
            raise ValueError(f"Invalid action {action}, expected 0..5")

        self.step_count += 1
        self.bullet_trace = []
        rew = self.cfg.rewards.step
        old_agent_pos = self.agent_pos
        old_phi = self._potential(old_agent_pos)

        # 1. Agent action
        if action in (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT):
            dr, dc = MOVE_DELTAS[action]
            nr, nc = self.agent_pos[0] + dr, self.agent_pos[1] + dc
            if self.cfg.turn_on_wall_bump:
                self.facing = action
            if 0 <= nr < self.cfg.maze_size and 0 <= nc < self.cfg.maze_size and self.grid[nr, nc] == FLOOR:
                self.agent_pos = (nr, nc)
                self.visited[self.agent_pos] = True
                self.facing = action
        elif action == ACTION_SHOOT:
            if self.ammo > 0:
                self.ammo -= 1
                trace, hit_idx, _ = _cast_bullet(
                    grid=self.grid,
                    origin=self.agent_pos,
                    facing=self.facing,
                    bullet_range=self.cfg.bullet_range,
                    enemies=self.enemies,
                )
                self.bullet_trace = trace
                if hit_idx is not None:
                    self.enemies[hit_idx].alive = False
                    self.enemies_killed += 1
                    rew += self.cfg.rewards.enemy_kill
        elif action == ACTION_STAY:
            pass

        self.prev_action = action

        # 2. Automatic gun pickup
        for i, gpos in enumerate(self.guns):
            if not self.guns_collected[i] and self.agent_pos == gpos:
                self.guns_collected[i] = True
                self.ammo += self.cfg.bullets_per_gun
                self.guns_picked_up += 1
                rew += self.cfg.rewards.gun_pickup

        terminated = False
        truncated = False

        # 3. Check win (reached exit)
        if self.agent_pos == self.exit_pos:
            rew += self.cfg.rewards.exit
            self.won = True
            self.outcome = "win"
            terminated = True

        # 4. Enemy movement (simultaneous turn resolution; enemies target old_agent_pos on move 0)
        if not terminated and self.cfg.enemy_speed > 0.0:
            prev_ticks = math.floor((self.step_count - 1) * self.cfg.enemy_speed + 1e-9)
            cur_ticks = math.floor(self.step_count * self.cfg.enemy_speed + 1e-9)
            n_enemy_steps = cur_ticks - prev_ticks

            for move_idx in range(n_enemy_steps):
                target = old_agent_pos if move_idx == 0 else self.agent_pos
                old_enemy_positions = step_enemies(
                    grid=self.grid,
                    enemies=self.enemies,
                    target_positions=[target],
                    detection_range=self.cfg.enemy_detection_range,
                    rng=self._enemy_rng,
                )
                for e, old_epos in zip(self.enemies, old_enemy_positions):
                    if not e.alive:
                        continue
                    if e.pos == self.agent_pos:
                        rew += self.cfg.rewards.death
                        self.alive = False
                        self.outcome = "death"
                        self.death_cause = "collision"
                        terminated = True
                        break
                    if move_idx == 0 and self.agent_pos == old_epos and e.pos == old_agent_pos:
                        rew += self.cfg.rewards.death
                        self.alive = False
                        self.outcome = "death"
                        self.death_cause = "swap"
                        terminated = True
                        break
                if terminated:
                    break

        # 5. End-of-step same-tile collision check (covers steps where enemies did not move)
        if not terminated:
            for e in self.enemies:
                if e.alive and e.pos == self.agent_pos:
                    rew += self.cfg.rewards.death
                    self.alive = False
                    self.outcome = "death"
                    self.death_cause = "collision"
                    terminated = True
                    break

        # 6. Potential-based reward shaping (off by default)
        if self.cfg.rewards.shaping and not terminated:
            new_phi = self._potential(self.agent_pos)
            rew += self.cfg.rewards.shaping_coef * (self.cfg.gamma * new_phi - old_phi)

        # 7. Timeout check
        if not terminated and self.step_count >= self.cfg.max_steps:
            truncated = True
            self.outcome = "timeout"
            self.death_cause = "timeout"

        self.episode_return += rew
        obs = self._get_obs()
        info = self._get_info()
        return obs, float(rew), terminated, truncated, info

    def _get_obs(self) -> Dict[str, np.ndarray]:
        return _build_egocentric_obs(
            grid=self.grid,
            agent_pos=self.agent_pos,
            exit_pos=self.exit_pos,
            enemies=self.enemies,
            guns=self.guns,
            guns_collected=self.guns_collected,
            bullet_trace=self.bullet_trace,
            ammo=self.ammo,
            facing=self.facing,
            prev_action=self.prev_action,
            step_count=self.step_count,
            cfg=self.cfg,
            visited=self.visited,
        )

    def _get_info(self) -> Dict[str, Any]:
        # Diagnostic info for evaluation & linear probes (never passed into agent obs)
        ar, ac = self.agent_pos
        half = self.cfg.obs_window // 2
        nearest_enemy_rel = (0, 0)
        nearest_dist = 999
        enemy_in_view = False
        for e in self.enemies:
            if not e.alive:
                continue
            dr, dc = e.row - ar, e.col - ac
            d = abs(dr) + abs(dc)
            if -half <= dr <= half and -half <= dc <= half:
                enemy_in_view = True
            if d < nearest_dist:
                nearest_dist = d
                nearest_enemy_rel = (dr, dc)

        return {
            "seed": self.episode_seed,
            "steps": self.step_count,
            "episode_return": self.episode_return,
            "outcome": self.outcome,
            "death_cause": self.death_cause,
            "alive": self.alive,
            "won": self.won,
            "ammo": self.ammo,
            "guns_picked_up": self.guns_picked_up,
            "enemies_killed": self.enemies_killed,
            "enemies_alive": sum(1 for e in self.enemies if e.alive),
            "agent_pos": self.agent_pos,
            "facing": self.facing,
            "enemy_in_view": enemy_in_view,
            "nearest_enemy_rel": nearest_enemy_rel,
            "dist_to_exit": int(self._exit_dist_map[ar, ac]),
        }

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Return a serializable snapshot of the full world state for rendering/replay."""
        return {
            "grid": self.grid.copy(),
            "start_pos": self.start_pos,
            "exit_pos": self.exit_pos,
            "agent_pos": self.agent_pos,
            "facing": self.facing,
            "ammo": self.ammo,
            "guns": list(self.guns),
            "guns_collected": list(self.guns_collected),
            "enemies": [(e.row, e.col, e.alive) for e in self.enemies],
            "bullet_trace": list(self.bullet_trace),
            "step_count": self.step_count,
            "max_steps": self.cfg.max_steps,
            "episode_return": self.episode_return,
            "guns_picked_up": self.guns_picked_up,
            "enemies_killed": self.enemies_killed,
            "alive": self.alive,
            "won": self.won,
            "outcome": self.outcome,
            "death_cause": self.death_cause,
            "obs_window": self.cfg.obs_window,
            "gun_visible_radius": self.cfg.gun_visible_radius,
            "seed": self.episode_seed,
        }


class SharedMazeEnv:
    """Optional `--shared_map` arena where Agent A and Agent B share one maze.

    Enemies hunt the nearest living agent. When `cfg.allow_pvp_shooting` is True,
    bullets fired by one agent can eliminate the other agent to stop them winning.
    """

    def __init__(self, config: Optional[EnvConfig] = None) -> None:
        self.cfg = config if config is not None else EnvConfig(shared_map=True)
        self.episode_seed: int = 0
        self.grid: np.ndarray = np.ones((self.cfg.maze_size, self.cfg.maze_size), dtype=np.uint8)
        self.start_pos: Tuple[int, int] = (1, 1)
        self.exit_pos: Tuple[int, int] = (self.cfg.maze_size - 2, self.cfg.maze_size - 2)
        self.guns: List[Tuple[int, int]] = []
        self.guns_collected: List[bool] = []
        self.enemies: List[Enemy] = []
        self.step_count: int = 0
        self._enemy_rng: np.random.Generator = np.random.default_rng(0)

        # Two agents: index 0 (Agent A), index 1 (Agent B)
        self.agent_pos: List[Tuple[int, int]] = [(1, 1), (1, 1)]
        self.facing: List[int] = [self.cfg.initial_facing, self.cfg.initial_facing]
        self.prev_action: List[int] = [-1, -1]
        self.ammo: List[int] = [0, 0]
        self.alive: List[bool] = [True, True]
        self.won: List[bool] = [False, False]
        self.outcome: List[str] = ["in_progress", "in_progress"]
        self.death_cause: List[Optional[str]] = [None, None]
        self.guns_picked_up: List[int] = [0, 0]
        self.enemies_killed: List[int] = [0, 0]
        self.episode_return: List[float] = [0.0, 0.0]
        self.bullet_traces: List[List[Tuple[int, int]]] = [[], []]

    def reset(self, seed: Optional[int] = None) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, Any]]]:
        self.episode_seed = int(seed if seed is not None else np.random.randint(0, 2**31 - 1))
        ss = np.random.SeedSequence(self.episode_seed)
        layout_ss, enemy_ss = ss.spawn(2)
        layout_rng = np.random.default_rng(layout_ss)
        self._enemy_rng = np.random.default_rng(enemy_ss)

        size = self.cfg.maze_size
        self.grid = generate_maze(size=size, loop_wall_removal_prob=self.cfg.loop_wall_removal_prob, rng=layout_rng)
        self.start_pos = (1, 1)
        self.exit_pos = (size - 2, size - 2)
        self.guns = place_guns(
            self.grid, self.start_pos, self.exit_pos,
            self.cfg.num_guns, self.cfg.min_gun_dist_from_start, layout_rng,
        )
        self.guns_collected = [False] * len(self.guns)
        self.enemies = spawn_enemies(
            self.grid, self.start_pos, self.exit_pos,
            self.cfg.num_enemies, self.cfg.min_enemy_spawn_dist, layout_rng,
        )
        self.step_count = 0
        self.agent_pos = [self.start_pos, self.start_pos]
        self.facing = [self.cfg.initial_facing, self.cfg.initial_facing]
        self.prev_action = [-1, -1]
        self.ammo = [0, 0]
        self.alive = [True, True]
        self.won = [False, False]
        self.outcome = ["in_progress", "in_progress"]
        self.death_cause = [None, None]
        self.guns_picked_up = [0, 0]
        self.enemies_killed = [0, 0]
        self.episode_return = [0.0, 0.0]
        self.bullet_traces = [[], []]
        return self._get_obs(), self._get_infos()

    def step(
        self, actions: Tuple[int, int]
    ) -> Tuple[List[Dict[str, np.ndarray]], List[float], List[bool], bool, List[Dict[str, Any]]]:
        self.step_count += 1
        self.bullet_traces = [[], []]
        rewards = [0.0, 0.0]
        old_pos = list(self.agent_pos)

        # Resolve movement & shooting for active agents
        active = [self.alive[i] and not self.won[i] for i in range(2)]
        for i in range(2):
            if not active[i]:
                continue
            act = int(actions[i])
            rewards[i] += self.cfg.rewards.step
            if act in (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT):
                dr, dc = MOVE_DELTAS[act]
                nr, nc = self.agent_pos[i][0] + dr, self.agent_pos[i][1] + dc
                if self.cfg.turn_on_wall_bump:
                    self.facing[i] = act
                if 0 <= nr < self.cfg.maze_size and 0 <= nc < self.cfg.maze_size and self.grid[nr, nc] == FLOOR:
                    self.agent_pos[i] = (nr, nc)
                    self.facing[i] = act
            self.prev_action[i] = act

        # Resolve shooting after moves (so PvP targeting uses current positions)
        for i in range(2):
            if not active[i] or int(actions[i]) != ACTION_SHOOT:
                continue
            if self.ammo[i] > 0:
                self.ammo[i] -= 1
                other = 1 - i
                opp_pos = (
                    self.agent_pos[other]
                    if (self.cfg.allow_pvp_shooting and self.alive[other] and not self.won[other])
                    else None
                )
                trace, hit_enemy, hit_opp = _cast_bullet(
                    grid=self.grid,
                    origin=self.agent_pos[i],
                    facing=self.facing[i],
                    bullet_range=self.cfg.bullet_range,
                    enemies=self.enemies,
                    opponent_pos=opp_pos,
                )
                self.bullet_traces[i] = trace
                if hit_opp:
                    self.alive[other] = False
                    self.outcome[other] = "death"
                    self.death_cause[other] = "shot_by_agent"
                    rewards[other] += self.cfg.rewards.death
                    rewards[i] += self.cfg.rewards.pvp_kill
                elif hit_enemy is not None:
                    self.enemies[hit_enemy].alive = False
                    self.enemies_killed[i] += 1
                    rewards[i] += self.cfg.rewards.enemy_kill

        # Gun pickups & exit checks
        for i in range(2):
            if not (self.alive[i] and not self.won[i]):
                continue
            for gi, gpos in enumerate(self.guns):
                if not self.guns_collected[gi] and self.agent_pos[i] == gpos:
                    self.guns_collected[gi] = True
                    self.ammo[i] += self.cfg.bullets_per_gun
                    self.guns_picked_up[i] += 1
                    rewards[i] += self.cfg.rewards.gun_pickup
            if self.agent_pos[i] == self.exit_pos:
                self.won[i] = True
                self.outcome[i] = "win"
                rewards[i] += self.cfg.rewards.exit

        # Pre-enemy collision check
        for i in range(2):
            if not (self.alive[i] and not self.won[i]):
                continue
            for e in self.enemies:
                if e.alive and e.pos == self.agent_pos[i]:
                    self.alive[i] = False
                    self.outcome[i] = "death"
                    self.death_cause[i] = "collision"
                    rewards[i] += self.cfg.rewards.death
                    break

        # Enemy step hunting nearest living non-won agent
        living_targets = [self.agent_pos[i] for i in range(2) if self.alive[i] and not self.won[i]]
        if living_targets and self.cfg.enemy_speed > 0.0:
            prev_ticks = math.floor((self.step_count - 1) * self.cfg.enemy_speed + 1e-9)
            cur_ticks = math.floor(self.step_count * self.cfg.enemy_speed + 1e-9)
            for move_idx in range(cur_ticks - prev_ticks):
                old_epos_list = step_enemies(
                    self.grid, self.enemies, living_targets, self.cfg.enemy_detection_range, self._enemy_rng
                )
                for i in range(2):
                    if not (self.alive[i] and not self.won[i]):
                        continue
                    for e, old_epos in zip(self.enemies, old_epos_list):
                        if not e.alive:
                            continue
                        if e.pos == self.agent_pos[i]:
                            self.alive[i] = False
                            self.outcome[i] = "death"
                            self.death_cause[i] = "collision"
                            rewards[i] += self.cfg.rewards.death
                            break
                        if move_idx == 0 and self.agent_pos[i] == old_epos and e.pos == old_pos[i]:
                            self.alive[i] = False
                            self.outcome[i] = "death"
                            self.death_cause[i] = "swap"
                            rewards[i] += self.cfg.rewards.death
                            break

        truncated = self.step_count >= self.cfg.max_steps
        for i in range(2):
            self.episode_return[i] += rewards[i]
            if truncated and self.alive[i] and not self.won[i]:
                self.outcome[i] = "timeout"
                self.death_cause[i] = "timeout"

        dones = [(not self.alive[i]) or self.won[i] or truncated for i in range(2)]
        return self._get_obs(), rewards, dones, truncated, self._get_infos()

    def _get_obs(self) -> List[Dict[str, np.ndarray]]:
        obs_list = []
        all_traces = self.bullet_traces[0] + self.bullet_traces[1]
        for i in range(2):
            other = 1 - i
            other_pos = self.agent_pos[other] if (self.alive[other] and not self.won[other]) else None
            obs_list.append(
                _build_egocentric_obs(
                    grid=self.grid,
                    agent_pos=self.agent_pos[i],
                    exit_pos=self.exit_pos,
                    enemies=self.enemies,
                    guns=self.guns,
                    guns_collected=self.guns_collected,
                    bullet_trace=all_traces,
                    ammo=self.ammo[i],
                    facing=self.facing[i],
                    prev_action=self.prev_action[i],
                    step_count=self.step_count,
                    cfg=self.cfg,
                    other_agent_pos=other_pos,
                )
            )
        return obs_list

    def _get_infos(self) -> List[Dict[str, Any]]:
        return [
            {
                "seed": self.episode_seed,
                "steps": self.step_count,
                "episode_return": self.episode_return[i],
                "outcome": self.outcome[i],
                "death_cause": self.death_cause[i],
                "alive": self.alive[i],
                "won": self.won[i],
                "ammo": self.ammo[i],
                "guns_picked_up": self.guns_picked_up[i],
                "enemies_killed": self.enemies_killed[i],
            }
            for i in range(2)
        ]

    def get_state_snapshot(self) -> Dict[str, Any]:
        return {
            "grid": self.grid.copy(),
            "start_pos": self.start_pos,
            "exit_pos": self.exit_pos,
            "agents": [
                {
                    "pos": self.agent_pos[i],
                    "facing": self.facing[i],
                    "ammo": self.ammo[i],
                    "alive": self.alive[i],
                    "won": self.won[i],
                    "outcome": self.outcome[i],
                    "death_cause": self.death_cause[i],
                    "guns_picked_up": self.guns_picked_up[i],
                    "enemies_killed": self.enemies_killed[i],
                    "episode_return": self.episode_return[i],
                    "bullet_trace": list(self.bullet_traces[i]),
                }
                for i in range(2)
            ],
            "guns": list(self.guns),
            "guns_collected": list(self.guns_collected),
            "enemies": [(e.row, e.col, e.alive) for e in self.enemies],
            "step_count": self.step_count,
            "max_steps": self.cfg.max_steps,
            "obs_window": self.cfg.obs_window,
            "gun_visible_radius": self.cfg.gun_visible_radius,
            "seed": self.episode_seed,
        }
