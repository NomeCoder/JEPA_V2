"""Fast vectorized headless environment wrapper for parallel RL training."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.env.game_env import EnvConfig, MazeSurvivalEnv


class VecMazeEnv:
    """Synchronous vectorized MazeSurvivalEnv with auto-reset and live curriculum updates.

    Supports >= 64 parallel headless environments with deterministic per-env seeding.
    """

    def __init__(
        self,
        num_envs: int,
        config: EnvConfig,
        seed: int = 0,
    ) -> None:
        self.num_envs = int(num_envs)
        self.cfg = deepcopy(config)
        self._seed_rng = np.random.default_rng(seed)
        self.envs: List[MazeSurvivalEnv] = [
            MazeSurvivalEnv(deepcopy(self.cfg)) for _ in range(self.num_envs)
        ]
        self.obs_channels = self.cfg.obs_channels
        self.obs_window = self.cfg.obs_window
        self.scalar_dim = self.cfg.scalar_dim

    def _next_seed(self) -> int:
        return int(self._seed_rng.integers(0, 2**31 - 1))

    def update_config(self, **kwargs: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Update environment parameters (e.g., for curriculum stage transition) and reset."""
        for k, v in kwargs.items():
            if hasattr(self.cfg, k):
                setattr(self.cfg, k, v)
        self.envs = [MazeSurvivalEnv(deepcopy(self.cfg)) for _ in range(self.num_envs)]
        return self.reset()

    def reset(self, seeds: Optional[List[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
        grids = np.empty((self.num_envs, self.obs_channels, self.obs_window, self.obs_window), dtype=np.float32)
        scalars = np.empty((self.num_envs, self.scalar_dim), dtype=np.float32)

        for i, env in enumerate(self.envs):
            s = seeds[i] if seeds is not None else self._next_seed()
            obs, _ = env.reset(seed=s)
            grids[i] = obs["grid"]
            scalars[i] = obs["scalars"]

        return grids, scalars

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Step all parallel environments; auto-reset any done env and store terminal info."""
        grids = np.empty((self.num_envs, self.obs_channels, self.obs_window, self.obs_window), dtype=np.float32)
        scalars = np.empty((self.num_envs, self.scalar_dim), dtype=np.float32)
        rewards = np.empty((self.num_envs,), dtype=np.float32)
        dones = np.empty((self.num_envs,), dtype=bool)
        infos: List[Dict[str, Any]] = []

        for i, env in enumerate(self.envs):
            obs, rew, term, trunc, info = env.step(int(actions[i]))
            done = bool(term or trunc)
            rewards[i] = rew
            dones[i] = done

            if done:
                info["terminal_episode"] = True
                info["final_return"] = info["episode_return"]
                info["final_steps"] = info["steps"]
                info["final_outcome"] = info["outcome"]
                info["final_death_cause"] = info["death_cause"]
                info["final_guns_picked_up"] = info["guns_picked_up"]
                info["final_enemies_killed"] = info["enemies_killed"]
                obs, _ = env.reset(seed=self._next_seed())
            else:
                info["terminal_episode"] = False

            grids[i] = obs["grid"]
            scalars[i] = obs["scalars"]
            infos.append(info)

        return grids, scalars, rewards, dones, infos
