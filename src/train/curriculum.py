"""Shared curriculum manager for both Agent A (Transformer) and Agent B (JEPA)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional


@dataclass
class CurriculumStage:
    name: str
    maze_size: int
    num_enemies: int
    num_guns: int
    max_steps: int
    advance_success_threshold: float

    def to_env_kwargs(self) -> Dict[str, Any]:
        return {
            "maze_size": self.maze_size,
            "num_enemies": self.num_enemies,
            "num_guns": self.num_guns,
            "max_steps": self.max_steps,
        }


class CurriculumManager:
    """Advances environment difficulty once rolling episode success rate exceeds threshold."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        ccfg = cfg.get("curriculum", {})
        self.enabled: bool = bool(ccfg.get("enabled", False))
        self.window_episodes: int = int(ccfg.get("window_episodes", 64))
        self.min_updates_per_stage: int = int(ccfg.get("min_updates_per_stage", 3))

        raw_stages = ccfg.get("stages", [])
        self.stages: List[CurriculumStage] = [
            CurriculumStage(
                name=str(s["name"]),
                maze_size=int(s["maze_size"]),
                num_enemies=int(s["num_enemies"]),
                num_guns=int(s["num_guns"]),
                max_steps=int(s["max_steps"]),
                advance_success_threshold=float(s["advance_success_threshold"]),
            )
            for s in raw_stages
        ]

        if not self.enabled or not self.stages:
            # Single stage using the full target environment config
            ecfg = cfg.get("env", {})
            self.stages = [
                CurriculumStage(
                    name="full_target",
                    maze_size=int(ecfg.get("maze_size", 21)),
                    num_enemies=int(ecfg.get("num_enemies", 3)),
                    num_guns=int(ecfg.get("num_guns", 6)),
                    max_steps=int(ecfg.get("max_steps", 800)),
                    advance_success_threshold=1.01,
                )
            ]

        self.stage_idx: int = 0
        self.updates_in_stage: int = 0
        self.steps_in_stage: int = 0
        self.episodes_in_stage: int = 0
        self.recent_wins: Deque[float] = deque(maxlen=self.window_episodes)

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self.stage_idx]

    @property
    def is_final_stage(self) -> bool:
        return self.stage_idx >= len(self.stages) - 1

    @property
    def rolling_success_rate(self) -> float:
        if not self.recent_wins:
            return 0.0
        return float(sum(self.recent_wins)) / float(len(self.recent_wins))

    def record_episode(self, won: bool) -> None:
        self.episodes_in_stage += 1
        self.recent_wins.append(1.0 if won else 0.0)

    def maybe_advance(self, rollout_steps: int = 128, num_envs: int = 64) -> Optional[CurriculumStage]:
        """Check if agent qualifies to advance to the next curriculum stage.

        Guards against early-winner selection bias by requiring:
        - At least `current_stage.max_steps` per-env steps elapsed in the stage (so timeouts occur)
        - At least `max(window_episodes, num_envs)` completed episodes in the stage
        - Full rolling window (`len(recent_wins) == window_episodes`) above threshold
        """
        self.updates_in_stage += 1
        self.steps_in_stage += rollout_steps
        if not self.enabled or self.is_final_stage:
            return None
        if self.updates_in_stage < self.min_updates_per_stage:
            return None
        if self.steps_in_stage < self.current_stage.max_steps + rollout_steps:
            return None
        if self.episodes_in_stage < max(self.window_episodes, num_envs):
            return None
        if len(self.recent_wins) < self.window_episodes:
            return None
        if self.rolling_success_rate >= self.current_stage.advance_success_threshold:
            self.stage_idx += 1
            self.updates_in_stage = 0
            self.steps_in_stage = 0
            self.episodes_in_stage = 0
            self.recent_wins.clear()
            return self.current_stage
        return None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "stage_idx": self.stage_idx,
            "updates_in_stage": self.updates_in_stage,
            "steps_in_stage": self.steps_in_stage,
            "episodes_in_stage": self.episodes_in_stage,
            "recent_wins": list(self.recent_wins),
        }

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.stage_idx = min(int(d.get("stage_idx", 0)), len(self.stages) - 1)
        self.updates_in_stage = int(d.get("updates_in_stage", 0))
        self.steps_in_stage = int(d.get("steps_in_stage", 0))
        self.episodes_in_stage = int(d.get("episodes_in_stage", 0))
        self.recent_wins = deque(d.get("recent_wins", []), maxlen=self.window_episodes)
