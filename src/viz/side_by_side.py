"""Split-screen side-by-side comparison viewer & replay recorder for Agent A vs Agent B.

Usage:
    python -m src.viz.side_by_side --ckpt_a checkpoints/.../best.pt --ckpt_b checkpoints/.../best.pt --seed 42
    python -m src.viz.side_by_side --ckpt_a random --ckpt_b bfs --seed 42 --fog --record results/demo.gif --headless
"""

from __future__ import annotations

import argparse
from typing import Any, Optional, Tuple

import numpy as np
import torch

from src.agents.baselines import RandomAgent, ScriptedBFSAgent
from src.agents.factory import ObsHistoryBuffer, load_checkpoint
from src.env.game_env import ACTION_STAY, EnvConfig, MazeSurvivalEnv, SharedMazeEnv
from src.viz.renderer import MazeRenderer
from src.viz.replay import ReplayRecorder


class _PolicyRunner:
    """Unified wrapper around learned checkpoints, RandomAgent, or ScriptedBFSAgent."""

    def __init__(self, spec: str, env_cfg: EnvConfig, device: torch.device, seed: int = 0) -> None:
        self.spec = spec
        self.device = device
        self.env_cfg = env_cfg
        self.kind: str
        self.model: Any = None
        self.buf: Optional[ObsHistoryBuffer] = None

        if spec.lower() == "random":
            self.kind = "random"
            self.title = "Random Agent"
            self.model = RandomAgent(seed=seed)
        elif spec.lower() in ("bfs", "bfs_oracle"):
            self.kind = "bfs"
            self.title = "Scripted BFS Oracle"
            self.model = ScriptedBFSAgent()
        else:
            self.kind = "learned"
            model, ckpt = load_checkpoint(spec, device=device)
            self.model = model
            atype = ckpt.get("agent_type", "agent")
            self.title = "Agent A: Pure Transformer" if atype == "transformer" else "Agent B: JEPA"
            self.buf = ObsHistoryBuffer(
                num_envs=1,
                context_len=model.context_len,
                obs_channels=env_cfg.obs_channels,
                obs_window=env_cfg.obs_window,
                scalar_dim=env_cfg.scalar_dim,
            )

    def reset(self, obs: dict) -> None:
        if self.kind == "learned" and self.buf is not None:
            self.buf.reset_all()
            self.buf.push(obs["grid"][None], obs["scalars"][None])
        else:
            self.model.reset()

    def act(self, env: Optional[MazeSurvivalEnv], obs: dict, deterministic: bool = True) -> int:
        if self.kind == "learned" and self.buf is not None:
            with torch.no_grad():
                g, s, v = self.buf.as_tensors(self.device)
                a, _, _, _ = self.model.act(g, s, valid_steps=v, deterministic=deterministic)
            return int(a.item())
        assert env is not None
        return self.model.select_action(env)

    def observe(self, obs: dict) -> None:
        if self.kind == "learned" and self.buf is not None:
            self.buf.push(obs["grid"][None], obs["scalars"][None])


def run_side_by_side(
    ckpt_a: str,
    ckpt_b: str,
    seed: int = 42,
    maze_size: int = 21,
    num_enemies: int = 3,
    num_guns: int = 6,
    max_steps: int = 800,
    fog_of_war: bool = False,
    record_path: Optional[str] = None,
    fps: int = 8,
    cell_size: int = 22,
    shared_map: bool = False,
    headless: bool = False,
    deterministic: bool = True,
    policy_seed: Optional[int] = None,
) -> Tuple[dict, dict]:
    """Run Agent A and Agent B on identical maze seed with split-screen Pygame UI & optional recording."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_cfg = EnvConfig(
        maze_size=maze_size,
        num_enemies=num_enemies,
        num_guns=num_guns,
        max_steps=max_steps,
        shared_map=shared_map,
    )

    runner_a = _PolicyRunner(ckpt_a, env_cfg, device, seed=seed)
    runner_b = _PolicyRunner(ckpt_b, env_cfg, device, seed=seed + 1)
    if policy_seed is not None:
        torch.manual_seed(policy_seed)

    renderer = MazeRenderer(cell_size=cell_size, headless=headless)
    recorder = ReplayRecorder(fps=fps) if record_path else None
    pg = renderer.pygame

    if shared_map:
        env_s = SharedMazeEnv(env_cfg)
        obs_pair, _ = env_s.reset(seed=seed)
        runner_a.reset(obs_pair[0])
        runner_b.reset(obs_pair[1])
        surf = renderer.render_shared_surface(env_s.get_state_snapshot(), runner_a.title, runner_b.title)
    else:
        env_a = MazeSurvivalEnv(env_cfg)
        env_b = MazeSurvivalEnv(env_cfg)
        obs_a, _ = env_a.reset(seed=seed)
        obs_b, _ = env_b.reset(seed=seed)
        runner_a.reset(obs_a)
        runner_b.reset(obs_b)
        surf = renderer.render_split_screen_surface(
            env_a.get_state_snapshot(),
            env_b.get_state_snapshot(),
            title_a=runner_a.title,
            title_b=runner_b.title,
            fog_of_war=fog_of_war,
        )

    screen = None
    clock = pg.time.Clock()
    if not headless:
        screen = pg.display.set_mode(surf.get_size())
        pg.display.set_caption(f"Side-by-Side Comparison [Seed {seed}] (F=Fog, Space=Pause, Esc=Quit)")

    if recorder:
        recorder.add_frame(renderer.surface_to_rgb(surf))

    done_a = False
    done_b = False
    paused = False
    running = True
    fog = fog_of_war

    while running:
        if not headless:
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    running = False
                elif event.type == pg.KEYDOWN:
                    if event.key in (pg.K_ESCAPE, pg.K_q):
                        running = False
                    elif event.key == pg.K_f:
                        fog = not fog
                    elif event.key == pg.K_SPACE:
                        paused = not paused

        if not paused and not (done_a and done_b):
            if shared_map:
                act_a = runner_a.act(None, obs_pair[0], deterministic=deterministic) if not done_a else ACTION_STAY
                act_b = runner_b.act(None, obs_pair[1], deterministic=deterministic) if not done_b else ACTION_STAY
                obs_pair, _, dones, _, _ = env_s.step((act_a, act_b))
                done_a, done_b = dones[0], dones[1]
                runner_a.observe(obs_pair[0])
                runner_b.observe(obs_pair[1])
                surf = renderer.render_shared_surface(env_s.get_state_snapshot(), runner_a.title, runner_b.title)
            else:
                if not done_a:
                    act_a = runner_a.act(env_a, obs_a, deterministic=deterministic)
                    obs_a, _, ta, tra, _ = env_a.step(act_a)
                    done_a = bool(ta or tra)
                    runner_a.observe(obs_a)
                if not done_b:
                    act_b = runner_b.act(env_b, obs_b, deterministic=deterministic)
                    obs_b, _, tb, trb, _ = env_b.step(act_b)
                    done_b = bool(tb or trb)
                    runner_b.observe(obs_b)
                surf = renderer.render_split_screen_surface(
                    env_a.get_state_snapshot(),
                    env_b.get_state_snapshot(),
                    title_a=runner_a.title,
                    title_b=runner_b.title,
                    fog_of_war=fog,
                )

            if recorder:
                recorder.add_frame(renderer.surface_to_rgb(surf))

        if screen is not None:
            screen.blit(surf, (0, 0))
            pg.display.flip()
            clock.tick(fps)

        if done_a and done_b:
            if headless or recorder is not None:
                # Hold final frame briefly in recorded replays
                if recorder:
                    final_rgb = renderer.surface_to_rgb(surf)
                    for _ in range(fps):
                        recorder.add_frame(final_rgb)
                if headless:
                    break
            # In interactive window, stay open until user closes or hits Esc

    if recorder and record_path:
        saved = recorder.save(record_path)
        print(f"Saved replay ({len(recorder.frames)} frames) to: {saved}")

    if not headless:
        pg.quit()

    if shared_map:
        infos = env_s._get_infos()
        return infos[0], infos[1]
    return env_a._get_info(), env_b._get_info()


def main() -> None:
    parser = argparse.ArgumentParser(description="Side-by-side split-screen replay of Agent A vs Agent B.")
    parser.add_argument("--ckpt_a", type=str, required=True, help="Checkpoint path for Agent A (or 'random'/'bfs')")
    parser.add_argument("--ckpt_b", type=str, required=True, help="Checkpoint path for Agent B (or 'random'/'bfs')")
    parser.add_argument("--seed", type=int, default=42, help="Identical maze seed for both agents")
    parser.add_argument("--size", type=int, default=21, help="Maze size")
    parser.add_argument("--enemies", type=int, default=3, help="Number of enemies")
    parser.add_argument("--guns", type=int, default=6, help="Number of guns")
    parser.add_argument("--max_steps", type=int, default=800, help="Steps before episode timeout")
    parser.add_argument("--fog", action="store_true", help="Enable fog-of-war showing 9x9 observation window")
    parser.add_argument("--record", type=str, default=None, help="Output .gif or .mp4 path")
    parser.add_argument("--fps", type=int, default=8, help="Playback / recording FPS")
    parser.add_argument("--cell_size", type=int, default=22, help="Tile pixel size")
    parser.add_argument("--shared_map", action="store_true", help="Run both agents in one shared arena")
    parser.add_argument("--headless", action="store_true", help="Run without opening a GUI window (for recording)")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions from policy instead of greedy argmax")
    parser.add_argument("--policy_seed", type=int, default=None, help="Torch RNG seed for reproducible stochastic replay")
    args = parser.parse_args()

    info_a, info_b = run_side_by_side(
        ckpt_a=args.ckpt_a,
        ckpt_b=args.ckpt_b,
        seed=args.seed,
        maze_size=args.size,
        num_enemies=args.enemies,
        num_guns=args.guns,
        max_steps=args.max_steps,
        fog_of_war=args.fog,
        record_path=args.record,
        fps=args.fps,
        cell_size=args.cell_size,
        shared_map=args.shared_map,
        headless=args.headless,
        deterministic=not args.stochastic,
        policy_seed=args.policy_seed,
    )
    print(f"Agent A result: outcome={info_a['outcome']}, steps={info_a['steps']}, return={info_a['episode_return']:+.2f}")
    print(f"Agent B result: outcome={info_b['outcome']}, steps={info_b['steps']}, return={info_b['episode_return']:+.2f}")


if __name__ == "__main__":
    main()
