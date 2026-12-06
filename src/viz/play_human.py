"""Human-playable interactive Pygame mode for manual environment testing.

Controls:
    Arrow keys / WASD : Move (and face that direction)
    SPACE             : Shoot
    . or E            : Stay
    F                 : Toggle fog of war (9x9 observation window)
    R                 : Reset current seed
    N                 : Next maze seed
    Q / ESC           : Quit
"""

from __future__ import annotations

import argparse

from src.env.game_env import (
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_SHOOT,
    ACTION_STAY,
    ACTION_UP,
    EnvConfig,
    MazeSurvivalEnv,
)
from src.viz.renderer import COLOR_AGENT_A, MazeRenderer


def main() -> None:
    parser = argparse.ArgumentParser(description="Play the 2D Maze Survival game manually.")
    parser.add_argument("--seed", type=int, default=42, help="Initial maze seed")
    parser.add_argument("--size", type=int, default=21, help="Odd maze size (default 21)")
    parser.add_argument("--enemies", type=int, default=3, help="Number of enemies")
    parser.add_argument("--guns", type=int, default=6, help="Number of hidden guns")
    parser.add_argument("--max_steps", type=int, default=800, help="Steps before episode timeout")
    parser.add_argument("--cell_size", type=int, default=28, help="Tile pixel size")
    parser.add_argument("--fog", action="store_true", help="Start with fog-of-war enabled")
    args = parser.parse_args()

    cfg = EnvConfig(
        maze_size=args.size,
        num_enemies=args.enemies,
        num_guns=args.guns,
        max_steps=args.max_steps,
    )
    env = MazeSurvivalEnv(cfg)
    seed = args.seed
    env.reset(seed=seed)

    renderer = MazeRenderer(cell_size=args.cell_size, headless=False)
    pg = renderer.pygame
    fog = args.fog

    surf = renderer.render_single_surface(env.get_state_snapshot(), "Human Player", COLOR_AGENT_A, fog_of_war=fog)
    screen = pg.display.set_mode(surf.get_size())
    pg.display.set_caption("Maze Survival — Human Mode (Arrows/WASD, Space=Shoot, F=Fog, R=Reset, N=Next)")

    clock = pg.time.Clock()
    done = False
    running = True

    while running:
        action = None
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False
            elif event.type == pg.KEYDOWN:
                if event.key in (pg.K_ESCAPE, pg.K_q):
                    running = False
                elif event.key == pg.K_f:
                    fog = not fog
                elif event.key == pg.K_r:
                    env.reset(seed=seed)
                    done = False
                elif event.key == pg.K_n:
                    seed += 1
                    env.reset(seed=seed)
                    done = False
                elif not done:
                    if event.key in (pg.K_UP, pg.K_w):
                        action = ACTION_UP
                    elif event.key in (pg.K_DOWN, pg.K_s):
                        action = ACTION_DOWN
                    elif event.key in (pg.K_LEFT, pg.K_a):
                        action = ACTION_LEFT
                    elif event.key in (pg.K_RIGHT, pg.K_d):
                        action = ACTION_RIGHT
                    elif event.key == pg.K_SPACE:
                        action = ACTION_SHOOT
                    elif event.key in (pg.K_PERIOD, pg.K_e):
                        action = ACTION_STAY

        if action is not None and not done:
            _, _, term, trunc, _ = env.step(action)
            done = bool(term or trunc)

        surf = renderer.render_single_surface(env.get_state_snapshot(), "Human Player", COLOR_AGENT_A, fog_of_war=fog)
        screen.blit(surf, (0, 0))
        pg.display.flip()
        clock.tick(30)

    pg.quit()


if __name__ == "__main__":
    main()
