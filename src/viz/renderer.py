"""Pygame renderer for single-agent, split-screen, and shared-map maze views."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.env.game_env import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_UP
from src.env.maze import WALL

# Color palette (clean modern dark theme)
COLOR_BG = (18, 22, 30)
COLOR_PANEL_BG = (24, 29, 40)
COLOR_WALL = (46, 56, 74)
COLOR_WALL_BORDER = (34, 42, 56)
COLOR_FLOOR = (20, 25, 34)
COLOR_FLOOR_GRID = (28, 34, 46)
COLOR_EXIT = (46, 204, 113)
COLOR_EXIT_INNER = (163, 247, 191)
COLOR_GUN = (245, 197, 66)
COLOR_ENEMY = (231, 76, 60)
COLOR_ENEMY_EYE = (255, 240, 240)
COLOR_BULLET = (255, 235, 110)
COLOR_AGENT_A = (56, 189, 248)   # Cyan — Agent A (Pure Transformer)
COLOR_AGENT_B = (192, 132, 252)  # Violet — Agent B (JEPA)
COLOR_TEXT = (232, 238, 248)
COLOR_MUTED = (148, 163, 184)
COLOR_WIN = (74, 222, 128)
COLOR_DEAD = (248, 113, 113)
COLOR_FOG = (8, 10, 15, 165)
COLOR_OBS_BOX = (94, 234, 212)


def _ensure_pygame(headless: bool = False):
    if headless and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame

    if not pygame.get_init():
        pygame.init()
    if not pygame.font.get_init():
        pygame.font.init()
    return pygame


def _draw_facing_arrow(
    pygame, surface, cx: int, cy: int, radius: int, facing: int, color: Tuple[int, int, int]
) -> None:
    if facing == ACTION_UP:
        pts = [(cx, cy - radius), (cx - radius // 2, cy + radius // 2), (cx + radius // 2, cy + radius // 2)]
    elif facing == ACTION_DOWN:
        pts = [(cx, cy + radius), (cx - radius // 2, cy - radius // 2), (cx + radius // 2, cy - radius // 2)]
    elif facing == ACTION_LEFT:
        pts = [(cx - radius, cy), (cx + radius // 2, cy - radius // 2), (cx + radius // 2, cy + radius // 2)]
    else:  # ACTION_RIGHT
        pts = [(cx + radius, cy), (cx - radius // 2, cy - radius // 2), (cx - radius // 2, cy + radius // 2)]
    pygame.draw.polygon(surface, color, pts)


class MazeRenderer:
    """Renders MazeSurvivalEnv / SharedMazeEnv snapshots to Pygame surfaces or RGB arrays."""

    def __init__(
        self,
        cell_size: int = 24,
        hud_height: int = 64,
        padding: int = 16,
        headless: bool = False,
    ) -> None:
        self.cell_size = int(cell_size)
        self.hud_height = int(hud_height)
        self.padding = int(padding)
        self.headless = headless
        self.pygame = _ensure_pygame(headless=headless)
        self.font_title = self.pygame.font.SysFont("consolas", 17, bold=True)
        self.font_hud = self.pygame.font.SysFont("consolas", 14)

    def _render_pane_surface(
        self,
        snapshot: Dict[str, Any],
        title: str,
        agent_color: Tuple[int, int, int],
        fog_of_war: bool = False,
    ):
        pg = self.pygame
        grid = snapshot["grid"]
        h, w = grid.shape
        cs = self.cell_size

        map_w = w * cs
        map_h = h * cs
        pane_w = map_w + 2 * self.padding
        pane_h = self.hud_height + map_h + self.padding

        surf = pg.Surface((pane_w, pane_h))
        surf.fill(COLOR_PANEL_BG)

        # HUD header
        outcome = snapshot["outcome"]
        if outcome == "win":
            status_str, status_col = "WIN", COLOR_WIN
        elif outcome == "death":
            cause = snapshot.get("death_cause") or "dead"
            status_str, status_col = f"DEAD ({cause})", COLOR_DEAD
        elif outcome == "timeout":
            status_str, status_col = "TIMEOUT", COLOR_GUN
        else:
            status_str, status_col = "ALIVE", agent_color

        title_surf = self.font_title.render(f"{title}  [seed {snapshot['seed']}]", True, agent_color)
        status_surf = self.font_title.render(status_str, True, status_col)
        surf.blit(title_surf, (self.padding, 10))
        surf.blit(status_surf, (pane_w - self.padding - status_surf.get_width(), 10))

        hud_line = (
            f"Step {snapshot['step_count']:3d}/{snapshot['max_steps']} | "
            f"Ammo {snapshot['ammo']} | Guns {snapshot['guns_picked_up']}/{len(snapshot['guns'])} | "
            f"Kills {snapshot['enemies_killed']} | Ret {snapshot['episode_return']:+.2f}"
        )
        hud_surf = self.font_hud.render(hud_line, True, COLOR_TEXT)
        surf.blit(hud_surf, (self.padding, 36))

        ox = self.padding
        oy = self.hud_height

        # Draw maze cells
        for r in range(h):
            for c in range(w):
                rect = pg.Rect(ox + c * cs, oy + r * cs, cs, cs)
                if grid[r, c] == WALL:
                    pg.draw.rect(surf, COLOR_WALL, rect)
                    pg.draw.rect(surf, COLOR_WALL_BORDER, rect, 1)
                else:
                    pg.draw.rect(surf, COLOR_FLOOR, rect)
                    pg.draw.rect(surf, COLOR_FLOOR_GRID, rect, 1)

        # Exit tile
        er, ec = snapshot["exit_pos"]
        exit_rect = pg.Rect(ox + ec * cs + 2, oy + er * cs + 2, cs - 4, cs - 4)
        pg.draw.rect(surf, COLOR_EXIT, exit_rect, border_radius=4)
        inner_rect = pg.Rect(ox + ec * cs + 6, oy + er * cs + 6, max(2, cs - 12), max(2, cs - 12))
        pg.draw.rect(surf, COLOR_EXIT_INNER, inner_rect, border_radius=2)

        ar, ac = snapshot["agent_pos"]
        gun_rad = int(snapshot.get("gun_visible_radius", 2))

        # Guns (uncollected)
        for (gr, gc), collected in zip(snapshot["guns"], snapshot["guns_collected"]):
            if collected:
                continue
            in_gun_rad = abs(gr - ar) + abs(gc - ac) <= gun_rad
            if fog_of_war and not in_gun_rad:
                continue
            cx = ox + gc * cs + cs // 2
            cy = oy + gr * cs + cs // 2
            r_sz = max(4, cs // 3)
            pts = [(cx, cy - r_sz), (cx + r_sz, cy), (cx, cy + r_sz), (cx - r_sz, cy)]
            col = COLOR_GUN if in_gun_rad or not fog_of_war else (140, 115, 50)
            pg.draw.polygon(surf, col, pts)

        # Bullet trace
        for br, bc in snapshot.get("bullet_trace", []):
            cx = ox + bc * cs + cs // 2
            cy = oy + br * cs + cs // 2
            pg.draw.circle(surf, COLOR_BULLET, (cx, cy), max(3, cs // 5))

        # Living enemies
        for en_r, en_c, alive in snapshot["enemies"]:
            if not alive:
                continue
            cx = ox + en_c * cs + cs // 2
            cy = oy + en_r * cs + cs // 2
            rad = max(5, cs // 2 - 3)
            pg.draw.circle(surf, COLOR_ENEMY, (cx, cy), rad)
            eye_off = max(2, rad // 3)
            pg.draw.circle(surf, COLOR_ENEMY_EYE, (cx - eye_off, cy - 1), max(1, rad // 5))
            pg.draw.circle(surf, COLOR_ENEMY_EYE, (cx + eye_off, cy - 1), max(1, rad // 5))

        # Agent
        ax = ox + ac * cs + cs // 2
        ay = oy + ar * cs + cs // 2
        rad = max(5, cs // 2 - 2)
        if snapshot["alive"]:
            pg.draw.circle(surf, agent_color, (ax, ay), rad)
            _draw_facing_arrow(pg, surf, ax, ay, max(4, rad - 2), snapshot["facing"], (15, 23, 42))
        else:
            pg.draw.line(surf, COLOR_DEAD, (ax - rad, ay - rad), (ax + rad, ay + rad), 3)
            pg.draw.line(surf, COLOR_DEAD, (ax - rad, ay + rad), (ax + rad, ay - rad), 3)

        # Optional fog-of-war showing exact 9x9 egocentric observation window
        if fog_of_war:
            half = int(snapshot.get("obs_window", 9)) // 2
            fog_surf = pg.Surface((map_w, map_h), pg.SRCALPHA)
            fog_surf.fill(COLOR_FOG)
            r0 = max(0, ar - half)
            r1 = min(h, ar + half + 1)
            c0 = max(0, ac - half)
            c1 = min(w, ac + half + 1)
            clear_rect = pg.Rect(c0 * cs, r0 * cs, (c1 - c0) * cs, (r1 - r0) * cs)
            fog_surf.fill((0, 0, 0, 0), clear_rect)
            surf.blit(fog_surf, (ox, oy))
            border_rect = pg.Rect(ox + c0 * cs, oy + r0 * cs, (c1 - c0) * cs, (r1 - r0) * cs)
            pg.draw.rect(surf, COLOR_OBS_BOX, border_rect, 2)

        return surf

    def surface_to_rgb(self, surf) -> np.ndarray:
        arr = self.pygame.surfarray.array3d(surf)
        return np.transpose(arr, (1, 0, 2)).copy()

    def render_single_surface(
        self,
        snapshot: Dict[str, Any],
        title: str = "Maze Survival",
        agent_color: Tuple[int, int, int] = COLOR_AGENT_A,
        fog_of_war: bool = False,
    ):
        return self._render_pane_surface(snapshot, title, agent_color, fog_of_war=fog_of_war)

    def render_single(
        self,
        snapshot: Dict[str, Any],
        title: str = "Maze Survival",
        agent_color: Tuple[int, int, int] = COLOR_AGENT_A,
        fog_of_war: bool = False,
    ) -> np.ndarray:
        return self.surface_to_rgb(
            self.render_single_surface(snapshot, title, agent_color, fog_of_war)
        )

    def render_split_screen_surface(
        self,
        snap_a: Dict[str, Any],
        snap_b: Dict[str, Any],
        title_a: str = "Agent A: Pure Transformer",
        title_b: str = "Agent B: JEPA",
        fog_of_war: bool = False,
    ):
        pg = self.pygame
        pane_a = self._render_pane_surface(snap_a, title_a, COLOR_AGENT_A, fog_of_war=fog_of_war)
        pane_b = self._render_pane_surface(snap_b, title_b, COLOR_AGENT_B, fog_of_war=fog_of_war)
        gap = 8
        total_w = pane_a.get_width() + pane_b.get_width() + gap
        total_h = max(pane_a.get_height(), pane_b.get_height())
        canvas = pg.Surface((total_w, total_h))
        canvas.fill(COLOR_BG)
        canvas.blit(pane_a, (0, 0))
        canvas.blit(pane_b, (pane_a.get_width() + gap, 0))
        return canvas

    def render_split_screen(
        self,
        snap_a: Dict[str, Any],
        snap_b: Dict[str, Any],
        title_a: str = "Agent A: Pure Transformer",
        title_b: str = "Agent B: JEPA",
        fog_of_war: bool = False,
    ) -> np.ndarray:
        return self.surface_to_rgb(
            self.render_split_screen_surface(snap_a, snap_b, title_a, title_b, fog_of_war)
        )

    def render_shared_surface(
        self,
        snapshot: Dict[str, Any],
        title_a: str = "Agent A",
        title_b: str = "Agent B",
    ):
        """Render SharedMazeEnv where both agents compete in the same maze."""
        pg = self.pygame
        grid = snapshot["grid"]
        h, w = grid.shape
        cs = self.cell_size
        map_w, map_h = w * cs, h * cs
        pane_w = map_w + 2 * self.padding
        pane_h = self.hud_height + 24 + map_h + self.padding
        surf = pg.Surface((pane_w, pane_h))
        surf.fill(COLOR_PANEL_BG)

        ag_a, ag_b = snapshot["agents"]
        hdr = self.font_title.render(
            f"Shared Arena [seed {snapshot['seed']}]  Step {snapshot['step_count']}/{snapshot['max_steps']}",
            True,
            COLOR_TEXT,
        )
        surf.blit(hdr, (self.padding, 8))
        line_a = self.font_hud.render(
            f"{title_a}: {ag_a['outcome'].upper()} | Ammo {ag_a['ammo']} | Kills {ag_a['enemies_killed']} | Ret {ag_a['episode_return']:+.2f}",
            True,
            COLOR_AGENT_A,
        )
        line_b = self.font_hud.render(
            f"{title_b}: {ag_b['outcome'].upper()} | Ammo {ag_b['ammo']} | Kills {ag_b['enemies_killed']} | Ret {ag_b['episode_return']:+.2f}",
            True,
            COLOR_AGENT_B,
        )
        surf.blit(line_a, (self.padding, 32))
        surf.blit(line_b, (self.padding, 52))

        ox, oy = self.padding, self.hud_height + 24
        for r in range(h):
            for c in range(w):
                rect = pg.Rect(ox + c * cs, oy + r * cs, cs, cs)
                if grid[r, c] == WALL:
                    pg.draw.rect(surf, COLOR_WALL, rect)
                    pg.draw.rect(surf, COLOR_WALL_BORDER, rect, 1)
                else:
                    pg.draw.rect(surf, COLOR_FLOOR, rect)
                    pg.draw.rect(surf, COLOR_FLOOR_GRID, rect, 1)

        er, ec = snapshot["exit_pos"]
        pg.draw.rect(surf, COLOR_EXIT, pg.Rect(ox + ec * cs + 2, oy + er * cs + 2, cs - 4, cs - 4), border_radius=4)

        for (gr, gc), collected in zip(snapshot["guns"], snapshot["guns_collected"]):
            if not collected:
                cx, cy = ox + gc * cs + cs // 2, oy + gr * cs + cs // 2
                r_sz = max(4, cs // 3)
                pg.draw.polygon(surf, COLOR_GUN, [(cx, cy - r_sz), (cx + r_sz, cy), (cx, cy + r_sz), (cx - r_sz, cy)])

        for ag in (ag_a, ag_b):
            for br, bc in ag.get("bullet_trace", []):
                pg.draw.circle(surf, COLOR_BULLET, (ox + bc * cs + cs // 2, oy + br * cs + cs // 2), max(3, cs // 5))

        for en_r, en_c, alive in snapshot["enemies"]:
            if alive:
                pg.draw.circle(surf, COLOR_ENEMY, (ox + en_c * cs + cs // 2, oy + en_r * cs + cs // 2), max(5, cs // 2 - 3))

        for ag, col in ((ag_a, COLOR_AGENT_A), (ag_b, COLOR_AGENT_B)):
            ar, ac = ag["pos"]
            ax, ay = ox + ac * cs + cs // 2, oy + ar * cs + cs // 2
            rad = max(5, cs // 2 - 2)
            if ag["alive"]:
                pg.draw.circle(surf, col, (ax, ay), rad)
                _draw_facing_arrow(pg, surf, ax, ay, max(4, rad - 2), ag["facing"], (15, 23, 42))
            else:
                pg.draw.line(surf, COLOR_DEAD, (ax - rad, ay - rad), (ax + rad, ay + rad), 3)
                pg.draw.line(surf, COLOR_DEAD, (ax - rad, ay + rad), (ax + rad, ay - rad), 3)

        return surf
