"""Enemy spawning and hunt/patrol AI for the 2D Maze Survival Game."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.env.maze import CARDINAL_DIRS, FLOOR, bfs_distances


@dataclass
class Enemy:
    row: int
    col: int
    alive: bool = True

    @property
    def pos(self) -> Tuple[int, int]:
        return (self.row, self.col)


def spawn_enemies(
    grid: np.ndarray,
    start: Tuple[int, int],
    exit_pos: Tuple[int, int],
    num_enemies: int,
    min_spawn_dist: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> List[Enemy]:
    """Spawn enemies on distinct reachable floor tiles far from the start."""
    if num_enemies <= 0:
        return []
    if rng is None:
        rng = np.random.default_rng()

    h, w = grid.shape
    if min_spawn_dist is None:
        min_spawn_dist = max(4, h // 3)

    dist_start = bfs_distances(grid, [start])
    far_cells: List[Tuple[int, int]] = []
    fallback_cells: List[Tuple[int, int]] = []

    for r in range(1, h - 1):
        for c in range(1, w - 1):
            if grid[r, c] != FLOOR:
                continue
            pos = (r, c)
            if pos == start or pos == exit_pos:
                continue
            d = int(dist_start[r, c])
            if d < 0:
                continue
            fallback_cells.append(pos)
            if d >= min_spawn_dist:
                far_cells.append(pos)

    enemies: List[Enemy] = []
    used = set()

    for pool in (far_cells, fallback_cells):
        avail = [p for p in pool if p not in used]
        if not avail or len(enemies) >= num_enemies:
            continue
        order = rng.permutation(len(avail))
        for idx in order:
            if len(enemies) >= num_enemies:
                break
            r, c = avail[int(idx)]
            enemies.append(Enemy(row=r, col=c, alive=True))
            used.add((r, c))

    return enemies


def step_enemies(
    grid: np.ndarray,
    enemies: List[Enemy],
    target_positions: Sequence[Tuple[int, int]],
    detection_range: int,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    """Advance all living enemies by 1 tile.

    If a living enemy is within `detection_range` BFS steps of any living target,
    it chases along a shortest path toward the nearest target. Otherwise it
    patrols randomly to an adjacent passable tile.

    Returns the list of previous positions (one per enemy in `enemies`) so the
    environment can detect tile-swap collisions.
    """
    old_positions = [e.pos for e in enemies]
    if not enemies or not target_positions:
        return old_positions

    h, w = grid.shape
    # Multi-source BFS from all living agents up to detection_range
    dist_to_target = bfs_distances(grid, target_positions, max_dist=detection_range)

    occupied = {e.pos for e in enemies if e.alive}

    for enemy in enemies:
        if not enemy.alive:
            continue
        r, c = enemy.row, enemy.col
        occupied.discard((r, c))

        neighbors: List[Tuple[int, int]] = []
        for dr, dc in CARDINAL_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == FLOOR:
                neighbors.append((nr, nc))

        if not neighbors:
            occupied.add((r, c))
            continue

        cur_dist = int(dist_to_target[r, c])
        chosen: Tuple[int, int]

        if 0 <= cur_dist <= detection_range:
            # Hunt: pick neighbor with smallest BFS distance to target
            scored: List[Tuple[int, int, int, int]] = []
            for nr, nc in neighbors:
                nd = int(dist_to_target[nr, nc])
                if nd >= 0:
                    occ_pen = 1 if (nr, nc) in occupied else 0
                    scored.append((nd, occ_pen, nr, nc))
            if scored:
                best_d = min(s[0] for s in scored)
                best_cands = [s for s in scored if s[0] == best_d]
                best_occ = min(s[1] for s in best_cands)
                final_cands = [(s[2], s[3]) for s in best_cands if s[1] == best_occ]
                pick_idx = int(rng.integers(0, len(final_cands)))
                chosen = final_cands[pick_idx]
            else:
                pick_idx = int(rng.integers(0, len(neighbors)))
                chosen = neighbors[pick_idx]
        else:
            # Patrol randomly, preferring tiles without another enemy
            free_neighbors = [n for n in neighbors if n not in occupied]
            pool = free_neighbors if free_neighbors else neighbors
            pick_idx = int(rng.integers(0, len(pool)))
            chosen = pool[pick_idx]

        enemy.row, enemy.col = chosen
        occupied.add(chosen)

    return old_positions
