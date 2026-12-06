"""Deterministic procedural maze generator, BFS utilities, and hidden gun placement."""

from __future__ import annotations

from collections import deque
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

WALL = 1
FLOOR = 0
CARDINAL_DIRS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def generate_maze(
    size: int = 21,
    loop_wall_removal_prob: float = 0.10,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a deterministic 2D grid maze using randomized DFS + loop creation.

    Args:
        size: Odd grid side length (e.g., 11, 21, 31). Outer border is always walls.
        loop_wall_removal_prob: Probability of knocking out an internal wall that
            separates two floor tiles, creating cycles/loops.
        rng: NumPy Generator for deterministic generation.

    Returns:
        uint8 array of shape (size, size) where 1=wall and 0=floor.
    """
    if size < 5 or size % 2 == 0:
        raise ValueError(f"Maze size must be an odd integer >= 5, got {size}")
    if rng is None:
        rng = np.random.default_rng()

    grid = np.ones((size, size), dtype=np.uint8)
    start = (1, 1)
    grid[start] = FLOOR

    # Iterative randomized DFS (recursive backtracker) on odd coordinates
    stack: List[Tuple[int, int]] = [start]
    dir_indices = np.arange(4)

    while stack:
        r, c = stack[-1]
        order = rng.permutation(dir_indices)
        carved = False
        for idx in order:
            dr, dc = CARDINAL_DIRS[int(idx)]
            nr, nc = r + 2 * dr, c + 2 * dc
            if 1 <= nr < size - 1 and 1 <= nc < size - 1 and grid[nr, nc] == WALL:
                grid[r + dr, c + dc] = FLOOR
                grid[nr, nc] = FLOOR
                stack.append((nr, nc))
                carved = True
                break
        if not carved:
            stack.pop()

    # Knock out a fraction of extra internal walls separating two floor tiles to create loops
    if loop_wall_removal_prob > 0.0:
        candidates: List[Tuple[int, int]] = []
        for r in range(1, size - 1):
            for c in range(1, size - 1):
                if grid[r, c] != WALL:
                    continue
                vert_sep = (grid[r - 1, c] == FLOOR) and (grid[r + 1, c] == FLOOR)
                horiz_sep = (grid[r, c - 1] == FLOOR) and (grid[r, c + 1] == FLOOR)
                # Only remove thin separating walls (not 4-way pillar corners)
                if vert_sep != horiz_sep:
                    candidates.append((r, c))
        if candidates:
            rolls = rng.random(len(candidates))
            for (r, c), roll in zip(candidates, rolls):
                if roll < loop_wall_removal_prob:
                    grid[r, c] = FLOOR

    return grid


def bfs_distances(
    grid: np.ndarray,
    sources: Sequence[Tuple[int, int]],
    max_dist: Optional[int] = None,
) -> np.ndarray:
    """Compute shortest-path BFS distances from one or more floor source cells.

    Returns an int32 array of shape grid.shape where unreachable/wall cells are -1.
    """
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    q: deque[Tuple[int, int]] = deque()

    for sr, sc in sources:
        if 0 <= sr < h and 0 <= sc < w and grid[sr, sc] == FLOOR and dist[sr, sc] == -1:
            dist[sr, sc] = 0
            q.append((sr, sc))

    while q:
        r, c = q.popleft()
        d = int(dist[r, c])
        if max_dist is not None and d >= max_dist:
            continue
        nd = d + 1
        if r > 0 and grid[r - 1, c] == FLOOR and dist[r - 1, c] == -1:
            dist[r - 1, c] = nd
            q.append((r - 1, c))
        if r + 1 < h and grid[r + 1, c] == FLOOR and dist[r + 1, c] == -1:
            dist[r + 1, c] = nd
            q.append((r + 1, c))
        if c > 0 and grid[r, c - 1] == FLOOR and dist[r, c - 1] == -1:
            dist[r, c - 1] = nd
            q.append((r, c - 1))
        if c + 1 < w and grid[r, c + 1] == FLOOR and dist[r, c + 1] == -1:
            dist[r, c + 1] = nd
            q.append((r, c + 1))

    return dist


def bfs_shortest_path(
    grid: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
) -> List[Tuple[int, int]]:
    """Return a shortest path from start to goal (inclusive), or [] if unreachable."""
    if start == goal:
        return [start]
    h, w = grid.shape
    parent = np.full((h, w, 2), -1, dtype=np.int32)
    visited = np.zeros((h, w), dtype=bool)
    q: deque[Tuple[int, int]] = deque([start])
    visited[start] = True

    found = False
    while q:
        r, c = q.popleft()
        for dr, dc in CARDINAL_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == FLOOR and not visited[nr, nc]:
                visited[nr, nc] = True
                parent[nr, nc, 0] = r
                parent[nr, nc, 1] = c
                if (nr, nc) == goal:
                    found = True
                    break
                q.append((nr, nc))
        if found:
            break

    if not found:
        return []

    path: List[Tuple[int, int]] = []
    cur = goal
    while cur != start:
        path.append(cur)
        pr, pc = int(parent[cur[0], cur[1], 0]), int(parent[cur[0], cur[1], 1])
        cur = (pr, pc)
    path.append(start)
    path.reverse()
    return path


def floor_degree(grid: np.ndarray, r: int, c: int) -> int:
    """Count passable 4-neighbors of floor cell (r, c)."""
    h, w = grid.shape
    deg = 0
    for dr, dc in CARDINAL_DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == FLOOR:
            deg += 1
    return deg


def place_guns(
    grid: np.ndarray,
    start: Tuple[int, int],
    exit_pos: Tuple[int, int],
    num_guns: int,
    min_dist_from_start: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> List[Tuple[int, int]]:
    """Place hidden guns in dead ends or side alcoves away from the shortest path.

    Priority tiers (deterministic given rng):
      1. Dead-end cells (degree == 1) off the shortest path and >= min_dist from start.
      2. Side-alcove cells off the shortest path (preferring furthest from shortest path)
         and >= min_dist from start.
      3. Any reachable off-path floor cell (excluding start/exit).
      4. Fallback: any reachable non-start, non-exit floor cell.
    """
    if num_guns <= 0:
        return []
    if rng is None:
        rng = np.random.default_rng()

    h, w = grid.shape
    dist_start = bfs_distances(grid, [start])
    shortest_path = bfs_shortest_path(grid, start, exit_pos)
    path_set = set(shortest_path)
    dist_from_path = bfs_distances(grid, shortest_path) if shortest_path else dist_start

    dead_ends_far: List[Tuple[int, int]] = []
    alcoves_far: List[Tuple[int, int, int]] = []  # (dist_from_path, r, c)
    off_path_any: List[Tuple[int, int]] = []
    fallback_any: List[Tuple[int, int]] = []

    for r in range(1, h - 1):
        for c in range(1, w - 1):
            if grid[r, c] != FLOOR:
                continue
            pos = (r, c)
            if pos == start or pos == exit_pos:
                continue
            if dist_start[r, c] < 0:
                continue  # unreachable
            fallback_any.append(pos)
            if pos not in path_set:
                off_path_any.append(pos)
                if dist_start[r, c] >= min_dist_from_start:
                    if floor_degree(grid, r, c) == 1:
                        dead_ends_far.append(pos)
                    else:
                        alcoves_far.append((int(dist_from_path[r, c]), r, c))

    chosen: List[Tuple[int, int]] = []
    chosen_set = set()

    def _pick_from(pool: Iterable[Tuple[int, int]]) -> None:
        items = [p for p in pool if p not in chosen_set]
        if not items or len(chosen) >= num_guns:
            return
        order = rng.permutation(len(items))
        for idx in order:
            if len(chosen) >= num_guns:
                break
            pos = items[int(idx)]
            chosen.append(pos)
            chosen_set.add(pos)

    # Tier 1: Dead ends away from shortest path
    _pick_from(dead_ends_far)

    # Tier 2: Side alcoves grouped by descending distance from shortest path (top 50%)
    if len(chosen) < num_guns and alcoves_far:
        alcoves_far.sort(key=lambda x: -x[0])
        top_k = max(num_guns * 3, len(alcoves_far) // 2)
        _pick_from([(r, c) for _, r, c in alcoves_far[:top_k]])
        _pick_from([(r, c) for _, r, c in alcoves_far[top_k:]])

    # Tier 3 & 4: Relaxed fallbacks for very small mazes
    _pick_from(off_path_any)
    _pick_from(fallback_any)

    return chosen
