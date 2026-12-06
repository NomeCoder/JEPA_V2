# Implementation Plan & Assumptions

## Implementation Plan

We build the research codebase end-to-end across six phases matching the project specification:

1. **Phase 1 — Environment (`src/env/`, `tests/`)**:
   - Deterministic seeded procedural maze generator (randomized DFS + configurable loop wall knock-out).
   - Enemy AI (BFS shortest-path chase within detection range, random patrol outside, configurable speed).
   - Hidden guns (dead-end/alcove placement away from shortest start-to-exit path, hidden outside radius 2, auto-pickup, shared ammo, wall-blocked hitscan shooting).
   - Single-agent fair-comparison Gymnasium environment (`MazeSurvivalEnv`) plus optional `--shared_map` two-agent arena (`SharedMazeEnv`, supporting PvP shooting as specified).
   - Fast vectorized headless environment (`VecMazeEnv`, default 64 parallel envs).
   - Comprehensive `pytest` suite verifying reachability, gun visibility radius, collision/swap death, shooting line-of-sight, ammo accounting, and per-seed determinism.

2. **Phase 2 — Visualization (`src/viz/`)**:
   - Pygame renderer with split-screen side-by-side comparison on identical maze seeds, HUD (ammo, guns, alive, step count, return), optional fog-of-war showing each agent's 9x9 observation window, bullet traces, and GIF/MP4 replay recorder.
   - Human-playable mode (`python -m src.viz.play_human`, arrow keys/WASD + Space to shoot + `.` to stay).

3. **Phase 3 — Agent A (Pure Transformer) & PPO (`src/agents/`, `src/train/`)**:
   - Pure patch-based tokenizer (9 patches of `3x3` cells via reshape + linear projection, zero Conv2d) + 1 scalar/summary token, learned spatial and temporal positional embeddings.
   - Causal Pre-LN Transformer over sliding window of `K=16` steps (160 tokens), zero convolutions, zero recurrence.
   - PPO with GAE, curriculum manager (11x11 0 enemies -> 11x11 1 enemy -> 21x21 3 enemies), TensorBoard + CSV logging, checkpointing/resume, and a ~1-minute `--smoke` config.

4. **Phase 4 — Agent B (JEPA) (`src/agents/jepa_agent.py`, `docs/jepa_notes.md`)**:
   - Faithful JEPA architecture following `docs/jepa_notes.md` (derived from `papers/2606.00133v1.pdf` and I-JEPA / V-JEPA 2-AC).
   - Context encoder `f_theta`, stop-gradient EMA target encoder `f_theta_bar` (cosine momentum 0.996 -> 1.0), action-conditioned latent predictor `g_phi` predicting `H=4` future target latents, plus switchable spatial block masking over the `3x3` patch grid.
   - Collapse prevention via EMA + stop-grad + LayerNorm target normalization + optional VICReg variance regularization, logging per-dimension latent std.
   - Policy heads reading `[z_t, imagination_summary]` where `imagination_summary` summarizes predictor rollouts over candidate actions.
   - Parameter count matched within 10% of Agent A (logged explicitly).

5. **Phase 5 — Experiments, Baselines, Ablations, Probes & Stress Tests (`src/eval/`)**:
   - Random agent and full-map scripted BFS upper-bound baseline.
   - Multi-seed training runs (3 seeds each by default) for Pure Transformer and JEPA.
   - Evaluation on 500 unseen maze seeds (`21x21`, 3 enemies, 2 guns).
   - Generalization stress tests: `31x31` maze, enemy speed `2x`, `4` enemies, and no-gun mazes.
   - JEPA diagnostics: latent prediction loss, latent std collapse check, and linear probes predicting relative enemy presence/positions and ammo from `z_t`.
   - Four ablations: (1) JEPA without spatial masking, (2) JEPA with frozen representation (`stop_rl_grad_to_encoder`), (3) Transformer with `K=32` context, (4) reward shaping on vs off.

6. **Phase 6 — Reporting & Polish (`results/`, `README.md`)**:
   - Reproducible plotting and summary pipeline generating learning curves, evaluation bar charts with error bars, stress-test comparisons, probe accuracy plots, and `results/summary.md`.
   - Complete `README.md` with install/run commands, repo tour, and experimental findings.

---

## Recorded Assumptions (All Configurable)

Where the specification is silent, we chose the simplest sensible option and exposed it in YAML configs (`configs/env.yaml`, `configs/ppo.yaml`, `configs/transformer.yaml`, `configs/jepa.yaml`):

1. **Grid Coordinate System & Corners** (`env.start_pos`, `env.exit_pos`):
   - Row-major `(row, col)` grid with outer border walls (`row/col == 0` or `size - 1`).
   - Start is top-left interior `(1, 1)`; exit is bottom-right interior `(size - 2, size - 2)`.

2. **Loop Creation Wall Knock-out** (`env.loop_wall_removal_prob: 0.10`):
   - After randomized DFS carves a spanning tree on odd `(r, c)` cells, we enumerate all remaining internal walls separating two floor cells (either vertically or horizontally) and knock out each with probability `0.10`. Outer border walls are never removed.

3. **Facing Direction Update Rule** (`env.turn_on_wall_bump: true`, `env.initial_facing: 3`):
   - Initial facing direction is `RIGHT` (`3`).
   - Selecting `UP/DOWN/LEFT/RIGHT` always updates the agent's facing direction even if movement is blocked by a wall, enabling the agent to turn and aim down a corridor without moving. `SHOOT` and `STAY` keep the current facing direction.

4. **Gun Visibility Radius** (`env.gun_visible_radius: 2`):
   - A gun is visible in the observation grid iff `|dr| + |dc| <= 2` (equivalently `dr^2 + dc^2 <= 4`, which is mathematically identical on an integer grid for radius 2).

5. **Gun Placement Heuristic** (`env.min_gun_dist_from_start: 4`):
   - Compute the shortest BFS path from start to exit. Candidate cells are passable non-start, non-exit cells not on that shortest path and at BFS distance `>= min_gun_dist_from_start` from start.
   - Dead ends (floor cells with exactly 1 floor neighbor) and side alcoves (furthest BFS distance from the shortest path) are prioritized, sampling deterministically with the episode RNG. If the maze is very small, the distance constraint relaxes gracefully while guaranteeing reachability and distinct gun positions.

6. **Enemy Spawn Placement & Speed** (`env.min_enemy_spawn_dist: null`, `env.enemy_speed: 0.5`):
   - Minimum BFS spawn distance from start defaults to `max(4, size // 3)` when `null`. Enemies never spawn on start, exit, or atop another enemy.
   - `enemy_speed` represents enemy tiles moved per agent step (`0.5` = 1 tile every 2 steps, moving on even steps `2, 4, 6, ...`; `1.0` = 1 tile every step for the `2x` speed stress test).
   - Step resolution order:
     1. Agent acts (move / shoot / stay).
     2. Check gun pickup on agent's new tile.
     3. Check if agent reached exit -> win immediately.
     4. Check if agent stepped onto a living enemy -> death (`"collision"`).
     5. Enemies move (if due on this step). Check if any enemy moved onto agent's tile (`"collision"`) or swapped tiles with the agent (`"swap"`). Note: enemies do not stack on the same tile if another move exists.
     6. Check step limit -> timeout (`"timeout"`).

7. **Bullet Mechanics & Optional Channel** (`env.bullet_range: 8`, `env.include_bullet_trace: true`):
   - Hitscan ray steps `1..bullet_range` cells in facing direction. Stops immediately at a wall. Kills the first living enemy encountered along the ray and stops there.
   - `bullet_trace` channel marks the ray tiles traversed on the previous step (6 observation channels total: wall, floor, enemy, gun, exit, bullet_trace).

8. **Shared-Map PvP Mode** (`env.shared_map: false`, `env.allow_pvp_shooting: true`, `env.pvp_kill_reward: 2.0`):
   - Default fair evaluation runs Agent A and Agent B in separate instances with identical seeds.
   - In `--shared_map` stretch mode, both agents share one maze, enemies chase the nearest living agent, and when `allow_pvp_shooting: true` (per Section 2: *"Also one agent can shoot other to not let them win"*), a bullet hitting the opponent before a wall/enemy eliminates that opponent (`death_cause = "shot_by_agent"`).

9. **Potential-Based Reward Shaping** (`env.shaping: false`, `env.shaping_coef: 0.5`):
   - Off by default. When enabled (`--shaping`), adds `shaping_coef * (gamma * Phi(s') - Phi(s))` with `Phi(s) = -bfs_dist_to_exit(s) / max_bfs_dist`, preserving optimal policy invariance under Ng et al. (1999).

10. **Observation Scalar Encoding** (`12` floats):
    - `[ammo / max(1, num_guns * bullets_per_gun), facing_onehot(4), prev_action_onehot(6), (max_steps - step) / max_steps]`.
    - Before step 1, `prev_action_onehot` is all zeros.

11. **Parameter Count Parity (Fairness)** (`docs/jepa_notes.md`, `configs/transformer.yaml`, `configs/jepa.yaml`):
    - Both agents share the exact same `PatchTokenizer` and Pre-LN Transformer block implementation.
    - Agent A uses `4` transformer layers in its causal backbone.
    - Agent B uses `3` transformer layers in its context encoder `f_theta` plus a `1`-layer transformer predictor `g_phi` (and imagination projection), keeping total trainable parameter counts within ~2–5% of Agent A (strictly < 10%, verified and logged on startup). The EMA target encoder `f_theta_bar` has no gradients and is not a trainable parameter set; both trainable and total buffer/parameter counts are logged.

12. **CPU vs GPU Compute Scaling & Shift-Invariant Temporal Embeddings**:
    - Both Agent A and Agent B use learned shift-invariant relative temporal positional bias (`rel_temporal_bias` per attention head over lags `0..K-1`) combined with block-causal episode-isolated attention masking. This ensures zero train/inference position mismatch between sliding-window rollout and chunked causal PPO updates (stride `K // 2` with `K // 2` causal warm-up steps), giving a ~4–6x PPO speedup with identical model expressivity.
    - Default full model config uses `d_model: 128, n_heads: 4` (matching Section 4, in `configs/full_gpu.yaml`). On CPU-only machines, `configs/experiment.yaml` uses `d_model: 48, n_heads: 4, ffn_mult: 3` (103,559 Transformer params vs 109,560 JEPA trainable params — 5.48% difference, well within `<10%`) so 3-seed runs + all 4 ablations + 500-seed evaluations complete reproducibly.

13. **Curriculum Warm-Up & POMDP Evaluation Policy**:
    - Empirically, a uniform 6-action random walk reaches the exit on `11x11` (0 enemies) in only ~1.5% of 150-step episodes (~8% in 300-step episodes), causing cold-start sparse-reward stalling. Adding a brief `7x7` (0 enemies, random hit rate ~30.5%) stage before `11x11 (0e) -> 11x11 (1e) -> 21x21 (3e)` — shared identically by both agents — allows smooth bootstrapping, and `CurriculumManager` enforces at least `max_steps + rollout_steps` per-env steps and `>= 64` completed episodes per stage to prevent early-winner selection bias.
    - Evaluation samples from the learned stochastic policy (`deterministic=False`, identical for both agents), which is standard in finite-memory POMDP navigation where deterministic `argmax` policies can oscillate indefinitely in symmetric corridors.
