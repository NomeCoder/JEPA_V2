# Codebase Map (`JEPA_V2`, Baseline Commit `74e109b`)

This document maps the verified locations and APIs of every component in `JEPA_V2` prior to implementing the `11x11 / 1 enemy` Option B study.

---

## 1. Maze Generator & Environment

- **`src/env/maze.py`**
  - `generate_maze(size, loop_wall_removal_prob, rng)`: Deterministic randomized DFS carving odd-dimensioned `(size, size)` grids (start `(1, 1)`, exit `(size - 2, size - 2)`, solid outer walls) followed by internal loop wall removal (`p = 0.10`).
  - `bfs_distances(grid, sources)`, `bfs_shortest_path(grid, start, goal)`, `floor_degree(grid, r, c)`: BFS shortest-path utilities.
  - `place_guns(grid, start, exit_pos, num_guns, min_dist_from_start, rng)`: Deterministic 4-tier gun placement prioritizing off-path dead ends and side alcoves.
- **`src/env/enemies.py`**
  - `Enemy` dataclass, `spawn_enemies(...)`, `step_enemies(grid, enemies, target_positions, detection_range, rng)`: Enemies chase via BFS shortest path within `detection_range`, else patrol randomly.
- **`src/env/game_env.py`**
  - `RewardConfig`: `exit=+10.0`, `death=-5.0`, `gun_pickup=+1.0`, `enemy_kill=+2.0`, `pvp_kill=+2.0`, `step=-0.01`, `shaping=False`, `shaping_coef=0.5`.
  - `EnvConfig`: `maze_size=21`, `num_enemies=3`, `enemy_detection_range=8`, `enemy_speed=0.5`, `num_guns=6`, `bullets_per_gun=2`, `gun_visible_radius=2`, `min_gun_dist_from_start=4`, `bullet_range=8`, `obs_window=9`, `include_bullet_trace=True`, `max_steps=800`. `obs_channels` returns `6` (wall, floor, enemy, gun, exit, bullet_trace); `scalar_dim` returns `12`.
  - `_build_observation(...)`: Builds `(obs_channels, 9, 9)` egocentric window + `12`-D scalar vector. Note: on `11x11` (interior `9x9`), a `9x9` egocentric window covers the entire interior from the center and ~31% from corners, making `11x11` mildly partially observable.
  - `MazeSurvivalEnv(gym.Env)`: Single-agent Gymnasium environment with 6 discrete actions (`UP=0, DOWN=1, LEFT=2, RIGHT=3, SHOOT=4, STAY=5`), hitscan shooting, automatic gun pickup, collision & swap death, timeout truncation.
  - `SharedMazeEnv`: Optional 2-agent PvP shared-map arena.
- **`src/env/vec_env.py`**
  - `VecMazeEnv(num_envs, config, seed)`: Vectorized wrapper managing `num_envs` `MazeSurvivalEnv` instances with auto-reset and live `update_config(...)` for curriculum transitions.

---

## 2. Curriculum & Stage Promotion Logic

- **`src/train/curriculum.py`**
  - `CurriculumStage`: `name, maze_size, num_enemies, num_guns, max_steps, advance_success_threshold`.
  - `CurriculumManager`: Tracks `stage_idx`, `updates_in_stage`, `steps_in_stage`, `episodes_in_stage`, and `recent_wins` (`deque(maxlen=window_episodes)`).
  - `maybe_advance(rollout_steps, num_envs)`: Enforces anti-selection-bias safeguards (`updates_in_stage >= min_updates_per_stage`, `steps_in_stage >= current_stage.max_steps + rollout_steps`, `episodes_in_stage >= max(window_episodes, num_envs)`, `len(recent_wins) == window_episodes`) before checking `rolling_success_rate >= advance_success_threshold`. Stops at `is_final_stage`.

---

## 3. Four Parameter-Matched Model Families (Zero CNN, Zero RNN)

- **`src/agents/tokenizer.py`**
  - `PatchTokenizer`: Splits `(obs_channels, 9, 9)` into `9` non-overlapping `3x3` linear patches + `1` scalar/summary token (`10` tokens/step) with learned spatial embeddings and learned shift-invariant relative temporal attention bias (`rel_temporal_bias`) with block-causal, episode-isolated masking.
  - `PreLNTransformerBlock`: Standard Pre-LN Multi-Head Self-Attention + GELU FFN.
- **`src/agents/heads.py`**
  - `ActorCriticHeads`: 2-layer MLP policy logits (`6`) and scalar value head.
- **`src/agents/transformer_agent.py`**
  - `PureTransformerAgent`: **Arm 1 (Pure Transformer)** (`4` Pre-LN layers, `d_model=48`, `n_heads=4`, `ffn_mult=3`, `103,559` trainable params at 6 channels) and **Arm 2 (Transformer + VICReg-only)** when `use_vicreg_aux=True` (adds `compute_vicreg_loss` with `gamma_std=0.5`, `var_weight=0.1`, `cov_weight=0.01`; identical `103,559` params).
- **`src/agents/jepa_agent.py`**
  - `JEPAContextEncoder`, `JEPAPredictor`, `JEPAAgent`: **Arm 3 (JEPA-joint)** (`3`-layer context encoder + stop-gradient cosine-EMA target encoder + `1`-layer predictor `ffn_mult=2` with `H=4` temporal prediction, `2x2` spatial block masking, VICReg, and 1-step parallel counterfactual imagination; `109,560` trainable params at 6 channels, `+5.48%`) and **Arm 4 (JEPA PPO-detached)** when `stop_rl_grad_to_encoder=True` (encoder/predictor train via `L_jepa` only, zero PPO gradients via `torch.no_grad()` + `.detach()`).
- **`src/agents/factory.py`**
  - `build_agent(cfg, agent_type, env_cfg)`, `load_checkpoint(ckpt_path, device)`, `ObsHistoryBuffer`.
- **`src/agents/baselines.py`**
  - `RandomAgent` and full-map `ScriptedBFSAgent` (BFS Oracle).

---

## 4. PPO Training Loop & Checkpointing

- **`src/train/ppo.py`**
  - `train_ppo(cfg, agent_type, seed, output_dir, resume_path, device_str)`: Vectorized rollout collection (`64` envs × `128` steps = `8,192` steps/update), GAE (`gamma=0.99, gae_lambda=0.95`), chunked causal PPO updates (`stride = K // 2`), auxiliary VICReg/JEPA losses, cosine LR schedule over `num_updates`, periodic held-out evaluation (`quick_eval_agent`), CSV + TensorBoard logging, and checkpointing (`best.pt`, `latest.pt`, `ckpt_49k.pt`).
  - Note on resume: baseline `74e109b` restores `model`, `optimizer`, `curriculum_state`, `update`, `global_step`, `best_eval_sr`, and `wall_time_sec`, but does **not** yet save/restore RNG states (`torch`/`numpy`/`random`), `vec_env` state, or `history_buf`/`prefix_*` tapes. (To be upgraded for exact resume equivalence.)
- **`src/train/train.py`**
  - CLI wrapper supporting `--config`, `--agent`, `--seed`, `--output_dir`, `--resume`, `--device`, `--total_timesteps`, `--vicreg_only`, `--detach_encoder`/`--freeze_encoder`, `--no_imagination`, `--no_ema`, `--no_spatial_masking`, `--shaping`, `--no_curriculum`, `--context_len`.

---

## 5. Evaluation, Probes & Statistical Tests

- **`src/eval/evaluate.py`**: `evaluate_baseline`, `evaluate_checkpoint`, `_summarize_episodes`.
- **`src/eval/stats.py`**: `wilson_ci`, `mcnemar_exact_p`, `paired_bootstrap_ci`, `exact_permutation_test`, `evaluate_checkpoint_detailed` (fixed `policy_rng_seed=2026`, returns per-episode records + Wilson CIs), `measure_ppo_jepa_gradient_cosine`.
- **`src/eval/probes.py`**: `run_linear_probes` (episode-level 70/30 split, majority baselines, F1/AUROC, in-view/out-of-view enemy pos $R^2$, BFS exit distance $R^2$/MAE, random-init floor).
- **`src/eval/stress_tests.py`**: `STRESS_CONFIGS` (`maze_31x31`, `enemy_speed_2x`, `enemies_4`, `no_guns`), `run_stress_tests`.
- **`src/eval/run_revision_eval.py`**: 5-seed evaluation runner and revision figure generator (`results/revision_results.json`, `results/rev_*.png`).

---

## 6. Configs

- `configs/experiment.yaml`: Current 5-seed `21x21` (6 guns, 800 steps) CPU config (`163,840` steps, 4-stage curriculum).
- `configs/full_gpu.yaml`: `d_model=128`, `1M`-step GPU config.
- `configs/env.yaml`, `configs/curriculum.yaml`, `configs/ppo.yaml`, `configs/transformer.yaml`, `configs/jepa.yaml`, `configs/smoke.yaml`.
