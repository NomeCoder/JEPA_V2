# Pre-Registration: `11x11 / 1 Enemy` Target Study (`JEPA_V2`)

- **Date Locked:** 2026-12-07 (prior to launching Phase 2)
- **Baseline Repo Commit:** `74e109b`
- **Phase 1 Setup Commit:** `e19024e`
- **Locked Config File:** `configs/target_11x11_1e.yaml`
- **Deviations Log:** `docs/DEVIATIONS.md` (documents Deviation 1 and Deviation 2, including the pre-pilot Option B upgrades)

> **Immutability Rule:** This document is committed **before** launching any Phase 2 training run (`seeds 0..9`). It must not be modified afterward except to append dated operational notes at the bottom.

---

## 1. Study Design & Locked Configuration

### 1.1 Environment & Observability
- **Target task:** `11x11` odd-dimensioned DFS maze (`9x9` interior, `loop_wall_removal_prob = 0.10`), `1` enemy (`enemy_speed = 0.5`, `enemy_detection_range = 5`), `4` hidden guns (`bullets_per_gun = 2`, `gun_visible_radius = 4`, `min_gun_dist_from_start = 4`, `bullet_range = 8`), `T_max = 450`.
- **Observation format:** Egocentric `9x9x7` grid (`walls`, `exit`, `enemies`, `guns`, `player`, `bullet_trace`, `visited_this_episode`) plus 6-dim scalar vector `(facing_onehot[4], ammo_norm, step_frac)`.
  - *Mild partial observability disclosure:* On an `11x11` maze (`9x9` interior), the `9x9` egocentric window covers the entire interior from the center `(5, 5)` and ~31% from a corner. Thus this target is mildly partially observable rather than heavily fogged.
- **Rewards (100% sparse, unchanged):** `exit = +10.0`, `death = -5.0`, `gun_pickup = +1.0`, `enemy_kill = +2.0`, `step = -0.01`, `shaping = false`.

### 1.2 Three-Stage Curriculum (Target Is Final Stage)

| Stage | Grid | Enemies | Guns | `T_max` | Advance Threshold |
|---|---:|---:|---:|---:|---|
| 0 | `7x7` | 0 | 2 | 200 | `>= 75%` rolling 64-ep SR |
| 1 | `11x11` | 0 | 3 | 400 | `>= 55%` rolling 64-ep SR |
| 2 (**TARGET**) | `11x11` | 1 | 4 | 450 | Never promoted (`1.01`) |

Promotion safeguards: minimum `3` PPO updates per stage, minimum `T_max + L_rollout` per-env steps, full 64-episode rolling window.

### 1.3 Arms, Architectures & Verified Parameter Parity
All four arms are strictly non-convolutional and non-recurrent (`d_model = 48`, `context_len = 16`, `patch_size = 3`, `n_heads = 4`), differing only in the pre-registered representation objective:
1. `transformer` — Pure Transformer (PPO only): **`103,991`** trainable parameters
2. `transformer_vicreg` — Transformer + VICReg (`var_w = 0.1`, `cov_w = 0.01`, `std_target = 0.5`): **`103,991`** trainable parameters
3. `jepa_joint` — JEPA (EMA target encoder + action-conditioned `H=4` latent predictor + spatial block masking + VICReg, PPO gradients flow into encoder): **`109,992`** trainable parameters (`+5.46%` relative to Pure Transformer)
4. `jepa_detached` — JEPA PPO-detached (`stop_rl_grad_to_encoder = true`, encoder trained solely by JEPA + VICReg): **`109,992`** trainable parameters (`+5.46%`)

*(Note: Relative to the earlier 6-channel study's `103,559` / `109,560`, adding the 7th egocentric `visited` channel adds `9 * 48 = +432` weights identically to `PatchTokenizer.patch_proj` in all 4 arms.)*

### 1.4 Training Budget & Checkpoints
- **Grid:** `4 arms x 10 independent seeds (0..9) = 40 runs`.
- **Budget per run:** `1,015,808` environment steps (`124` updates x `64` envs x `128` rollout steps = `8,192` steps/update).
- **PPO hyperparameters:** `lr = 5e-4 -> 5e-5` (cosine over all 124 updates), `gamma = 0.99`, `gae_lambda = 0.95`, `clip_coef = 0.2`, `ent_coef = 0.015`, `vf_coef = 0.5`, `max_grad_norm = 0.5`, `update_epochs = 2`, `minibatch_size = 512`.
- **Saved checkpoints:** `ckpt_upd20.pt` (`163,840` steps, paper continuity), `ckpt_upd62.pt` (`507,904` steps), `ckpt_upd124.pt` (`1,015,808` steps, final), plus rolling `latest.pt` every update for exact resume.
- **Execution hardware:** Google Colab GPU (`--device cuda`) using the exact same code, config, and RNG seeds (`0..9`), with exact per-update checkpoint persistence to Google Drive. Every run records git commit hash, full config, parameter count, and package versions.

---

## 2. Evaluation Protocol (Phase 3)

All evaluations use identical unseen maze seeds across all arms and checkpoints, fixed stochastic policy sampling (`deterministic = False`, policy RNG seed `2026`), plus a deterministic argmax check (`deterministic = True`) on the primary target task at the final checkpoint. Every benchmark also includes `Random` and full-map `BFS Oracle` reference rows on the exact same seeds.

Evaluate checkpoints `upd20` (`164k`), `upd62` (`508k`), and `upd124` (`1.016M`) for every `(arm, seed)`:
1. **Primary (`target_11x11_1e`):** `11x11`, 1 enemy, 4 guns, `T_max = 450` — **200 unseen seeds** (`500,000..500,199`) per training seed (plus deterministic `argmax` check at `upd124`).
2. **Retention (`retention_11x11_0e`):** `11x11`, 0 enemies, 3 guns, `T_max = 400` — **100 unseen seeds** (`600,000..600,099`) per training seed.
3. **Zero-shot Transfer 1 (`transfer_15x15_1e`):** `15x15`, 1 enemy, 4 guns, `T_max = 550` — **100 unseen seeds** (`700,000..700,099`) per training seed.
4. **Zero-shot Transfer 2 (`transfer_21x21_3e`):** `21x21`, 3 enemies, 6 guns, `T_max = 800` — **300 unseen seeds** (`800,000..800,299`) per training seed.

---

## 3. Pre-Registered Statistical Analysis

### 3.1 Unit of Replication & Primary Inference
- **The training seed is the unit of replication (`n = 10` per arm).**
- **Primary metric:** Per-seed unseen success rate on the target task (`11x11 / 1e`, 200 unseen mazes) at the final checkpoint (`upd124`, `1,015,808` steps). Per-seed mean return is reported alongside it.
- **Primary significance level:** `alpha = 0.05` (two-sided), with **Holm-Bonferroni step-down correction** across primary pairwise comparisons. Both raw and Holm-adjusted p-values will be reported.
- **Primary tests:**
  1. **Exact two-sample permutation test** over the `n = 10` vs `n = 10` independent seed-level means (`C(20, 10) = 184,756` exact permutations; arms are treated as independent runs, not paired by seed).
  2. **Seed-level bootstrap 95% CIs** (`10,000` resamples, RNG seed `2026`) for each arm mean and each pairwise difference in means (`arm_A - arm_B`).
  3. **Effect sizes:** Difference in seed-level means (percentage points) and **Cliff's delta** (`delta in [-1, 1]`).

### 3.2 Collapse Metric & Test
- **Collapse definition:** A training seed is classified as **collapsed** if its final-checkpoint (`upd124`) unseen target success rate is strictly below `50%` of that same seed's peak Stage 2 rolling training success rate (`final_target_sr < 0.5 * peak_stage2_rolling_sr`), where `peak_stage2_rolling_sr` is computed strictly after Stage 2 onset with a full 64-episode rolling window and a minimum floor `peak_stage2_rolling_sr >= 0.05` (so a seed stuck at random floor from onset is not vacuously called a collapse; raw unfloored counts will also be reported for transparency).
- **Collapse comparison:** Pairwise two-sided **Fisher's exact test** on the `2x2` collapsed / non-collapsed seed counts (`n = 10` per arm), with Holm correction across the 3 H1 comparisons (`transformer` vs each regularized arm).

### 3.3 Secondary Statistics (Non-Headline Only)
- Pooled-episode counts (`2,000` episodes/arm on primary target), Wilson 95% CIs, exact McNemar's test, and paired episode-return bootstrap CIs will be computed and **explicitly labeled as secondary pooled-episode (non-independent) diagnostics**. They will not be used as headline inferential claims.

---

## 4. Pre-Registered Hypotheses

Each hypothesis will be judged explicitly in `results/target_11x11_1e/RESULTS.md` as **Supported**, **Partially Supported**, or **Not Supported**, using seed-level primary statistics first:

- **H1 (Stability):** Unregularized `transformer` has a higher collapse rate on the target task than `transformer_vicreg`, `jepa_joint`, and `jepa_detached` (tested via Fisher's exact test with Holm correction across the 3 pairs, `alpha = 0.05`).
- **H2 (Regularizer vs. Prediction):** `transformer_vicreg` is statistically indistinguishable from `jepa_joint` and `jepa_detached` on seed-level target-task success at `upd124` (exact two-sample permutation test, Holm-adjusted `p >= 0.05`, accompanied by seed-level bootstrap 95% CIs on the pairwise difference to show the magnitude of any plausible effect).
- **H3 (Detachment):** `jepa_detached` achieves lower final JEPA loss and higher final latent effective rank than `jepa_joint` (seed-level exact two-sample permutation test across the 10 seeds), with no statistically significant difference in seed-level target-task success at `upd124`.
- **H4 (Learning the Task):** At least one arm reaches `>= 35%` rolling success on the target task by the final checkpoint (`upd124`, evaluated on arm-mean final rolling SR across the 10 seeds; individual seed counts crossing `>= 35%` and unseen target SR will also be reported). Also record whether any arm achieves a non-zero enemy-kill rate on unseen target episodes.
- **H5 (Instability Is Transient):** `transformer`'s seed-level target-task success gap relative to the regularized arms (`mean_reg - mean_transformer`) shrinks between `upd62` (`507,904` steps) and `upd124` (`1,015,808` steps).

---

## 5. Seed-Handling & Anti-Tuning Rules

1. **No mid-run tuning:** No changes to rewards, curriculum thresholds, hyperparameters, or architectures during Phase 2 or Phase 3.
2. **No seed dropping or replacement:** All 10 seeds (`0..9`) per arm must be included in every summary and statistical test. The only permissible exception is a hardware/runtime crash or numerical NaN, in which case the **exact same seed** must be resumed or rerun from scratch and logged below as a dated note.
3. **Archival integrity:** All prior `21x21` 5-seed paper configs, checkpoints, tables, and figures remain untouched; all new artifacts are written strictly under `checkpoints/target_11x11_1e/` and `results/target_11x11_1e/`.

---

## 6. Dated Operational Notes (Append-Only)

*(None yet.)*
