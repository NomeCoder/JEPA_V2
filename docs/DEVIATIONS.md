# Protocol & Environment Deviations Log

All post-hoc environment and protocol changes relative to the initial codebase are recorded here chronologically for full scientific transparency.

---

## Deviation 1 — Relaxing Initial `21x21` Difficulty (2026-12-06, Commit `768b3f8`)
- **Change:** Increased target `21x21` hidden guns from `2 -> 6` and timeout horizon from `400 -> 800` (with proportional curriculum scaling).
- **Motivation:** Under the initial `2`-gun / `400`-step 3-seed study, both Pure Transformer and JEPA picked up only `0.03–0.04` guns/episode, timed out in `23–24%` of episodes, and achieved only `0.9%` zero-shot `21x21` success.
- **Archive:** Original 3-seed results are preserved in the paper Appendix (`Table V`) and commit `3946162`.

---

## Deviation 2 — Re-Targeting to `11x11 / 1 Enemy` + Option B Observability/Enemy Upgrades (2026-12-07, Pre-Pilot)
- **Change:** Created a new, separate study config (`configs/target_11x11_1e.yaml`) without overwriting any existing configs, checkpoints, or paper results:
  1. **Target task re-targeted to `11x11 / 1 enemy`:** Removed Stage 3 (`21x21`) from training curriculum so Stage 2 (`11x11`, 1 enemy, 4 guns, `T_max = 450`) is the final training target (`1,015,808` steps / 124 updates, `n = 10` seeds), keeping `15x15` and `21x21` strictly as zero-shot transfer evaluations.
     - *Motivation:* In the 5-seed `74e109b` study, all arms stayed at the floor (`1.1%–2.3%`, `0.00` enemy kills) on `21x21` because none cleared Stage 2's `35%` promotion threshold, whereas clear cross-arm differences appeared on `11x11`.
     - *Observability note:* On `11x11` (interior `9x9`), the `9x9` egocentric window covers the full interior from center `(5, 5)` and ~31% from corners, making this target mildly partially observable.
  2. **User-approved Option B upgrades (applied identically to all 4 arms before Phase 1 pilot & pre-registration):**
     - `include_visited_channel: true` — adds a 7th egocentric grid channel (`obs_channels = 7`) marking tiles visited during the current episode within the `9x9` window, addressing 16-step corridor-forgetting amnesia for all non-recurrent Transformers equally without adding recurrence or global map access.
     - `enemy_detection_range: 5` (down from `8`) — prevents the BFS-chasing enemy from locking on across the entire `11x11` interior from Step 1, restoring genuine patrol vs. chase dynamics.
     - `gun_visible_radius: 4` (up from `2`) — makes uncollected guns visible anywhere inside the `9x9` egocentric observation window so agents can spot nearby guns and learn combat (`SHOOT`).
     - Rewards remain 100% sparse and unchanged (`exit=+10, death=-5, gun_pickup=+1, enemy_kill=+2, step=-0.01, shaping=false`).
  3. **Exact Parameter Count Impact of 7th Channel:**
     - Adding 1 grid channel adds `9 * 48 = +432` weights to `PatchTokenizer.patch_proj` identically across all 4 arms:
       - Pure Transformer & Transformer+VICReg: `103,559 -> 103,991` trainable parameters.
       - JEPA-joint & JEPA PPO-detached: `109,560 -> 109,992` trainable parameters (`+5.46%` relative parity, well within `<10%`).
