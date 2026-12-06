# Experimental Results: Pure Transformer vs JEPA in 2D Maze Survival

## Setup & Fairness Verification

- **Config:** `configs/experiment.yaml` (3 seeds: `[0, 1, 2]`, shared PPO hyperparameters, shared 4-stage curriculum, identical observations and rewards)
- **Environment Settings:** `21x21` maze, `3` enemies, `6` hidden guns, `800` max steps before timeout.
- **Compute Budget:** Pure Transformer = `163,840` env steps (`749.5 +/- 0.7s` wall-clock, `219` steps/s); JEPA = `163,840` env steps (`1361.7 +/- 1.1s` wall-clock, `120` steps/s), with JEPA using `1.00x` as many env steps.
- **Evaluation Protocol:** 500 unseen maze seeds (`21x21`, 3 enemies, 6 guns, 800 max steps) per seed checkpoint, plus 100 unseen seeds each on `11x11 (0e)` and `11x11 (1e)` curriculum stages.
- **Trainable Parameters:** Pure Transformer = `103,559`, JEPA = `109,560` (relative difference = `5.48%`, within the `<10%` fairness bound; JEPA EMA target encoder is stop-gradient and non-trainable).

---

## 1. Main Head-to-Head Comparison (500 Unseen 21x21 Mazes)

| Metric | Random | Pure Transformer (Agent A) | JEPA (Agent B) | BFS Oracle (Upper Bound) | Better / Delta (B - A) |
|---|---:|---:|---:|---:|---|
| **Success Rate** | 0.0% | 1.9% +/- 0.2% | 1.5% +/- 0.4% | 76.2% | Within noise (-0.4 pp) |
| **Death Rate** | 77.8% | 82.3% +/- 1.9% | 82.9% +/- 1.4% | 23.8% | Within noise (+0.6 pp) |
| **Timeout Rate** | 22.2% | 15.8% +/- 2.1% | 15.6% +/- 1.0% | 0.0% | Within noise (-0.2 pp) |
| **Mean Return** | -7.22 | -6.49 +/- 0.04 | -6.59 +/- 0.02 | +5.95 | Transformer (-0.102) |
| **Enemies Killed / Ep** | 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.04 | Within noise (+0.000) |
| **Guns Picked Up / Ep** | 0.12 | 0.11 +/- 0.02 | 0.10 +/- 0.01 | 0.04 | Within noise (-0.013) |
| **Gun Rate (0 / 1 / 2+)** | 88% / 11% / 1% | 90% / 9% / 1% | 91% / 7% / 1% | 96% / 4% / 0% | — |
| **Death Cause (Coll / Swap / TO)** | 67% / 11% / 22% | 71% / 11% / 16% | 71% / 12% / 16% | 24% / 0% / 0% | — |
| **Steps to Exit (Wins)** | N/A | 396.7 +/- 58.1 | 436.6 +/- 41.3 | 64.2 | Within noise (+39.957) |

### Curriculum Stage Generalization (100 Unseen Seeds Each)

| Setting | Random | Pure Transformer (163k steps) | JEPA (163k steps) | BFS Oracle | Better / Delta (B - A) |
|---|---:|---:|---:|---:|---|
| **`11x11`, 0 Enemies (Success)** | 10.0% | 60.3% +/- 5.7% | 55.7% +/- 0.5% | 100.0% | Within noise (-4.7 pp) |
| **`11x11`, 0 Enemies (Return)** | -2.42 | 3.72 +/- 0.67 | 3.26 +/- 0.04 | +9.79 | Within noise (-0.460) |
| **`11x11`, 1 Enemy (Success)** | 1.0% | 11.3% +/- 0.5% | 9.0% +/- 2.2% | 73.0% | Transformer (-2.3 pp) |
| **`11x11`, 1 Enemy (Return)** | -5.47 | -3.80 +/- 0.10 | -4.23 +/- 0.30 | +6.11 | Transformer (-0.433) |

![Learning Curves](learning_curves.png)

![Evaluation Comparison](eval_comparison.png)

---

## 2. Generalization Stress Tests (128 Unseen Seeds Each)

| Stress Test | Pure Transformer Success | JEPA Success | BFS Oracle Success | Better / Delta (B - A) |
|---|---:|---:|---:|---|
| `maze_31x31` | 0.8% +/- 1.1% | 0.5% +/- 0.7% | 93.8% | Within noise (-0.3 pp) |
| `enemy_speed_2x` | 1.0% +/- 0.4% | 0.8% +/- 0.0% | 57.8% | Within noise (-0.3 pp) |
| `enemies_4` | 0.3% +/- 0.4% | 0.8% +/- 0.6% | 62.5% | Within noise (+0.5 pp) |
| `no_guns` | 0.3% +/- 0.4% | 0.8% +/- 1.1% | 69.5% | Within noise (+0.5 pp) |

![Stress Tests](stress_tests.png)

---

## 3. Ablation Studies

*(Ablation variants trained for `49,152` env steps on seed 0 and evaluated on `200` unseen unshaped `21x21` mazes; base rows show 3-seed main runs for reference.)*

| Variant | Success Rate | Death Rate | Mean Return | Enemies Killed | Wall Time (s) |
|---|---:|---:|---:|---:|---:|
| Pure Transformer (Main Base, K=16, No Shaping) | 1.9% | 82.3% | -6.49 | 0.00 | 749.5 |
| Ablation 3: Transformer K=32 | 2.5% | 83.0% | -6.31 | 0.00 | 407.8 |
| Ablation 4a: Transformer + Potential Shaping (`--shaping`) | 0.0% | 54.0% | -7.56 | 0.00 | 141.6 |
| JEPA (Main Full: Temporal + Spatial Masking) | 1.5% | 82.9% | -6.59 | 0.00 | 1361.7 |
| Ablation 1: JEPA Without Spatial Masking | 2.0% | 79.0% | -6.40 | 0.00 | 228.6 |
| Ablation 2: JEPA Frozen Representation (`--freeze_encoder`) | 3.5% | 79.5% | -6.25 | 0.00 | 228.6 |
| Ablation 4b: JEPA + Potential Shaping (`--shaping`) | 0.0% | 60.0% | -7.61 | 0.00 | 185.5 |

![Ablations](ablations.png)

---

## 4. JEPA Diagnostics & Linear Representation Probes

| Diagnostic / Linear Probe (Test Episodes) | Pure Transformer | JEPA | Comparison |
|---|---:|---:|---|
| **Enemy Visible Classification Acc** | 83.3% +/- 2.2% | 85.2% +/- 4.1% | Within noise (+1.9 pp) |
| **Nearest Enemy Relative Pos (R^2)** | -0.181 +/- 0.054 | -0.268 +/- 0.135 | Within noise (-0.086) |
| **Ammo Count Classification Acc** | 99.7% +/- 0.2% | 100.0% +/- 0.0% | JEPA (+0.3 pp) |
| **Latent Effective Rank** | 5.9 +/- 1.2 | 9.6 +/- 0.8 | JEPA (+3.679) |
| **JEPA Latent Per-Dim Std (Mean / Min)** | — | 0.511 (min 0.328) | No collapse (all dims active) |

![JEPA Diagnostics](jepa_diagnostics.png)

---

## 5. Plain-English Takeaways & Diagnosis

1. **Clear Learning on Unseen Curriculum Mazes (`11x11`):** Both agents decisively beat Random (`60.3%` Transformer and `55.7%` JEPA vs `10.0%` Random without enemies; `11.3%` Transformer and `9.0%` JEPA vs `1.0%` Random with a chasing enemy) at `163,840` (Transformer) vs `163,840` (JEPA) env steps.
2. **Main `21x21` Benchmark (500 Unseen Seeds, `6` guns, `800` max steps):** Pure Transformer achieved `1.9% +/- 0.2%` success (return `-6.49 +/- 0.04`) and JEPA achieved `1.5% +/- 0.4%` success (return `-6.59 +/- 0.02`), vs Random `0.0%` (`-7.22`) and BFS Oracle `76.2%` (`+5.95`). Success difference is `-0.4` pp (within multi-seed noise of `+/-0.5` pp); return delta is `-0.10` (`+/-0.05`).
3. **Gun Discovery & Combat Dynamics:** With `6` hidden guns and `800` max steps, gun pickup rate averaged `0.11`/ep (Transformer) and `0.10`/ep (JEPA), with `0.00` and `0.00` enemy kills/ep.
4. **Compute vs Throughput Trade-Off:** With matched trainable parameters (`5.5%` difference), JEPA runs at `120` steps/s vs Transformer's `219` steps/s (`1.82x` slower per step due to EMA target encoding and temporal/spatial predictor passes).
5. **JEPA Collapse Check & Representation Quality:** JEPA's latent prediction loss decreased smoothly (`0.492 -> 0.084`) with zero representation collapse (mean latent std `0.511`, min per-dim std `0.328`). Linear probes confirm both agents encode ammo (`100.0%` JEPA vs `99.7%` Transformer) and enemy visibility (`85.2%` JEPA vs `83.3%` Transformer), with latent effective rank `9.6 +/- 0.8` (JEPA) vs `5.9 +/- 1.2` (Transformer).
6. **Ablations & Side-by-Side Replays:** Freezing JEPA's representation from RL gradients (`--freeze_encoder`) achieved `3.5%` on `21x21` in 49k steps, while removing spatial masking achieved `2.0%`. Potential-based shaping (`--shaping`) changed death rate to `54.0%` (Transformer) and `60.0%` (JEPA). Split-screen fog-of-war replays are saved at `results/side_by_side_replay.gif` and `results/jepa_win_21x21.gif`.

### Reproducing Plots & Summary

```bash
python -m src.eval.run_suite --regenerate_only
```
