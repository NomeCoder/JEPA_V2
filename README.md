# Transformer vs JEPA Agents in a 2D Maze Survival Game

A complete, reproducible reinforcement learning research project comparing a **Pure Transformer** policy (Agent A, trained with PPO only) head-to-head against a **Joint-Embedding Predictive Architecture (JEPA)** agent (Agent B, trained with PPO + action-conditioned latent future prediction and spatial block masking, with **zero observation reconstruction**) in a partially observable 2D maze survival game.

## Research Question

Does adding a JEPA latent-world-model objective (EMA target encoder + action-conditioned future latent predictor + spatial block masking in representation space) improve sample efficiency, generalization to unseen mazes and stress tests, and survival over a parameter-matched Pure Transformer of equal compute?

---

## Repository Tour

```text
.
├── papers/
│   └── 2606.00133v1.pdf          # Attached World Models & JEPA survey (Zidan et al., 2026)
├── docs/
│   ├── assumptions.md            # Implementation plan & all configurable design assumptions
│   └── jepa_notes.md             # Faithful JEPA formulation & grid-world RL adaptations
├── configs/
│   ├── env.yaml                  # Maze, enemies, hidden guns, observations, and rewards
│   ├── ppo.yaml                  # Shared PPO hyperparameters
│   ├── transformer.yaml          # Agent A (Pure Transformer, d_model=128)
│   ├── jepa.yaml                 # Agent B (JEPA, parameter-matched within <10%)
│   ├── curriculum.yaml           # Shared 3-stage curriculum (11x11 0e -> 11x11 1e -> 21x21 3e)
│   ├── smoke.yaml                # ~1-minute end-to-end CPU smoke test config
│   ├── experiment.yaml           # Multi-seed CPU/GPU reproducible benchmark config
│   └── full_gpu.yaml             # Full d_model=128 1M-step GPU config
├── src/
│   ├── env/
│   │   ├── maze.py               # Deterministic DFS maze generator + loops + hidden gun placement
│   │   ├── enemies.py            # BFS-chase / random-patrol enemy AI
│   │   ├── game_env.py           # Gymnasium MazeSurvivalEnv + optional SharedMazeEnv (PvP)
│   │   └── vec_env.py            # Fast vectorized headless environment (64+ parallel envs)
│   ├── agents/
│   │   ├── tokenizer.py          # Non-CNN 3x3 PatchTokenizer + Pre-LN Transformer blocks
│   │   ├── heads.py              # Actor-Critic heads
│   │   ├── transformer_agent.py  # Agent A: Pure Transformer (no CNN, no RNN)
│   │   ├── jepa_agent.py         # Agent B: JEPA context/EMA target encoders + predictor + imagination
│   │   ├── factory.py            # Unified builder, checkpoint loader, sliding-window buffer
│   │   └── baselines.py          # Random agent & omniscient scripted BFS oracle
│   ├── train/
│   │   ├── curriculum.py         # Rolling success-rate curriculum manager
│   │   ├── ppo.py                # Chunked causal PPO + JEPA training loop (TB + CSV + ckpts)
│   │   └── train.py              # Main training CLI
│   ├── eval/
│   │   ├── evaluate.py           # 500 unseen maze seeds evaluation
│   │   ├── stress_tests.py       # 31x31, 2x enemy speed, 4 enemies, no-gun stress tests
│   │   ├── probes.py             # Linear probes (enemy visibility/pos, ammo) & collapse check
│   │   └── run_suite.py          # One-command full experiment + plot/summary generator
│   └── viz/
│       ├── renderer.py           # Pygame renderer with HUD, bullet traces & fog-of-war
│       ├── play_human.py         # Interactive keyboard play mode
│       ├── replay.py             # GIF / MP4 replay recorder
│       └── side_by_side.py       # Split-screen Agent A vs Agent B viewer on identical seeds
├── tests/
│   ├── test_env.py               # Maze solvability, gun visibility, swap/collision, shooting, determinism
│   └── test_agents.py            # Zero CNN/RNN check, <10% param parity, JEPA EMA/no-collapse, viz
├── results/                      # Generated plots, experiment_results.json, replay GIF, summary.md
├── requirements.txt              # Pinned Python dependencies
└── pyproject.toml                # Pytest configuration
```

---

## Installation

Python 3.10+ is required.

```bash
pip install -r requirements.txt
```

Verify the environment and architecture tests:

```bash
pytest -v
```

---

## Quick Commands

### 1. Play Manually (Human Mode)
```bash
python -m src.viz.play_human --seed 42 --size 21 --fog
```
Controls: Arrow keys / WASD to move & aim, `Space` to shoot, `.` / `E` to stay, `F` to toggle fog of war (`9x9` observation window), `R` reset, `N` next seed.

### 2. Quick ~1-Minute Smoke Tests
```bash
python -m src.train.train --config configs/smoke.yaml --agent transformer
python -m src.train.train --config configs/smoke.yaml --agent jepa
```

### 3. Train Individual Agents & Ablations
```bash
# Main agents (same config, same seed)
python -m src.train.train --config configs/experiment.yaml --agent transformer --seed 0
python -m src.train.train --config configs/experiment.yaml --agent jepa --seed 0

# Ablations
python -m src.train.train --config configs/experiment.yaml --agent jepa --no_spatial_masking --seed 0
python -m src.train.train --config configs/experiment.yaml --agent jepa --freeze_encoder --seed 0
python -m src.train.train --config configs/experiment.yaml --agent transformer --context_len 32 --seed 0
python -m src.train.train --config configs/experiment.yaml --agent jepa --shaping --seed 0

# Disable curriculum or resume from checkpoint
python -m src.train.train --config configs/experiment.yaml --agent jepa --no_curriculum
python -m src.train.train --config configs/experiment.yaml --agent jepa --resume checkpoints/exp/jepa_seed0/latest.pt
```

### 4. Side-by-Side Split-Screen Visualization & Replay Recording
```bash
# Live split-screen comparison on identical maze seed
python -m src.viz.side_by_side --ckpt_a checkpoints/exp/transformer_seed0/best.pt --ckpt_b checkpoints/exp/jepa_seed0/best.pt --seed 100007 --fog

# Optional shared-map PvP stretch mode
python -m src.viz.side_by_side --ckpt_a checkpoints/exp/transformer_seed0/best.pt --ckpt_b checkpoints/exp/jepa_seed0/best.pt --seed 100007 --shared_map

# Headless GIF/MP4 replay recording
python -m src.viz.side_by_side --ckpt_a checkpoints/exp/transformer_seed0/best.pt --ckpt_b checkpoints/exp/jepa_seed0/best.pt --seed 100007 --fog --record results/side_by_side_replay.gif --headless
```

### 5. Run Full Evaluation Suite or Regenerate Plots & Summary
```bash
# Run full 3-seed comparison + 500-seed eval + 4 stress tests + 4 ablations + linear probes
python -m src.eval.run_suite --config configs/experiment.yaml --seeds 0 1 2

# Regenerate all plots and results/summary.md from saved results
python -m src.eval.run_suite --regenerate_only
```

### 6. Inspect TensorBoard Logs
```bash
tensorboard --logdir checkpoints/
```

---

## Results

Full tables, plots, stress tests, ablations, and diagnostic probes are in [results/summary.md](results/summary.md) (regenerable in one command via `python -m src.eval.run_suite --regenerate_only`).

### Headline Findings (5 Seeds `0..4`, Exact `163,840`-Step Parity, Matched Parameters Within 5.5%, `6` Guns / `800` Max Steps)

Full 5-seed paired statistics (Wilson 95% CIs, exact McNemar's test, paired bootstrap CIs, exact permutation tests), upgraded linear probes (majority baselines, F1/AUROC, BFS exit distance, random-encoder floor), and PPO-vs-JEPA gradient cosine measurements are saved in [results/revision_results.json](results/revision_results.json). A ready-to-run Google Colab GPU scaling notebook (`d_model=128`, `1M` steps) is provided in [notebooks/gpu_1m_scaling.ipynb](notebooks/gpu_1m_scaling.ipynb).

| Benchmark (Pooled across 5 Seeds) | Random | Pure Transformer | Transf. + VICReg | JEPA (Joint) | JEPA (PPO-Detached) | BFS Oracle |
|---|---:|---:|---:|---:|---:|---:|
| **`11x11` Unseen (0e, 500 eps)** | 10.0% | 32.0% `[28.1, 36.2]` | **58.4%** `[54.0, 62.6]` | 57.6% `[53.2, 61.9]` | 57.8% `[53.4, 62.1]` | 100.0% |
| **`11x11` Unseen (1e, 500 eps)** | 1.0% | 5.8% `[4.1, 8.2]` | **9.6%** `[7.3, 12.5]` | 7.4% `[5.4, 10.0]` | 9.4% `[7.1, 12.3]` | 73.0% |
| **`15x15` Unseen (1e, 500 eps)** | 2.0% | 5.8% `[4.1, 8.2]` | 12.0% `[9.4, 15.1]` | **13.2%** `[10.5, 16.5]` | 12.6% `[10.0, 15.8]` | 90.0% |
| **`21x21` Unseen (3e, 1,500 eps, 164k)** | 0.0% | 1.13% `[0.71, 1.81]` | 2.20% `[1.57, 3.07]` | 2.20% `[1.57, 3.07]` | **2.27%** `[1.63, 3.15]` | 77.3% |
| **`21x21` Matched 49k (1,500 eps)** | 0.0% | 2.20% `[1.57, 3.07]` | 1.87% `[1.29, 2.68]` | **2.47%** `[1.79, 3.38]` | 2.00% `[1.40, 2.84]` | 77.3% |
| **Enemy Visible Probe (F1 / AUROC)** | — | 0.106 / 0.559 | 0.177 / 0.615 | **0.240 / 0.635** | 0.173 / 0.597 | — |
| **Latent Effective Rank (of d=48)** | — | 8.3 +/- 3.1 | 9.0 +/- 0.8 | 10.2 +/- 1.0 | **13.5 +/- 0.4** | — |

Key takeaway: Unregularized Pure Transformer degrades between 49k and 164k steps on 3/5 seeds during Stage 2 (`2.20% -> 1.13%`, McNemar $p=0.009$). Adding **VICReg regularization alone** (`Transf. + VICReg`) prevents this degradation and matches both JEPA variants across every benchmark ($p \ge 0.44$), while JEPA achieves higher effective latent rank (`10.2–13.5`) and higher enemy-visibility F1 (`0.240`) at `1.65–1.75x` higher CPU training cost.

Key plots and replays saved in `results/`:
- [results/revision_results.json](results/revision_results.json)
- [results/rev_learning_curves.png](results/rev_learning_curves.png)
- [results/rev_benchmark_comparison.png](results/rev_benchmark_comparison.png)
- [results/rev_matched_step_ablation.png](results/rev_matched_step_ablation.png)
- [results/rev_stress_tests.png](results/rev_stress_tests.png)
- [results/rev_representation_probes.png](results/rev_representation_probes.png)
- [results/side_by_side_replay.gif](results/side_by_side_replay.gif)
- [results/jepa_win_21x21.gif](results/jepa_win_21x21.gif)

---

## Pre-Registered `11x11 / 1 Enemy` 10-Seed Study (Deviation 2)

Because all four arms remained at the performance floor (`1.1%–2.3%`, `0.00` enemy kills) on `21x21` in the earlier 5-seed study (`74e109b`)—none clearing Stage 2's 35% promotion threshold—we introduced a second documented post-hoc environment decision (see [docs/DEVIATIONS.md](docs/DEVIATIONS.md)) and pre-registered a dedicated `n = 10` seed, `1.016M`-step study targeting `11x11 / 1 enemy` directly while keeping `15x15` and `21x21` as zero-shot transfer benchmarks:

- **Config:** [configs/target_11x11_1e.yaml](configs/target_11x11_1e.yaml) (3-stage curriculum ending at `11x11 / 1e / 4g / 450s`, plus Option B fair observability/enemy upgrades applied identically across all 4 arms: 7th egocentric `visited` channel, `enemy_detection_range = 5`, `gun_visible_radius = 4`, sparse rewards unchanged; `103,991` vs `109,992` params, `+5.46%` parity).
- **Pre-registration & map:** [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md), [docs/CODEBASE_MAP.md](docs/CODEBASE_MAP.md), [docs/DEVIATIONS.md](docs/DEVIATIONS.md).
- **Turnkey Colab GPU notebook:** [notebooks/target_11x11_1e_colab.ipynb](notebooks/target_11x11_1e_colab.ipynb) (runs Phase 2 `40 runs x 124 updates` with Google Drive auto-resume + Phase 3 seed-level evaluation and plots).
- **Local/GPU CLI:**
  ```bash
  python -m src.train.launch_target_11x11 --mode full --workers 2 --device cuda
  python -m src.eval.eval_target_11x11 --ckpt-root checkpoints/target_11x11_1e --out-dir results/target_11x11_1e --device cuda
  ```
