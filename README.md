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

### Headline Findings (3 Seeds, Matched Trainable Parameters Within 5.5%, Exact 163,840-Step Parity, 6 Guns / 800 Max Steps)

| Benchmark | Random | Pure Transformer (163k steps) | JEPA (163k steps) | BFS Oracle |
|---|---:|---:|---:|---:|
| **`11x11` Unseen (0 Enemies, 3g / 400s) — Success** | 10.0% | **60.3% +/- 5.7%** | 55.7% +/- 0.5% | 100.0% |
| **`11x11` Unseen (1 Enemy, 4g / 450s) — Success** | 1.0% | **11.3% +/- 0.5%** | 9.0% +/- 2.2% | 73.0% |
| **`21x21` Unseen (3 Enemies, 6g / 800s, 500 seeds) — Success** | 0.0% | **1.9% +/- 0.2%** | 1.5% +/- 0.4% | 76.2% |
| **`21x21` Unseen (3 Enemies, 6g / 800s, 500 seeds) — Return** | -7.22 | **-6.49 +/- 0.04** | -6.59 +/- 0.02 | +5.95 |
| **`21x21` Ablation: JEPA Frozen Encoder (49k steps)** | — | — | **3.5% (`-6.25` return)** | — |
| **Linear Probes: Ammo Acc / Enemy Visible Acc** | — | 99.7% / 83.3% | **100.0% / 85.2%** | — |
| **Latent Effective Rank (Collapse Check)** | — | 5.9 +/- 1.2 | **9.6 +/- 0.8** (std min 0.328) | — |

Key plots and replays saved in `results/`:
- [results/summary.md](results/summary.md)
- [results/learning_curves.png](results/learning_curves.png)
- [results/eval_comparison.png](results/eval_comparison.png)
- [results/stress_tests.png](results/stress_tests.png)
- [results/ablations.png](results/ablations.png)
- [results/jepa_diagnostics.png](results/jepa_diagnostics.png)
- [results/side_by_side_replay.gif](results/side_by_side_replay.gif)
- [results/jepa_win_21x21.gif](results/jepa_win_21x21.gif) (seed `100054`, `policy_seed=4`: JEPA wins in 759 steps / `+2.41` vs Transformer death at 130 steps / `-6.30`)
