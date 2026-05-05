# Curiosity-Driven Exploration in Sparse Reward Environments

**CMPS396AK — Spring 2026 | American University of Beirut**

**Team:** Mohamad ELOUZEIR, Hazem HARB, Mostafa FATAYRI, Mohamad Jaafar FARHAT

---

## Overview

This project compares three exploration strategies — ε-greedy, count-based (pseudo-counts), and Intrinsic Curiosity Module (ICM) — across environments of increasing state-space complexity. We conduct a two-phase study:

- **Phase 1 (Discrete/Simple Continuous):** DQN-based agents on SparseMaze (2D discrete gridworld) and SparseCartPole (4D continuous control).
- **Phase 2 (Continuous Navigation):** PPO-based agents on PointMaze environments (4D continuous, goal distances d5–d20).

**Central hypothesis:** The advantage of learned curiosity (ICM) over simpler exploration strategies grows with state-space complexity.

---

## Repository Structure

```
├── discrete/               # Phase 1: DQN experiments (SparseMaze, SparseCartPole)
│   ├── agents/             # DQN agent and replay buffer
│   ├── environments/       # SparseMaze and SparseCartPole environments
│   ├── exploration_modules/# ε-greedy, count-based, ICM implementations
│   ├── run_experiments.py  # Main experiment runner
│   └── requirements.txt
│
├── continuous/             # Phase 2: PPO experiments (PointMaze)
│   ├── environments/       # PointMaze environment
│   ├── scripts/            # Training scripts
│   ├── utils/              # Helpers: pseudo-counts, hashing, env wrappers
│   ├── torch-ac/           # PPO implementation (torch-ac library)
│   ├── experiments/        # Experiment runners and ablation scripts
│   ├── model.py            # Policy network (discrete obs)
│   ├── model_continuous.py # Policy network (continuous obs)
│   └── requirements.txt
│
├── results/
│   ├── discrete/           # Aggregated JSON results + statistical analysis
│   └── continuous/         # Per-seed CSV logs + summary statistics
│
├── figures/                # All plots used in the report
│   └── heatmaps/           # Exploration and curiosity heatmaps
│
├── report/                 # LaTeX report source
│   ├── report.tex
│   └── neurips_2023.sty
│
└── documents/
    ├── project_proposal.pdf
    └── related_papers/
```

---

## Running the Experiments

### Phase 1 — Discrete (DQN)

```bash
cd discrete
pip install -r requirements.txt
python run_experiments.py
```

Results are saved to `results/discrete/`.

### Phase 2 — Continuous (PPO + PointMaze)

```bash
cd continuous
pip install -r requirements.txt
# Run main PointMaze experiments (4 difficulties × 3 methods × 5 seeds)
python experiments/run_continuous_main.py
# Run bin-size ablation
python experiments/ablation_bin_sizes.py
# Analyze and plot results
python experiments/analyze_results.py
python experiments/plot_results.py
```

Results are saved to `results/continuous/`.

---

## Key Results

| Environment | Method | Success Rate |
|---|---|---|
| SparseMaze (2D discrete) | ε-greedy | 97.4% ± 0.9% |
| SparseMaze (2D discrete) | Count-based | 96.6% ± 1.3% |
| SparseMaze (2D discrete) | ICM | 97.6% ± 0.4% |
| SparseCartPole (4D cont.) | ε-greedy | 0.0% |
| SparseCartPole (4D cont.) | Count-based | 17.5% ± 16.7% |
| SparseCartPole (4D cont.) | ICM | **27.7% ± 12.2%** |
| PointMaze-d5 (4D cont.) | PPO baseline | 40% |
| PointMaze-d5 (4D cont.) | Pseudo-Count | **80%** |
| PointMaze-d5 (4D cont.) | ICM | 60% |
| PointMaze-d10 (4D cont.) | PPO baseline | 20% |
| PointMaze-d10 (4D cont.) | Pseudo-Count | **60%** |
| PointMaze-d10 (4D cont.) | ICM | 40% |

---

## Dependencies

- Python 3.8+
- PyTorch
- Gymnasium / MuJoCo (for PointMaze)
- NumPy, Matplotlib, SciPy
