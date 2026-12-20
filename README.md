# RL_Solar_Battery

Reinforcement learning agent for optimal battery scheduling in a solar-powered
office building, benchmarked against a rule-based controller.

**DSAI 402 — Reinforcement Learning, Zewail City · Engineer track**
Jana Ahmed (202301800) · Nour Nader (202300065) · Malak Mohamed (202301650) · Dana Hatem (202301816)

**[→ PLAN.md](PLAN.md) is the single reference for this project**: MDP formulation,
data checks, results, what is finished, what is left, and how the remaining work
is split across the team. Read it before anything else here.

---

## The problem

A building with rooftop solar, a battery and a grid connection. Every hour the
agent decides how much to charge or discharge, to minimise the electricity bill
while keeping demand met and the battery inside safe limits.

Data is the **CityLearn Challenge dataset** — 17 real buildings, hourly, one year.
Phase 1 studies a single building; phase 2 repeats the experiment on all 17
aggregated.

## Headline result

Cost over the 54-day held-out test split, mean ± std over 5 seeds.

| | One building | All 17 buildings |
|---|---|---|
| `Oracle_LP` (perfect foresight, upper bound) | 68.1 | 1396.9 |
| **`PPO_full`** | **79.1 ± 4.0** | **1585.9 ± 70** |
| `B1_greedy` (best rule-based baseline) | 84.6 | 1591.3 |
| `DQN_full` | 93.4 ± 4.9 | 1704.5 ± 90.7 |
| `B0_no_battery` | 153.9 | 2810.8 |

PPO beats the best baseline on the single building by 6.5%, and **all five seeds
beat it** — the worst seed (84.3) is still below the baseline's 84.6. On the
aggregated district it is a tie, not a win: only 2 of 5 seeds come out ahead.

**Zero battery-limit violations across all 60 training runs.**

## What is where

```
code/
  dataset.py        turns the raw CityLearn files into one hourly CSV per phase
  environment.py    battery, Gymnasium environment, baselines, LP oracle, tabular Q
  train.py          trains every agent/seed in parallel and writes the tables
  tune.py           hyper-parameter search, scored on the validation split
  double_dqn.py     Double DQN (stable-baselines3 ships plain DQN only)
  load_model.py     loads a trained agent back for evaluation
  make_figures.py   draws every figure for the report
raw_data/           the CityLearn files as downloaded
prepared_data/      what dataset.py produces: one CSV + config per phase
results/            trained models, traces, curves, tables, figures
tests/              25 checks on the data conversion
```

Two phases, named the same way everywhere: **`one_building`** and
**`all_17_buildings`**.

## Running it

```bash
pip install -r requirements.txt
python -m pytest tests -q
python code/dataset.py                      # rebuild the CSVs from raw_data/
python code/train.py --dataset one_building # train (hours; use --tag for tests)
python code/make_figures.py                 # redraw the figures
```

`--tag` writes to a separate folder, so a quick test cannot overwrite the run the
report quotes:

```bash
python code/train.py --timesteps 2000 --seeds 1 --tag smoke
```

To evaluate the trained agents without retraining them:

```python
from load_model import load_agent
model = load_agent("results/one_building/models/PPO_full_seed1.zip", env)
```

Library versions in `requirements.txt` are pinned and every run takes a seed, so
the numbers above reproduce.
