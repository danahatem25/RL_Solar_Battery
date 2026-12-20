# Learning to Schedule a Solar Building's Battery with Reinforcement Learning

**DSAI 402 — Reinforcement Learning, Zewail City**
**Track: Engineer** · Group **g17**

Jana Ahmed (202301800) · Nour Nader (202300065) · Malak Mohamed (202301650) · Dana Hatem (202301816)

Mentor: **Dr. Ahmed Abdelsamea**, Renewable Energy Engineering

A building with rooftop solar, a battery and a grid connection. Every hour an
agent decides how much to charge or discharge the battery, to cut the
electricity bill while keeping demand met and the battery inside safe limits.
We train DQN and PPO on the CityLearn Challenge dataset and compare them against
four rule-based controllers and a linear-programming oracle.

---

## 1. Running the submitted image

Everything needed is baked into the image: code, the 30 trained checkpoints and
the prepared dataset. **No training happens at run time.** The container
evaluates the saved agents on the held-out test split and prints the numbers.

The same image is published in two registries, because the two submission
documents name different ones. Either reference works.

**GitHub Container Registry** (private; evaluators granted Read):

```bash
docker pull ghcr.io/nour1512/proj-g17:submission
```

```bash
docker run --rm ghcr.io/nour1512/proj-g17:submission
```

**Docker Hub** (private; evaluators added as collaborators):

```bash
docker pull nour1512/dsai402-2627-solar-battery:final
```

```bash
docker run --rm nour1512/dsai402-2627-solar-battery:final
```

That is the default command and it takes no arguments.

| | |
|---|---|
| Platform | Linux `amd64`, **CPU only** — no GPU |
| Runtime | **about 1 minute** on 4 cores (the limit is 5) |
| Network | not needed after the pull |
| Input | nothing is read from `/data`; an empty `/data` is fine |
| Output | `/out/evaluation_results.csv`, `/out/evaluation_summary.csv` |
| Exit code | `0` on success |

To keep the output files, mount a directory over `/out`:

```bash
mkdir -p out && chmod 777 out && docker run --rm -v "$PWD/out":/out:rw ghcr.io/nour1512/proj-g17:submission
```

### Optional: the interactive dashboard

```bash
docker run --rm -p 8000:8000 ghcr.io/nour1512/proj-g17:submission dashboard
```

Then open <http://localhost:8000>. It is a static page over the results already
in the image — it starts no training and no inference. The graded entry point is
the default command above.

### What the run prints

Six agent variants × 5 seeds = 30 evaluations on the `all_17_buildings` test
split, then the mean and standard deviation per agent. The expected summary:

| agent | cost (EGP) | std |
|---|---|---|
| `PPO_full` | 1585.90 | 70.00 |
| `DQN_no_safety` | 1635.18 | 124.72 |
| `DQN_no_load_forecast` | 1672.58 | 102.57 |
| `DQN_full` | 1704.54 | 90.73 |
| `DQN_no_weather` | 1787.58 | 155.37 |
| `DQN_no_forecast` | 1797.24 | 67.09 |

Library versions are pinned in `requirements.txt`, every run takes a fixed seed
and evaluation is deterministic (`model.predict(..., deterministic=True)`), so
these numbers come out identical on any machine.

---

## 2. The MDP

One episode is one day: **24 hourly decisions**.

**State** (26 numbers, all scaled to `[0, 1]`): battery state of charge, current
solar generation, current building load, current electricity price, hour of day
as `sin`/`cos`, a weekend flag, 6-hour solar and load forecasts, 6-hour price
schedule, and outdoor temperature.

**Actions** — 13 discrete levels, as a fraction of the battery's maximum power:

```
charge  :  -100%  -60%  -35%  -20%  -10%  -5%
idle    :     0%
discharge:    +5%  +10%  +20%  +35%  +60%  +100%
```

The levels are packed near zero on purpose. The optimal schedule asks for less
than 1.53 kW in 90% of hours and less than 0.09 kW in half of them, so an evenly
spaced set wastes most of its resolution. Dynamic programming over this action
set reaches 68.6 EGP against the continuous optimum of 68.1 — within 0.8%.

**Reward**: negative electricity cost, minus penalties for unmet demand,
curtailed solar, and asking the battery for power it cannot deliver. At the end
of a day the charge left in the battery is credited at the off-peak price, so the
agent does not dump it for free on the last hour.

**Transition**: battery charge and discharge efficiency 0.95 each (≈0.90
round trip), hard capacity and power limits, and grid import/export caps.
Whatever the grid cannot supply becomes unmet demand; whatever it cannot absorb
is curtailed.

---

## 3. Results

Cost over the 54-day held-out test split, mean ± std over 5 seeds.

| | One building | All 17 buildings |
|---|---|---|
| `Oracle_LP` — perfect foresight, lower bound on cost | 68.1 | 1396.9 |
| **`PPO_full`** | **79.1 ± 4.0** | **1585.9 ± 70.0** |
| `B1_greedy` — best rule-based baseline | 84.6 | 1591.3 |
| `DQN_full` | 93.4 ± 4.9 | 1704.5 ± 90.7 |
| `B2_tou` — time-of-use rule | 134.2 | 2656.9 |
| `B0_no_battery` | 153.9 | 2810.8 |
| `B3_tou_safe` — time-of-use with a reserve | 194.1 | 3091.0 |

PPO beats the best baseline on the single building by **6.5%**, and **all five
seeds beat it** — the worst seed (84.3) is still below the baseline's 84.6.
It also leaves far less demand unserved: **0.03 kWh against the baseline's 1.19**
over the whole test period.

**Zero battery-limit violations across all 60 training runs.**

### Where it works and where it fails

- **Cloudy week** (solar × 0.45): PPO 189.5 against the baseline's 210.2 — it
  holds its advantage.
- **Price spike** (prices × 1.6): PPO 174.3 **loses** to the baseline's 162.7.
  The cause is in the observation: price is normalised by the training maximum
  and clipped to `[0, 1]`, so at 1.6× scaling 20.8% of hours saturate and the
  five tariff bands collapse to three. The agent cannot tell the peak from the
  super-peak — exactly when discharging matters most.
- **District** (17 buildings): PPO 1585.9 against 1591.3 is a tie, not a win —
  only 2 of 5 seeds come out ahead. Aggregating 17 buildings smooths the demand
  curve, which is most of what the battery was exploiting.
- **DQN loses to the rule-based baseline** everywhere. Measured cause: with 13
  closely spaced actions the best and second-best Q-values differ by about 0.04
  against a Q-range of 2.53 — roughly 1.5%. The `argmax` is then dominated by
  estimation noise, and each seed collapses onto a different single action.
  Double DQN made it worse, narrowing the Q-range to 1.64: removing the
  optimism removed the very thing separating the actions. PPO does not have this
  problem because it learns a stochastic policy directly instead of comparing
  values.
- **DQN ablations are within noise.** The spread (88.4–96.6 on one building) is
  smaller than the seed standard deviations (4.9–15.0), so they are reported as
  inconclusive rather than as findings.

---

## 4. Repository layout

```
code/
  dataset.py          raw CityLearn files -> one hourly CSV per phase
  environment.py      battery physics, Gymnasium environment, baselines,
                      LP oracle, tabular Q-learning
  train.py            trains every agent/seed in parallel, writes the tables
  tune.py             hyper-parameter search, scored on the validation split
  double_dqn.py       Double DQN (stable-baselines3 ships plain DQN only)
  load_model.py       loads a trained checkpoint back for evaluation
  make_figures.py     draws the report figures
raw_data/             the CityLearn files as downloaded
prepared_data/        what dataset.py produces: one CSV + config per phase
results/              trained checkpoints, traces, curves, tables, figures
tests/                24 checks on the data conversion and the environment
evaluate_submission.py  what the container runs
container_entrypoint.py default command, plus the optional dashboard
dashboard.html        static interactive view of the results
```

The two phases are named the same way everywhere: **`one_building`** (Building 5
on its own) and **`all_17_buildings`** (the 17 aggregated).

---

## 5. Reproducing the results from scratch

Training is **not** part of the submitted image. To rerun it:

```bash
pip install -r requirements.txt
python -m pytest tests -q                    # 24 checks
python code/dataset.py                       # rebuild the CSVs from raw_data/
python code/train.py --dataset one_building
python code/train.py --dataset all_17_buildings
python code/make_figures.py
```

`--tag` writes to a separate results folder, so a quick test cannot overwrite the
run the report quotes:

```bash
python code/train.py --timesteps 2000 --seeds 1 --tag smoke
```

**Hardware used for training:** a 16-core CPU laptop, no GPU.
One building: 32 minutes wall-clock for 30 runs. All 17 buildings: 70 minutes.
Total about 1 h 45 m for every number in this README.

**Data integrity.** Normalisation bounds are taken from the training split only.
The CityLearn `*_predicted_1/2/3` columns are *not* forecasts — we verified they
are the exact future values at 6/12/24 hours, identical in 100% of rows — so the
pipeline does not use them, and a test greps the source to keep it that way. The
price forecast the agent does receive is the published time-of-use schedule,
which is known in advance and is not leakage.

---

## 6. AI assistance disclosure

Claude was used for debugging, refactoring, plotting code, the Dockerfile and
documentation. The MDP formulation, the environment and battery physics, the
baselines, the LP oracle, the experiment design and the analysis are ours.
