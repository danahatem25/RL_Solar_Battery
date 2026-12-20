"""Train every agent/seed combination in parallel and write the result tables.

It runs one process per job, so a full sweep takes minutes rather than hours.
This runs the identical functions from environment.py, one process per job, so the
whole grid finishes in about an hour on 16 cores. The notebook stays the
readable version; this is the one you actually run.

    python code/train.py                      # one building, 5 seeds
    python code/train.py --dataset all_17_buildings
    python code/train.py --timesteps 20000 --seeds 1   # quick check

Outputs land in results/<dataset>/:
    eval_results.csv   one row per (agent, seed)
    final_table.csv    mean and std over seeds, next to the baselines
    curves.json        learning curves
    robustness.csv     the best agent under cloudy / price-spike scenarios
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one thread per process: 16 single-threaded jobs beat 4 multi-threaded ones
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

_FULL = dict(use_forecast=True, safety_penalty=True, use_weather=True,
             use_load_forecast=True)

CONFIGS = {
    "DQN_full":             dict(algo="DQN", **_FULL),
    "PPO_full":             dict(algo="PPO", **_FULL),
    # One ablation per observation block, so each name means what it says.
    "DQN_no_forecast":      dict(algo="DQN", **{**_FULL, "use_forecast": False}),
    "DQN_no_load_forecast": dict(algo="DQN", **{**_FULL, "use_load_forecast": False}),
    "DQN_no_weather":       dict(algo="DQN", **{**_FULL, "use_weather": False}),
    "DQN_no_safety":        dict(algo="DQN", **{**_FULL, "safety_penalty": False}),
}

DQN_KW = dict(learning_rate=1e-3, buffer_size=100_000, batch_size=64,
              gamma=0.99, learning_starts=2_000, train_freq=4,
              target_update_interval=500, exploration_fraction=0.3,
              exploration_final_eps=0.05, verbose=0)

PPO_KW = dict(learning_rate=3e-4, n_steps=1024, batch_size=64, n_epochs=10,
              gamma=0.99, gae_lambda=0.95, clip_range=0.2,
              ent_coef=0.01, verbose=0)

SCENARIOS = [("normal", {}), ("cloudy", dict(pv_scale=0.45)),
             ("price_spike", dict(price_scale=1.6))]


def env_kwargs(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "algo"}


def one_job(args: tuple) -> dict:
    """Train one (config, seed) and evaluate it on the test split."""
    name, cfg, seed, timesteps, dataset, out_name = args
    os.environ["RL_DATASET"] = dataset

    import environment as R
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.monitor import Monitor

    kw = env_kwargs(cfg)
    env = Monitor(R.BuildingEnv(R.DF, split="train", seed=seed, **kw))
    Cls, params = (DQN, DQN_KW) if cfg["algo"] == "DQN" else (PPO, PPO_KW)

    started = time.time()
    model = Cls("MlpPolicy", env, seed=seed, **params)
    model.learn(total_timesteps=timesteps, progress_bar=False)

    trace = R.run_model(R.DF, model, split="test", name=name, **kw)
    row = R.kpis(trace, name, seed)
    row["seconds"] = round(time.time() - started)

    # Robustness is measured here, while the model is still in memory. Saving
    # and reloading would be tidier, but SB3 checkpoints do not survive the
    # round trip on this torch build, and a silent reload failure would be
    # worse than a few extra seconds of evaluation.
    scenario_rows = []
    for scenario, tweak in SCENARIOS:
        if scenario == "normal":
            hard = trace
        else:
            hard = R.run_model(R.DF, model, split="test", name=name, **kw, **tweak)
        scenario_rows.append(dict(scenario=scenario, agent=name, seed=seed,
                                  cost=round(hard.cost.sum(), 1),
                                  unmet=round(hard.unmet.sum(), 2)))

    out = ROOT / "results" / out_name / "models"
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / f"{name}_seed{seed}")
    trace.to_csv(out.parent / f"trace_{name}_seed{seed}.csv", index=False)

    return {"row": row, "curve": env.get_episode_rewards(), "scenarios": scenario_rows}


def reference_rows(dataset: str) -> tuple[list[dict], float, float]:
    """Baselines and the oracle, which need no training."""
    os.environ["RL_DATASET"] = dataset
    import environment as R

    rows, traces = [], {}
    for name, policy in R.BASELINES.items():
        trace = R.run_policy(R.DF, policy, split="test", name=name)
        traces[name] = trace
        rows.append(R.kpis(trace, name))
    oracle = R.run_oracle(R.DF, split="test", name="Oracle_LP")
    traces["Oracle_LP"] = oracle
    rows.append(R.kpis(oracle, "Oracle_LP"))

    out = ROOT / "results" / dataset
    out.mkdir(parents=True, exist_ok=True)
    for name, trace in traces.items():
        trace.to_csv(out / f"trace_{name}.csv", index=False)

    best_baseline = min(r["cost_EGP"] for r in rows if r["agent"] != "Oracle_LP")
    oracle_cost = next(r["cost_EGP"] for r in rows if r["agent"] == "Oracle_LP")
    return rows, best_baseline, oracle_cost


def baseline_scenarios(dataset: str) -> list[dict]:
    """The rule-based controllers under the same hard scenarios."""
    os.environ["RL_DATASET"] = dataset
    import environment as R

    rows = []
    for scenario, tweak in SCENARIOS:
        for name, policy in R.BASELINES.items():
            trace = R.run_policy(R.DF, policy, split="test", name=name, **tweak)
            rows.append(dict(scenario=scenario, agent=name, seed=None,
                             cost=round(trace.cost.sum(), 1),
                             unmet=round(trace.unmet.sum(), 2)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="one_building")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument("--tag", default="",
                        help="write to results/<dataset>_<tag> instead. Use it "
                             "for quick tests, so they cannot overwrite the "
                             "real run that the report quotes.")
    args = parser.parse_args()

    seeds = list(range(args.seeds))
    out = ROOT / "results" / (args.dataset + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)

    print(f"dataset={args.dataset}  seeds={seeds}  timesteps={args.timesteps:,}")
    print("baselines and oracle first (no training needed)...")
    ref_rows, best_baseline, oracle_cost = reference_rows(args.dataset)
    print(f"  best baseline {best_baseline} | oracle {oracle_cost}")

    jobs = [
        (name, cfg, seed, args.timesteps, args.dataset, out.name)
        for name, cfg in CONFIGS.items()
        for seed in seeds
    ]
    print(f"{len(jobs)} training jobs on {args.workers} workers\n")

    rows, curves, scenario_rows = [], {}, []
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(one_job, jobs), 1):
            row = result["row"]
            rows.append(row)
            curves[f"{row['agent']}_seed{row['seed']}"] = result["curve"]
            scenario_rows.extend(result["scenarios"])
            print(f"[{i:2d}/{len(jobs)}] {row['agent']:17s} seed={row['seed']} "
                  f"cost={row['cost_EGP']:8.1f}  ({row['seconds']}s)  "
                  f"elapsed {round(time.time() - started)}s")

    res = pd.DataFrame(rows)
    res.to_csv(out / "eval_results.csv", index=False)
    (out / "curves.json").write_text(json.dumps(curves))

    agg = (res.groupby("agent")
              .agg(cost_mean=("cost_EGP", "mean"), cost_std=("cost_EGP", "std"),
                   unmet=("unmet_kWh", "mean"), viol=("soc_violations", "sum"),
                   n_seeds=("seed", "count"))
              .reset_index())
    fixed = pd.DataFrame(ref_rows).rename(columns={"cost_EGP": "cost_mean"})
    fixed = fixed[["agent", "cost_mean", "unmet_kWh", "soc_violations"]].rename(
        columns={"unmet_kWh": "unmet", "soc_violations": "viol"})

    final = pd.concat([agg, fixed], ignore_index=True)
    final["savings_vs_best_baseline_%"] = (
        100 * (best_baseline - final["cost_mean"]) / best_baseline).round(1)
    final["optimality_gap_%"] = (
        100 * (final["cost_mean"] - oracle_cost) / oracle_cost).round(1)
    final = final.sort_values("cost_mean").reset_index(drop=True)
    final.to_csv(out / "final_table.csv", index=False)

    print("\n" + final.to_string(index=False))

    print("\nrobustness scenarios...")
    rob = pd.DataFrame(scenario_rows + baseline_scenarios(args.dataset))
    rob.to_csv(out / "robustness.csv", index=False)
    pivot = rob.pivot_table(index="agent", columns="scenario", values="cost", aggfunc="mean")
    print(pivot.round(1).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
