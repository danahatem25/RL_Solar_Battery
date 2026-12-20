"""Controlled hyper-parameter search for DQN and PPO.

Two rules make the numbers here mean something:

1. Every configuration is scored on the VALIDATION split (36 days). The test
   split is never touched during tuning, so the final test numbers stay an
   honest estimate rather than the best of many tries.
2. One change per configuration against its own baseline, so a difference can
   be attributed. Combinations only appear after their parts are measured.

Alongside cost the run records why an agent behaves as it does: how often it
repeats its favourite action, and -- for DQN -- how far apart the best and
second-best Q-values are. A small gap is the mechanism behind the action
collapse we are trying to cure.

    python tune.py --algo dqn --seeds 3 --workers 14
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
ENV_KW = dict(use_forecast=True, safety_penalty=True,
              use_weather=True, use_load_forecast=True)

# ---------------------------------------------------------------- DQN grid
DQN_BASE = dict(learning_rate=1e-3, buffer_size=100_000, batch_size=64,
                gamma=0.99, learning_starts=2_000, train_freq=4,
                target_update_interval=500, exploration_fraction=0.3,
                exploration_final_eps=0.05, verbose=0)

DQN_GRID = {
    "dqn_base":        dict(),
    "dqn_slow_lr":     dict(learning_rate=2.5e-4),
    "dqn_slow_target": dict(target_update_interval=2_000),
    "dqn_long_explore": dict(exploration_fraction=0.6, exploration_final_eps=0.02),
    "dqn_wide_net":    dict(policy_kwargs=dict(net_arch=[256, 256])),
    "dqn_double":      dict(double=True),
    "dqn_double_slow": dict(double=True, learning_rate=2.5e-4,
                            target_update_interval=2_000),
    # combination of the two best single changes, measured after its parts
    "dqn_wide_slow":   dict(policy_kwargs=dict(net_arch=[256, 256]),
                            target_update_interval=2_000),
}

# ---------------------------------------------------------------- PPO grid
PPO_BASE = dict(learning_rate=3e-4, n_steps=1024, batch_size=64, n_epochs=10,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                ent_coef=0.01, verbose=0)

PPO_GRID = {
    "ppo_base":       dict(),
    "ppo_lr_decay":   dict(lr_schedule=True),
    "ppo_low_ent":    dict(ent_coef=0.003),
    "ppo_high_ent":   dict(ent_coef=0.03),
    "ppo_big_rollout": dict(n_steps=2_048, n_epochs=20),
    "ppo_tight_clip": dict(clip_range=0.1),
    "ppo_wide_net":   dict(policy_kwargs=dict(net_arch=[128, 128])),
    "ppo_norm_reward": dict(norm_reward=True),
    # combination of the two best single changes, measured after its parts
    "ppo_decay_tight": dict(lr_schedule=True, clip_range=0.1),
}


def _linear(start: float):
    return lambda progress_remaining: progress_remaining * start


def diagnostics(model, R, algo: str, split: str = "val") -> dict:
    """How decisive is the policy, and how separable are its action values?"""
    env = R.BuildingEnv(R.DF, split=split, **ENV_KW)
    obs = []
    for day in env.days:
        o, _ = env.reset(day=day)
        done = False
        while not done:
            obs.append(o)
            a, _ = model.predict(o, deterministic=True)
            o, _, done, _, _ = env.step(int(a))
    import torch
    batch = torch.as_tensor(np.array(obs, np.float32))
    out = {}
    with torch.no_grad():
        if algo == "dqn":
            q = model.policy.q_net(batch)
            top2 = torch.topk(q, 2, dim=1).values
            out["q_gap_mean"] = float((top2[:, 0] - top2[:, 1]).mean())
            out["q_spread_mean"] = float(q.std(dim=1).mean())
        else:
            probs = model.policy.get_distribution(batch).distribution.probs
            out["policy_entropy"] = float(-(probs * probs.clamp_min(1e-9).log())
                                          .sum(1).mean())
    return out


def one_job(job: tuple) -> dict:
    name, algo, overrides, seed, timesteps, dataset = job
    os.environ["RL_DATASET"] = dataset

    import environment as R
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    overrides = dict(overrides)
    double = overrides.pop("double", False)
    norm_reward = overrides.pop("norm_reward", False)
    lr_schedule = overrides.pop("lr_schedule", False)

    params = {**(DQN_BASE if algo == "dqn" else PPO_BASE), **overrides}
    if lr_schedule:
        params["learning_rate"] = _linear(params["learning_rate"])

    env = R.BuildingEnv(R.DF, split="train", seed=seed, **ENV_KW)
    if norm_reward:
        env = VecNormalize(DummyVecEnv([lambda: env]), norm_obs=False,
                           norm_reward=True)

    if algo == "dqn":
        from double_dqn import DoubleDQN
        Cls = DoubleDQN if double else DQN
    else:
        Cls = PPO

    started = time.time()
    model = Cls("MlpPolicy", env, seed=seed, **params)
    model.learn(total_timesteps=timesteps, progress_bar=False)

    # scored on validation; the test split stays untouched during tuning
    trace = R.run_model(R.DF, model, split="val", name=name, **ENV_KW)
    row = R.kpis(trace, name, seed)
    counts = trace.action.value_counts(normalize=True)
    row["top_action_share"] = round(float(counts.max()) * 100, 1)
    row["actions_used"] = int((counts > 0.01).sum())
    row.update(diagnostics(model, R, algo))
    row["seconds"] = round(time.time() - started)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    ap.add_argument("--dataset", default="one_building")
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", default="", help="comma-separated config names")
    args = ap.parse_args()

    grid = DQN_GRID if args.algo == "dqn" else PPO_GRID
    if args.only:
        wanted = [n.strip() for n in args.only.split(",")]
        missing = [n for n in wanted if n not in grid]
        assert not missing, f"unknown config(s): {missing}"
        grid = {n: grid[n] for n in wanted}
    jobs = [(name, args.algo, ov, seed, args.timesteps, args.dataset)
            for name, ov in grid.items() for seed in range(args.seeds)]
    out = ROOT / "results" / "tuning"
    out.mkdir(parents=True, exist_ok=True)

    print(f"{args.algo.upper()} on {args.dataset}: {len(grid)} configs x "
          f"{args.seeds} seeds = {len(jobs)} runs, scored on the VAL split")

    rows, started = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(one_job, jobs), 1):
            rows.append(row)
            print(f"[{i:2d}/{len(jobs)}] {row['agent']:18s} seed={row['seed']} "
                  f"val_cost={row['cost_EGP']:8.1f}  top_action="
                  f"{row['top_action_share']:5.1f}%  ({row['seconds']}s)  "
                  f"elapsed {round(time.time() - started)}s", flush=True)

    res = pd.DataFrame(rows)
    tag = "_confirm" if args.only else ""
    res.to_csv(out / f"{args.algo}{tag}_runs.csv", index=False)

    keep = ["cost_EGP", "top_action_share", "actions_used", "unmet_kWh",
            "soc_violations"] + (["q_gap_mean", "q_spread_mean"]
                                 if args.algo == "dqn" else ["policy_entropy"])
    agg = res.groupby("agent")[keep].agg(["mean", "std"]).round(3)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.sort_values("cost_EGP_mean")
    agg.to_csv(out / f"{args.algo}{tag}_summary.csv")
    print("\n" + agg.to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
