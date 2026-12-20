"""Draw every figure the report and the slides need.

One script instead of a notebook, because a notebook has to be run in the
right order with the right state and its saved outputs drift away from the
code. This reads `results/` and writes PNGs to `results/figures/`, and it
gives the same pictures every time.

    python code/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

PHASES = {"one_building": "One building", "all_17_buildings": "All 17 buildings"}
AGENT_ORDER = ["B0_no_battery", "B3_tou_safe", "B2_tou", "B1_greedy",
               "DQN_full", "PPO_full", "Oracle_LP"]


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def cost_comparison() -> None:
    """What every controller costs, side by side, with the seed spread."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.subplots_adjust(wspace=0.35)
    for ax, (phase, title) in zip(axes, PHASES.items()):
        table = pd.read_csv(RESULTS / phase / "final_table.csv").set_index("agent")
        order = [a for a in AGENT_ORDER if a in table.index]
        costs = table.loc[order, "cost_mean"]
        errors = table.loc[order, "cost_std"].fillna(0)
        colours = ["#b0b0b0"] * len(order)
        for i, agent in enumerate(order):
            if agent == "Oracle_LP":
                colours[i] = "#2a9d8f"
            elif agent.startswith(("PPO", "DQN")):
                colours[i] = "#e76f51"
        ax.barh(order, costs, xerr=errors, color=colours, capsize=3)
        ax.set_xlabel("cost over the 54 test days")
        ax.set_title(title)
        ax.invert_yaxis()
        ax.set_xlim(0, costs.max() * 1.18)   # room for the value labels
        for i, value in enumerate(costs):
            ax.text(value, i, f" {value:,.0f}", va="center", fontsize=8)
    fig.suptitle("Grey: rule-based.  Orange: learned.  Green: LP optimum.",
                 y=1.02, fontsize=9)
    _save(fig, "cost_comparison.png")


def training_curves() -> None:
    """Episode reward against training, one line per seed."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, (phase, title) in zip(axes, PHASES.items()):
        curves = json.loads((RESULTS / phase / "curves.json").read_text())
        for algo, colour in (("PPO_full", "#e76f51"), ("DQN_full", "#264653")):
            for key, rewards in curves.items():
                if not key.startswith(algo):
                    continue
                values = pd.Series(rewards).rolling(200, min_periods=20).mean()
                ax.plot(values, color=colour, alpha=0.6, linewidth=1,
                        label=algo if key.endswith("seed0") else None)
        ax.set_xlabel("training episode")
        ax.set_ylabel("episode reward (200-episode mean)")
        ax.set_title(title)
        ax.legend(fontsize=8)
    _save(fig, "training_curves.png")


def action_use() -> None:
    """Which powers each agent actually asks for.

    This is the figure that explains why DQN loses: it piles its probability
    on one or two cells, while PPO spreads over the small powers the optimum
    uses.
    """
    sys.path.insert(0, str(ROOT / "code"))
    import os
    os.environ.setdefault("RL_DATASET", "one_building")
    import environment as R

    labels = [f"{a:+.2f}" for a in R.ACTIONS]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
    picks = [("Oracle_LP", None), ("PPO_full", 0), ("DQN_full", 0)]
    for ax, (agent, seed) in zip(axes, picks):
        name = f"trace_{agent}.csv" if seed is None else f"trace_{agent}_seed{seed}.csv"
        trace = pd.read_csv(RESULTS / "one_building" / name)
        if "action" in trace:
            share = (trace.action.value_counts(normalize=True)
                     .reindex(range(len(R.ACTIONS)), fill_value=0) * 100)
        else:  # the oracle chooses continuous power, so bin it onto the grid
            nearest = np.abs(trace.p_act.to_numpy()[:, None]
                             - R.ACTIONS * R.CFG["P_MAX"]).argmin(axis=1)
            share = pd.Series(nearest).value_counts(normalize=True) \
                      .reindex(range(len(R.ACTIONS)), fill_value=0) * 100
        ax.bar(labels, share, color="#264653")
        ax.set_title(agent)
        ax.tick_params(axis="x", rotation=90, labelsize=7)
    axes[0].set_ylabel("% of test hours")
    fig.suptitle("Action used, as a fraction of maximum battery power "
                 "(negative = charge)", y=1.04, fontsize=9)
    _save(fig, "action_use.png")


def one_day() -> None:
    """A single test day: what the building does and what the battery does."""
    oracle = pd.read_csv(RESULTS / "one_building" / "trace_Oracle_LP.csv")
    ppo = pd.read_csv(RESULTS / "one_building" / "trace_PPO_full_seed0.csv")
    greedy = pd.read_csv(RESULTS / "one_building" / "trace_B1_greedy.csv")
    day = oracle.day.unique()[10]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    piece = oracle[oracle.day == day]
    hours = range(len(piece))
    top.plot(hours, piece.pv, label="solar", color="#e9c46a")
    top.plot(hours, piece.load, label="load", color="#264653")
    top.set_ylabel("kW")
    top.legend(fontsize=8)
    price = top.twinx()
    price.step(hours, piece.price, where="mid", color="#e76f51",
               alpha=0.5, label="price")
    price.set_ylabel("price")

    for trace, label, colour in ((oracle, "Oracle", "#2a9d8f"),
                                 (ppo, "PPO", "#e76f51"),
                                 (greedy, "Greedy", "#9b9b9b")):
        part = trace[trace.day == day]
        bottom.plot(range(len(part)), part.soc, label=label, color=colour)
    bottom.set_ylabel("battery charge (kWh)")
    bottom.set_xlabel("hour of day")
    bottom.legend(fontsize=8)
    fig.suptitle(f"One test day ({day})", y=0.95)
    _save(fig, "one_day.png")


def main() -> None:
    print("drawing figures from results/ ...")
    cost_comparison()
    training_curves()
    action_use()
    one_day()
    print(f"\ndone -- {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
