"""CPU-only evaluation of the saved all-17-buildings RL agents.

No training is performed. All model checkpoints and the held-out dataset are
loaded from the image. Results are written only to /out.
"""
from __future__ import annotations

import os
os.environ.setdefault("RL_DATASET", "all_17_buildings")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
os.environ.setdefault("TORCH_HOME", "/tmp/torch")

import csv
import sys
import time
from pathlib import Path

ROOT = Path("/app")
sys.path.insert(0, str(ROOT / "code"))

import pandas as pd
import torch
import environment as R
from load_model import load_agent

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

DATASET = "all_17_buildings"
MODEL_DIR = ROOT / "results" / DATASET / "models"
OUT = Path("/out")
CONFIGS = {
    "DQN_full": {},
    "PPO_full": {},
    "DQN_no_forecast": {"use_forecast": False},
    "DQN_no_load_forecast": {"use_load_forecast": False},
    "DQN_no_weather": {"use_weather": False},
    "DQN_no_safety": {"safety_penalty": False},
}

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "prepared_data" / "all_17_buildings.csv").is_file():
        raise FileNotFoundError("Missing prepared_data/all_17_buildings.csv")
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Missing trained model directory: {MODEL_DIR}")

    checkpoints = sorted(MODEL_DIR.glob("*.zip"))
    expected = 30
    if len(checkpoints) != expected:
        raise RuntimeError(f"Expected {expected} saved checkpoints, found {len(checkpoints)} in {MODEL_DIR}")

    rows = []
    started = time.time()
    print("RL Solar Battery — CPU evaluation (no training)", flush=True)
    print(f"Dataset: {DATASET}; held-out test days: "
          f"{len(R.BuildingEnv(R.DF, split='test').days)}", flush=True)

    for i, checkpoint in enumerate(checkpoints, 1):
        name = checkpoint.stem.rsplit("_seed", 1)[0]
        seed = int(checkpoint.stem.rsplit("_seed", 1)[1])
        if name not in CONFIGS:
            raise RuntimeError(f"Unknown checkpoint name: {checkpoint.name}")
        kwargs = CONFIGS[name]
        env = R.BuildingEnv(R.DF, split="test", seed=seed, **kwargs)
        algo = "PPO" if name.startswith("PPO") else "DQN"
        model = load_agent(checkpoint, env, algo=algo)
        trace = R.run_model(R.DF, model, split="test", name=name, **kwargs)
        row = R.kpis(trace, name=name, seed=seed)
        rows.append(row)
        print(f"[{i:02d}/{expected}] {name} seed={seed}: "
              f"cost={row['cost_EGP']:.1f} EGP, "
              f"unmet={row['unmet_kWh']:.3f} kWh, "
              f"SoC violations={row['soc_violations']}", flush=True)
        del model, env, trace

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "evaluation_results.csv", index=False)

    summary = (results.groupby("agent")
               .agg(cost_mean=("cost_EGP", "mean"),
                    cost_std=("cost_EGP", "std"),
                    unmet_mean=("unmet_kWh", "mean"),
                    curtailed_mean=("curtailed_kWh", "mean"),
                    soc_violations=("soc_violations", "sum"),
                    seeds=("seed", "count"))
               .reset_index())
    summary.to_csv(OUT / "evaluation_summary.csv", index=False)

    reference = ROOT / "results" / DATASET / "final_table.csv"
    if reference.exists():
        shutil_copy = pd.read_csv(reference)
        shutil_copy.to_csv(OUT / "reference_final_table.csv", index=False)

    elapsed = time.time() - started
    lines = [
        "RL Solar Battery — saved-model evaluation",
        "Dataset: all_17_buildings",
        "Split: held-out test",
        "Training: NOT performed",
        "Device: CPU",
        f"Elapsed seconds: {elapsed:.1f}",
        "",
        "Mean results across the five saved seeds:",
        summary.to_string(index=False),
        "",
        "Per-seed results: evaluation_results.csv",
        "Mean/std summary: evaluation_summary.csv",
    ]
    (OUT / "evaluation_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    print(f"\nFiles written to {OUT}", flush=True)
    if elapsed > 300:
        print("WARNING: evaluation exceeded the professor's 5-minute target.", flush=True)
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
