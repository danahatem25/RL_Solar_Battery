"""Load a trained agent back from disk.

stable-baselines3's own `PPO.load()` / `DQN.load()` fail on this torch build:

    RuntimeError: PytorchStreamReader failed reading file .data/serialization_id

The archive itself is fine -- `zipfile.testzip()` passes and every member is
there. It is SB3's reader that chokes. So instead of asking SB3 to rebuild the
model from the archive, we build an untrained model with the same architecture
and copy the saved weights into it. `torch.load(weights_only=True)` reads
`policy.pth` without complaint.

This is what lets the submitted container evaluate trained agents without
retraining them.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import torch
from stable_baselines3 import DQN, PPO

ALGOS = {"PPO": PPO, "DQN": DQN}


def load_agent(path: str | Path, env, algo: str | None = None, **model_kwargs):
    """Rebuild a trained agent from `path` (an SB3 .zip) onto `env`."""
    path = Path(path)
    if algo is None:
        algo = "PPO" if "PPO" in path.stem.upper() else "DQN"
    cls = ALGOS[algo]

    with zipfile.ZipFile(path) as archive:
        weights = torch.load(io.BytesIO(archive.read("policy.pth")),
                             map_location="cpu", weights_only=True)

    model = cls("MlpPolicy", env, device="cpu", **model_kwargs)
    model.policy.load_state_dict(weights)
    model.policy.set_training_mode(False)
    return model
