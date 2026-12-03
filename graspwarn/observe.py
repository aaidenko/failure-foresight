"""Turn exact simulator state into what a detector is allowed to see.

Detectors never read the exact cube pose. They see:
  - gripper (TCP) position with small noise  (proprioception is good on real arms)
  - finger opening with small noise
  - cube position with larger noise          (stands in for an imperfect vision tracker)
  - the commanded action                     (always known exactly)
The exact state is used only to label outcomes.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class NoiseModel:
    tcp_std: float = 0.001     # m
    finger_std: float = 0.0005 # m
    cube_std: float = 0.004    # m, per axis, independent per step


def observe(rec: dict, noise: NoiseModel, rng: np.random.Generator) -> dict:
    T = len(rec["t"])
    return {
        "t": rec["t"],
        "tcp": rec["tcp"] + rng.normal(0, noise.tcp_std, (T, 3)),
        "fingers": rec["fingers"] + rng.normal(0, noise.finger_std, (T, 2)),
        "cube": rec["cube"] + rng.normal(0, noise.cube_std, (T, 3)),
        "action": rec["action"],
    }
