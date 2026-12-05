"""Detector base class + streaming runner (separate module so methods/ can import it without cycles)."""
from __future__ import annotations

import numpy as np

from .observe import stream


class Detector:
    name = "base"

    def reset(self) -> None:
        """Called before each attempt. Clear any per-attempt state here."""

    def score(self, view: dict) -> float:
        """view: observation prefix (steps 0..t) plus per-attempt constants. Return a float."""
        raise NotImplementedError


def run_detector(det: Detector, obs: dict) -> np.ndarray:
    det.reset()
    return np.array([float(det.score(view)) for _, view in stream(obs)])
