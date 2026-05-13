"""Single-env circular history buffer for puck and striker positions.

Each `write()` advances a monotonic `index`; `get_last_k(k)` returns the k
most-recent frames in chronological order. Used by both the simulator (to
expose recent puck trajectory) and any policy that wants to derive puck
velocity from finite differences.
"""

from __future__ import annotations

import numpy as np


class History:
    def __init__(self, history_len: int) -> None:
        if history_len <= 0:
            raise ValueError(f"history_len must be > 0, got {history_len}")
        self.history_len = int(history_len)
        self.puck_pos = np.zeros((self.history_len, 2), dtype=np.float64)
        self.striker_pos = np.zeros((self.history_len, 2, 2), dtype=np.float64)
        self.index = 0  # total writes performed; slot = index % history_len

    def reset(self) -> None:
        self.puck_pos.fill(0.0)
        self.striker_pos.fill(0.0)
        self.index = 0

    def write(self, puck_pos: np.ndarray, striker_pos: np.ndarray) -> None:
        slot = self.index % self.history_len
        self.puck_pos[slot] = puck_pos
        self.striker_pos[slot] = striker_pos
        self.index += 1

    def get_last_k(self, k: int) -> dict:
        if not (1 <= k <= self.history_len):
            raise ValueError(f"k={k} must satisfy 1 <= k <= history_len={self.history_len}")
        # Indices walking from oldest-of-window to newest. If we've written
        # `index` frames, the most recent is at slot (index - 1) % H, so the
        # chronological window is [index - k, ..., index - 1].
        idxs = (self.index - k + np.arange(k)) % self.history_len
        return {
            "puck_pos": self.puck_pos[idxs].copy(),
            "striker_pos": self.striker_pos[idxs].copy(),
        }
