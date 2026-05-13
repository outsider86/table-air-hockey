"""Keyboard-driven policy for the browser demo.

The renderer collects WASD / arrow-key state from the browser and
overwrites this policy's command each tick via :meth:`set_command`.
The :meth:`act` call then just returns that command, clipped to the
action limit. Used by `scripts/run_keyboard_demo.py`.
"""

from __future__ import annotations

import numpy as np

from air_hockey.policies.base import BasePolicy


class KeyboardPolicy(BasePolicy):
    name = "keyboard"

    def __init__(self, player_id: int, action_limit: float = 1.5) -> None:
        super().__init__(player_id)
        self.action_limit = float(action_limit)
        self._command = np.zeros(2, dtype=np.float64)

    def set_command(self, vx: float, vy: float) -> None:
        v = np.array([float(vx), float(vy)])
        norm = float(np.linalg.norm(v))
        if norm > self.action_limit:
            v = v * (self.action_limit / max(norm, 1e-12))
        self._command = v

    def act(self, obs: dict) -> np.ndarray:
        return self._command.copy()
