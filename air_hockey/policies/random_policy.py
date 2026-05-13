"""Uniform random velocity baseline (useful for smoke testing / comparison)."""

from __future__ import annotations

import numpy as np

from air_hockey.policies.base import BasePolicy


class RandomPolicy(BasePolicy):
    name = "random"

    def __init__(
        self,
        player_id: int,
        action_limit: float = 1.5,
        seed: int | None = None,
    ) -> None:
        super().__init__(player_id)
        self.action_limit = float(action_limit)
        self._rng = np.random.default_rng(seed)

    def act(self, obs: dict) -> np.ndarray:
        return self._rng.uniform(-self.action_limit, self.action_limit, size=2)
