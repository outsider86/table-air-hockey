"""YAML loaders for physics and heuristic-policy parameters.

Two files describe a fully-configured game:

  * `configs/physics.yaml` -> `AirHockeyConfig` via :func:`load_physics_config`.
  * `configs/player_*.yaml` -> `HeuristicPolicy` via :func:`load_heuristic_policy`.

The YAML schema mirrors the dataclass/constructor fields one-for-one.
Unknown keys raise `TypeError` at construction time (cheap typo guard).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from air_hockey.config import AirHockeyConfig
from air_hockey.policies import HeuristicPolicy


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(
            f"YAML config {str(path)!r} must be a mapping, got {type(data).__name__}"
        )
    return data


def load_physics_config(path: str | Path) -> AirHockeyConfig:
    """Build an :class:`AirHockeyConfig` from a YAML file.

    Every key in the YAML maps to a field of the dataclass; missing
    fields fall back to dataclass defaults.
    """
    return AirHockeyConfig(**_load_yaml(path))


def load_heuristic_policy(path: str | Path, cfg: AirHockeyConfig) -> HeuristicPolicy:
    """Build a :class:`HeuristicPolicy` from a YAML file.

    The YAML must include `player_id` (0 or 1). All other keys are passed
    to `HeuristicPolicy.__init__` as kwargs.
    """
    data = _load_yaml(path)
    if "player_id" not in data:
        raise ValueError(f"YAML config {str(path)!r} must include 'player_id'")
    player_id = int(data.pop("player_id"))
    return HeuristicPolicy(player_id=player_id, cfg=cfg, **data)
