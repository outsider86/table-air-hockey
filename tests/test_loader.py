"""YAML loader + bundled-configs tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from air_hockey.config import AirHockeyConfig
from air_hockey.loader import load_heuristic_policy, load_physics_config
from air_hockey.policies import HeuristicPolicy

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"


def test_bundled_physics_yaml_loads():
    """The shipped physics.yaml must construct a valid AirHockeyConfig."""
    cfg = load_physics_config(CONFIGS / "physics.yaml")
    assert isinstance(cfg, AirHockeyConfig)
    assert cfg.dt > 0
    assert cfg.table_length > 0 and cfg.table_width > 0


def test_bundled_left_yaml_loads():
    cfg = load_physics_config(CONFIGS / "physics.yaml")
    pol = load_heuristic_policy(CONFIGS / "player_left.yaml", cfg)
    assert isinstance(pol, HeuristicPolicy)
    assert pol.player_id == 0


def test_bundled_right_yaml_loads():
    cfg = load_physics_config(CONFIGS / "physics.yaml")
    pol = load_heuristic_policy(CONFIGS / "player_right.yaml", cfg)
    assert isinstance(pol, HeuristicPolicy)
    assert pol.player_id == 1


def test_loader_rejects_unknown_key(tmp_path: Path):
    """Typos in the YAML should fail loudly via dataclass TypeError."""
    p = tmp_path / "bad.yaml"
    p.write_text("dt: 0.02\nunknown_field: 1.0\n")
    with pytest.raises(TypeError):
        load_physics_config(p)


def test_loader_rejects_non_mapping_yaml(tmp_path: Path):
    p = tmp_path / "list.yaml"
    p.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_physics_config(p)


def test_loader_requires_player_id(tmp_path: Path):
    p = tmp_path / "no_id.yaml"
    p.write_text("action_limit: 1.0\n")
    cfg = AirHockeyConfig()
    with pytest.raises(ValueError, match="player_id"):
        load_heuristic_policy(p, cfg)


def test_bundled_yamls_match_dataclass_defaults():
    """The bundled physics.yaml's keys should match AirHockeyConfig fields,
    catching silent drift if either side adds a parameter the other doesn't."""
    import yaml
    with open(CONFIGS / "physics.yaml") as f:
        data = yaml.safe_load(f)
    cfg = AirHockeyConfig()
    cfg_fields = {f.name for f in cfg.__dataclass_fields__.values()}
    yaml_keys = set(data.keys())
    # Every YAML key must be a real field.
    extra = yaml_keys - cfg_fields
    assert not extra, f"physics.yaml has stray keys: {extra}"
    # The YAML should cover every field (so changing a default in YAML
    # actually takes effect; otherwise it'd silently inherit the dataclass).
    missing = cfg_fields - yaml_keys
    assert not missing, f"physics.yaml is missing fields: {missing}"


def test_bundled_player_yamls_match_constructor_kwargs():
    import inspect
    import yaml
    sig = inspect.signature(HeuristicPolicy.__init__)
    pol_kwargs = {name for name, p in sig.parameters.items()
                  if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
                  and name not in ("self", "cfg")}
    # Keyword-only ones EXCEPT `cfg`, but `player_id` is positional.
    for path in (CONFIGS / "player_left.yaml", CONFIGS / "player_right.yaml"):
        with open(path) as f:
            data = yaml.safe_load(f)
        keys = set(data.keys())
        extra = keys - pol_kwargs
        assert not extra, f"{path} has stray keys: {extra}"
