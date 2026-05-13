from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv
from air_hockey.loader import load_heuristic_policy, load_physics_config
from air_hockey.types import PLAYER_LEFT, PLAYER_RIGHT, SimState, StepResult


def _lazy_gym_env(*args, **kwargs):
    # Lazy import so the base package doesn't require gymnasium.
    from air_hockey.gym_env import AirHockeyGymEnv
    return AirHockeyGymEnv(*args, **kwargs)


AirHockeyGymEnv = _lazy_gym_env

__all__ = [
    "AirHockeyConfig",
    "AirHockeyEnv",
    "AirHockeyGymEnv",
    "PLAYER_LEFT",
    "PLAYER_RIGHT",
    "SimState",
    "StepResult",
    "load_physics_config",
    "load_heuristic_policy",
]
