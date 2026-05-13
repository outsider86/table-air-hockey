#!/usr/bin/env python
"""Run N matches between the two YAML-configured policies and print stats.

  python scripts/benchmark_policy.py --episodes 200

Defaults use configs/physics.yaml, configs/player_left.yaml,
configs/player_right.yaml. Point at different YAMLs to compare tunings.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from air_hockey.env import AirHockeyEnv  # noqa: E402
from air_hockey.loader import load_heuristic_policy, load_physics_config  # noqa: E402

DEFAULT_PHYSICS = ROOT / "configs" / "physics.yaml"
DEFAULT_LEFT = ROOT / "configs" / "player_left.yaml"
DEFAULT_RIGHT = ROOT / "configs" / "player_right.yaml"


def run_match(env: AirHockeyEnv, left, right) -> dict:
    obs = env.reset()
    left.reset()
    right.reset()
    for t in range(env.cfg.max_episode_steps):
        a0 = left.act(obs)
        a1 = right.act(obs)
        res = env.step(np.stack([a0, a1], axis=0))
        obs = res.obs
        if res.terminated:
            return {"winner": "left" if res.info["right_goal"] else "right",
                    "steps": t + 1}
        if res.truncated:
            return {"winner": "tie", "steps": t + 1}
    return {"winner": "tie", "steps": env.cfg.max_episode_steps}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--physics", default=str(DEFAULT_PHYSICS))
    p.add_argument("--left", default=str(DEFAULT_LEFT))
    p.add_argument("--right", default=str(DEFAULT_RIGHT))
    p.add_argument("--episodes", type=int, default=200)
    args = p.parse_args()

    cfg = load_physics_config(args.physics)
    env = AirHockeyEnv(cfg)
    left = load_heuristic_policy(args.left, cfg)
    right = load_heuristic_policy(args.right, cfg)

    wins = {"left": 0, "right": 0, "tie": 0}
    step_total = 0
    t0 = time.time()
    for _ in range(args.episodes):
        result = run_match(env, left, right)
        wins[result["winner"]] += 1
        step_total += result["steps"]
    elapsed = time.time() - t0

    total = args.episodes
    print(f"\nphysics = {args.physics}")
    print(f"left    = {args.left}")
    print(f"right   = {args.right}")
    print(f"\n{total} episodes, max_steps={cfg.max_episode_steps}")
    print(f"  L wins: {wins['left']:4d}  ({100*wins['left']/total:5.1f}%)")
    print(f"  R wins: {wins['right']:4d}  ({100*wins['right']/total:5.1f}%)")
    print(f"  ties  : {wins['tie']:4d}  ({100*wins['tie']/total:5.1f}%)")
    print(f"  avg episode length: {step_total/total:.1f} steps")
    print(f"  throughput: {step_total/elapsed:.0f} env-steps/sec, {elapsed:.2f}s total")


if __name__ == "__main__":
    main()
