#!/usr/bin/env python
"""Render two heuristic policies playing each other (or a human vs one).

The game is initialized from three YAML files at the repo root:

  configs/physics.yaml        — table layout, dynamics, episode behavior
  configs/player_left.yaml    — left (blue) striker's heuristic knobs
  configs/player_right.yaml   — right (red) striker's heuristic knobs

Edit a YAML in place and re-run.

Examples
--------
Default (heuristic vs heuristic):

    python scripts/run_heuristic_duel.py

Play against the right-side heuristic with the keyboard (WASD = left):

    python scripts/run_heuristic_duel.py --keyboard left

Two different policy tunings:

    python scripts/run_heuristic_duel.py \\
        --left configs/player_left.yaml \\
        --right experiments/aggressive.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from air_hockey.loader import load_heuristic_policy, load_physics_config  # noqa: E402
from air_hockey.rendering import MixedRunner, PolicyDuelRunner, build_app  # noqa: E402

DEFAULT_PHYSICS = ROOT / "configs" / "physics.yaml"
DEFAULT_LEFT = ROOT / "configs" / "player_left.yaml"
DEFAULT_RIGHT = ROOT / "configs" / "player_right.yaml"


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--physics", default=str(DEFAULT_PHYSICS),
                   help="Path to physics + layout YAML.")
    p.add_argument("--left", default=str(DEFAULT_LEFT),
                   help="Path to left player YAML.")
    p.add_argument("--right", default=str(DEFAULT_RIGHT),
                   help="Path to right player YAML.")
    p.add_argument("--keyboard", default=None, choices=("left", "right"),
                   help="If set, drive that side from the browser keyboard; "
                        "the OTHER side runs the corresponding YAML policy.")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--fps", type=int, default=60)
    args = p.parse_args()

    cfg = load_physics_config(args.physics)
    left_policy = load_heuristic_policy(args.left, cfg)
    right_policy = load_heuristic_policy(args.right, cfg)

    if args.keyboard is not None:
        # One human side; the OPPOSITE YAML provides the policy.
        if args.keyboard == "left":
            ai_policy = right_policy
            kb_side = 0
        else:
            ai_policy = left_policy
            kb_side = 1
        runner = MixedRunner(policy=ai_policy, keyboard_player=kb_side,
                             cfg=cfg, fps=args.fps)
    else:
        runner = PolicyDuelRunner(left_policy, right_policy, cfg=cfg, fps=args.fps)

    app = build_app(runner)
    import uvicorn
    host_display = "localhost" if args.host == "0.0.0.0" else args.host
    print(f"[duel] physics = {args.physics}")
    print(f"[duel] left    = {args.left}")
    print(f"[duel] right   = {args.right}")
    print(f"[duel] open http://{host_display}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
