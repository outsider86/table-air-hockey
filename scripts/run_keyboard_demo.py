#!/usr/bin/env python
"""Browser keyboard demo. Both strikers driven by the keyboard.

The physics + layout come from configs/physics.yaml. WASD = left (blue),
arrow keys = right (red). Hold two keys for diagonals.

  pip install fastapi uvicorn pyyaml
  python scripts/run_keyboard_demo.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from air_hockey.loader import load_physics_config  # noqa: E402
from air_hockey.rendering import KeyboardRunner, build_app  # noqa: E402

DEFAULT_PHYSICS = ROOT / "configs" / "physics.yaml"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--physics", default=str(DEFAULT_PHYSICS))
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--fps", type=int, default=60)
    args = p.parse_args()

    cfg = load_physics_config(args.physics)
    runner = KeyboardRunner(cfg=cfg, fps=args.fps)
    app = build_app(runner)

    import uvicorn
    host_display = "localhost" if args.host == "0.0.0.0" else args.host
    print(f"[demo] physics = {args.physics}")
    print(f"[demo] open http://{host_display}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
