"""FastAPI + WebSocket server for live visualization.

The server hosts a static HTML/JS frontend that connects via WebSocket;
each tick it asks the underlying *runner* for one simulation step and
forwards the resulting snapshot to the browser. The runner is the only
piece that varies between modes (keyboard demo, heuristic duel, etc.) —
it just needs a `fps` int and `step_once() -> snapshot` method, plus an
optional `update_action(player_1, player_2)` hook for keyboard input.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Protocol

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, HTMLResponse
    from fastapi.staticfiles import StaticFiles
    _FASTAPI_OK = True
    _FASTAPI_ERR: Exception | None = None
except ImportError as _e:  # pragma: no cover
    _FASTAPI_OK = False
    _FASTAPI_ERR = _e
    FastAPI = None  # type: ignore[assignment]
    WebSocket = None  # type: ignore[assignment]
    WebSocketDisconnect = None  # type: ignore[assignment]
    FileResponse = None  # type: ignore[assignment]
    HTMLResponse = None  # type: ignore[assignment]
    StaticFiles = None  # type: ignore[assignment]


WEB_DIR = Path(__file__).parent / "web"


class Runner(Protocol):
    fps: int

    def step_once(self) -> dict:
        ...

    def update_action(self, player_1: list[float], player_2: list[float]) -> None:
        ...


def build_app(runner: Runner):
    """Build the FastAPI app for the given runner.

    The runner's `step_once()` is called once per WebSocket tick. If the
    runner supports `update_action`, the server forwards the latest
    browser keyboard state to it.
    """
    if not _FASTAPI_OK:  # pragma: no cover
        raise ImportError(
            "FastAPI/uvicorn are required for the renderer. "
            "Install with `pip install fastapi uvicorn`."
        ) from _FASTAPI_ERR

    app = FastAPI()

    # Aggressive no-cache headers on every response. The browser otherwise
    # holds onto an old `app.js` / `index.html` across server restarts and
    # silently shows stale UI (e.g. missing the forward-limit overlay).
    @app.middleware("http")
    async def _no_cache(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    # Cache-busting token stamped into the served HTML so the browser
    # treats each server-restart's CSS/JS as a new resource. Belt-and-
    # suspenders alongside the no-cache headers above; some browsers
    # silently ignore the headers for disk-cached entries.
    import time as _time
    _version = str(int(_time.time()))

    @app.get("/")
    async def index():
        html = (WEB_DIR / "index.html").read_text()
        html = (
            html
            .replace('/static/style.css', f'/static/style.css?v={_version}')
            .replace('/static/app.js', f'/static/app.js?v={_version}')
        )
        return HTMLResponse(html)

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        await websocket.accept()
        tick = 1.0 / max(1, getattr(runner, "fps", 50))
        accepts_input = hasattr(runner, "update_action")

        async def receiver():
            try:
                while True:
                    msg = await websocket.receive_text()
                    try:
                        data = json.loads(msg)
                    except json.JSONDecodeError:
                        continue
                    if accepts_input and data.get("type") == "action":
                        runner.update_action(
                            data.get("player_1", [0.0, 0.0]),
                            data.get("player_2", [0.0, 0.0]),
                        )
            except WebSocketDisconnect:
                return

        recv_task = asyncio.create_task(receiver())
        try:
            while True:
                snapshot = runner.step_once()
                await websocket.send_text(json.dumps(snapshot))
                await asyncio.sleep(tick)
        except WebSocketDisconnect:
            pass
        finally:
            recv_task.cancel()

    return app
