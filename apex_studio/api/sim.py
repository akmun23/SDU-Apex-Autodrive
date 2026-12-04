"""Unity batchmode trial endpoints."""

from __future__ import annotations

from ..server import Request, Response, Router, StudioServer


def _options(app: StudioServer, req: Request) -> dict:
    if req.query.get("refresh") == "1":
        app.system.refresh()
    return app.sim.options(req.query.get("track", "practice"))


def register(router: Router) -> None:
    router.add("GET", "/api/sim/options", _options)
    router.add("GET", "/api/sim/live", lambda app, _: app.sim.live())
    router.add("POST", "/api/sim/plan", lambda app, req: app.sim.plan(req.body).describe())
    router.add("POST", "/api/sim/start", lambda app, req: Response.json(app.sim.start(req.body), 202))
