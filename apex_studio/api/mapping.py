"""Mapping run endpoints."""

from __future__ import annotations

from ..server import Request, Response, Router, StudioServer


def _options(app: StudioServer, req: Request) -> dict:
    if req.query.get("refresh") == "1":
        app.system.refresh()
    return app.mapping.options()


def register(router: Router) -> None:
    router.add("GET", "/api/mapping/options", _options)
    router.add("GET", "/api/mapping/live", lambda app, _: app.mapping.live())
    router.add("POST", "/api/mapping/start", lambda app, req: Response.json(app.mapping.start(req.body), 202))
    router.add("POST", "/api/mapping/import", lambda app, req: app.mapping.import_map(req.body))
