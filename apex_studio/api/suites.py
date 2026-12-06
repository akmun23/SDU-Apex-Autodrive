"""Test suite endpoints."""

from __future__ import annotations

from ..server import Response, Router


def register(router: Router) -> None:
    router.add("GET", "/api/tests/suites", lambda app, _: {"suites": app.suites.suites()})
    router.add("POST", "/api/tests/run", lambda app, req: Response.json(app.suites.run(req.body), 202))
