"""Controller parameter and overlay endpoints."""

from __future__ import annotations

from ..server import Router


def register(router: Router) -> None:
    router.add("GET", "/api/params", lambda app, _: {"profiles": app.params.profiles()})
    router.add("GET", "/api/params/diff", lambda app, req: app.params.diff(req.query.get("a", ""), req.query.get("b", "")))
    router.add("GET", "/api/params/overlays", lambda app, _: {"overlays": app.params.overlays()})
    router.add("POST", "/api/params/overlay", lambda app, req: app.params.save_overlay(req.body))
    router.add("DELETE", "/api/params/overlay/<name>", lambda app, req: app.params.delete_overlay(req.params["name"]))
    router.add("GET", "/api/params/<profile>", lambda app, req: app.params.profile(req.params["profile"]))
