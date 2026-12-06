"""Map and raceline endpoints."""

from __future__ import annotations

from ..server import Request, Response, Router, StudioServer


def _image(app: StudioServer, req: Request) -> Response:
    return Response(app.maps.image(req.params["id"], req.query.get("theme", "dark")), "image/png")


def register(router: Router) -> None:
    router.add("GET", "/api/maps", lambda app, _: {"maps": app.maps.maps()})
    router.add("GET", "/api/maps/<id>/image", _image)
    router.add("GET", "/api/racelines", lambda app, _: {"racelines": app.maps.racelines()})
    router.add("GET", "/api/racelines/compare", lambda app, req: app.maps.compare(req.query.get("a", ""), req.query.get("b", "")))
    router.add("GET", "/api/racelines/<id>", lambda app, req: app.maps.raceline(req.params["id"]))
    router.add("GET", "/api/racelines/<id>/analysis", lambda app, req: app.maps.analysis(req.params["id"]))
    router.add("GET", "/api/maps/workspace", lambda app, _: app.maps.workspace_zones())
