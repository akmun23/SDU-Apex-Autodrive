"""Map and raceline endpoints."""

from __future__ import annotations

from ..maps import IMPORT_BODY_LIMIT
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
    router.add("POST", "/api/maps/import", lambda app, req: app.maps.import_map(req.body), body_limit=IMPORT_BODY_LIMIT)
    router.add("DELETE", "/api/maps/<id>", lambda app, req: app.maps.delete_map(req.params["id"]))
    router.add("POST", "/api/racelines/import", lambda app, req: app.maps.import_raceline(req.body), body_limit=IMPORT_BODY_LIMIT)
    router.add("DELETE", "/api/racelines/<id>", lambda app, req: app.maps.delete_raceline(req.params["id"]))
