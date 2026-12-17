"""Loopback HTTP, typed responses and an event stream for Studio jobs."""

from __future__ import annotations

import hmac
import json
import logging
import mimetypes
import re
import secrets
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty
from typing import Any, BinaryIO, Callable
from urllib.parse import parse_qs, unquote, urlsplit

from apex_studio.core.jobs import JobManager
from apex_studio.core.paths import ApiError, IMAGE_LIMIT, REPO, TEXT_LIMIT, init_workspace, open_file

CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
       "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
WEB = Path(__file__).resolve().parents[1] / "web"
_MUTATIONS = {"POST", "PUT", "DELETE"}


def _invalid_constant(value: str) -> None:
    raise ValueError(f"{value} is outside the JSON number grammar.")


@dataclass
class Request:
    params: dict[str, str]
    query: dict[str, str]
    body: dict[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    body: bytes | Callable[[BinaryIO], None]
    content_type: str
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def json(cls, data: dict[str, Any], status: int = 200) -> Response:
        return cls(json.dumps(data, ensure_ascii=True, allow_nan=False).encode(), "application/json; charset=utf-8", status)


Handler = Callable[["StudioServer", Request], "dict[str, Any] | Response"]


class Router:
    def __init__(self) -> None:
        self.routes: list[tuple[str, str, re.Pattern[str], Handler]] = []
        self.body_limits: dict[tuple[str, str], int] = {}

    def add(self, method: str, path: str, handler: Handler, *, body_limit: int = TEXT_LIMIT) -> None:
        self.body_limits[method, path] = body_limit
        parts = path.split("/")
        pattern = "/".join(
            f"(?P<{part[1:-1]}>[^/]+)" if part.startswith("<") and part.endswith(">") else re.escape(part)
            for part in parts
        )
        self.routes.append((method, path, re.compile(pattern), handler))

    def body_limit(self, method: str, path: str) -> int:
        """The largest JSON body the route accepts; routes that take no uploads keep the default."""
        return next((self.body_limits[verb, template] for verb, template, pattern, _ in self.routes
                     if verb == method and pattern.fullmatch(path)), TEXT_LIMIT)

    def resolve(self, method: str, path: str) -> tuple[Handler, dict[str, str]]:
        for verb, _, pattern, handler in self.routes:
            if verb == method and (match := pattern.fullmatch(path)):
                return handler, match.groupdict()
        raise ApiError(404, "not_found", "Endpoint does not exist.")


def job_events(jobs: JobManager) -> Response:
    def stream(output: BinaryIO) -> None:
        events = jobs.subscribe()
        try:
            output.write(b": connected\n\n")
            output.flush()
            while True:
                try:
                    event = events.get(timeout=15)
                except Empty:
                    output.write(b": keep-alive\n\n")
                else:
                    output.write(b"event: job\ndata: " + json.dumps(event).encode() + b"\n\n")
                output.flush()
        finally:
            jobs.unsubscribe(events)

    return Response(stream, "text/event-stream; charset=utf-8")


def register_all(router: Router) -> None:
    """Register every domain's endpoints; domains import this module, so they load here."""
    from apex_studio.core import system
    from apex_studio.maps import catalog as maps
    from apex_studio.optimizer import searches
    from apex_studio.repo import browser, suites
    from apex_studio.runs import routes as runs
    from apex_studio.sim import mapping, params, trials

    for module in (system, browser, maps, runs, trials, mapping, searches, params, suites):
        module.register(router)


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, workspace: Path, *, root: Path = REPO, web: Path = WEB,
                 runs_dir: Path | None = None):
        from apex_studio.optimizer.searches import Optimizer
        from apex_studio.repo.browser import Repository
        from apex_studio.core.system import System
        from apex_studio.repo.components import ComponentView
        from apex_studio.sim.mapping import Mapping
        from apex_studio.maps.catalog import MapCatalog
        from apex_studio.sim.params import Params
        from apex_studio.runs.catalog import Runs
        from apex_studio.sim.trials import Sim
        from apex_studio.repo.suites import Suites

        super().__init__(("127.0.0.1", port), StudioRequestHandler)
        try:
            self.token = secrets.token_urlsafe(24)
            self.web = web.resolve()
            self.workspace = workspace.resolve()
            init_workspace(self.workspace)
            self.jobs = JobManager(self.workspace)
            self.repository = Repository(root.resolve())
            self.components = ComponentView(self.repository, lambda: self.router.routes)
            self.maps = MapCatalog(self.repository.root, self.workspace)
            self.optimizer = Optimizer(self.workspace, self.maps, self.jobs)
            self.runs = Runs(runs_dir or self.repository.root / "live_runs", self.workspace, self.maps)
            self.system = System(self.repository.root, self.workspace)
            self.params = Params(self.repository.root, self.workspace)
            self.sim = Sim(self)
            self.mapping = Mapping(self)
            self.suites = Suites(self)
            self.router = Router()
            register_all(self.router)
            self.jobs.recover()
            self.sim.watch()
        except BaseException:
            self.server_close()
            raise


class StudioRequestHandler(BaseHTTPRequestHandler):
    server: StudioServer
    timeout = 20

    def do_GET(self) -> None:
        self.dispatch()

    do_HEAD = do_POST = do_PUT = do_DELETE = do_GET

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        port = self.server.server_port
        if self.headers.get_all("Host") not in ([f"127.0.0.1:{port}"], [f"localhost:{port}"]):
            self.respond(Response.json({"error": {"code": "invalid_host",
                                                   "message": "Use a loopback host and the Studio port."}}, 403))
            return False
        return True

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        path = unquote(getattr(self, "path", "").partition("?")[0])
        if path == "/api" or path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_error(self, code: int, message: str | None = None, _explain: str | None = None) -> None:
        detail = HTTPStatus(code).phrase + "."
        self.respond(Response.json({"error": {"code": "http_error", "message": detail}}, code))

    def dispatch(self) -> None:
        try:
            payload = (self.json_body(self.headers["Host"], self.server.router.body_limit(self.command, urlsplit(self.path).path))
                       if self.command in _MUTATIONS else {})
            try:
                target = urlsplit(self.path)
                path = unquote(target.path, errors="strict")
                query = {key: values[-1] for key, values in
                         parse_qs(target.query, keep_blank_values=True, max_num_fields=32, errors="strict").items()}
            except ValueError as exc:
                raise ApiError(400, "invalid_url", "Request URL is invalid.") from exc
            if target.scheme or target.netloc or target.fragment or not path.startswith("/"):
                raise ApiError(400, "invalid_url", "Request URL is invalid.")
            is_api = path == "/api" or path.startswith("/api/")
            method = "GET" if self.command == "HEAD" else self.command
            if is_api:
                handler, params = self.server.router.resolve(method, path)
                result = handler(self.server, Request(params, query, payload))
                response = result if isinstance(result, Response) else Response.json(result)
            elif method == "GET":
                response = self.static(path)
            else:
                raise ApiError(404, "not_found", "Endpoint does not exist.")
        except ApiError as exc:
            response = Response.json({"error": {"code": exc.code, "message": exc.message}}, exc.status)
        except (ConnectionError, TimeoutError):
            return
        except Exception:
            logging.exception("Apex Studio request failed")
            response = Response.json({"error": {"code": "internal_error", "message": "Studio could not process the request."}}, 500)
        self.respond(response)

    def respond(self, response: Response) -> None:
        try:
            self.send_response(response.status)
            if response.content_type.startswith("text/html"):
                self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", response.content_type)
            if isinstance(response.body, bytes):
                self.send_header("Content-Length", str(len(response.body)))
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                if isinstance(response.body, bytes):
                    self.wfile.write(response.body)
                else:
                    response.body(self.wfile)
        except (ConnectionError, TimeoutError):
            pass

    def json_body(self, host: str, limit: int = TEXT_LIMIT) -> dict[str, Any]:
        if self.headers.get_all("Origin") != [f"http://{host}"]:
            raise ApiError(403, "invalid_origin", "Origin must match the Studio address.")
        tokens = self.headers.get_all("X-Apex-Token")
        if not tokens or len(tokens) != 1 or not hmac.compare_digest(tokens[0].encode(), self.server.token.encode()):
            raise ApiError(403, "invalid_token", "Studio token is missing or invalid.")
        types = self.headers.get_all("Content-Type")
        if not types or len(types) != 1 or self.headers.get_content_type() != "application/json":
            raise ApiError(415, "invalid_content_type", "Send an application/json body.")
        lengths = self.headers.get_all("Content-Length")
        if self.headers.get("Transfer-Encoding") or not lengths or len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0]):
            raise ApiError(400, "invalid_length", "Send a valid Content-Length header.")
        length = int(lengths[0])
        if length > limit:
            raise ApiError(413, "body_too_large", f"Request exceeds {limit / (1 << 20):g} MiB.")
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Body length does not match Content-Length.")
            data = json.loads(raw, parse_constant=_invalid_constant)
        except (ValueError, RecursionError) as exc:
            raise ApiError(400, "invalid_json", "Send a valid JSON object.") from exc
        if not isinstance(data, dict):
            raise ApiError(400, "invalid_json", "Send a JSON object.")
        return data

    def static(self, path: str) -> Response:
        if path in ("/", "/index.html"):
            name = "index.html"
        elif path.startswith(("/css/", "/js/", "/assets/")):
            name = path[1:]
        else:
            raise ApiError(404, "not_found", "Page does not exist.")
        content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        if name.endswith((".js", ".mjs")):
            content_type = "text/javascript"
        limit = IMAGE_LIMIT if content_type.startswith("image/") else TEXT_LIMIT
        with open_file(self.server.web, name) as (stream, info):
            data = stream.read(limit + 1) if info.st_size <= limit else b""
            if info.st_size > limit or len(data) > limit:
                return Response.json({"size": max(info.st_size, len(data)), "truncated": True})
        if name == "index.html":
            data = data.replace(b"__APEX_TOKEN__", self.server.token.encode())
        if content_type.startswith("text/"):
            content_type += "; charset=utf-8"
        return Response(data, content_type)
