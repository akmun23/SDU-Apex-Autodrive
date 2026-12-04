from __future__ import annotations

import http.client
import json
import sys
import threading
from io import BytesIO
from queue import Empty
from types import SimpleNamespace

import pytest

from apex_studio.api import register_all
from apex_studio.api.repo import Repository
from apex_studio.api.system import System
from apex_studio.jobs import JobManager
from apex_studio.maps import MapCatalog
from apex_studio.paths import init_workspace
from apex_studio.runs import Runs
from apex_studio.server import CSP, WEB, Router, StudioRequestHandler, StudioServer, job_events


@pytest.fixture
def app(tmp_path):
    init_workspace(tmp_path)
    router = Router()
    register_all(router)
    maps = MapCatalog(tmp_path, tmp_path)
    return SimpleNamespace(
        maps=maps, runs=Runs(tmp_path / "live_runs", tmp_path, maps),
        server_port=8700, token="fixture-token", web=WEB, jobs=JobManager(tmp_path),
        repository=Repository(tmp_path), system=System(tmp_path, tmp_path), router=router,
    )


def local_request(app, method, path, headers=None, body=b""):
    """Drive the HTTP handler with an in-memory request and response stream."""
    fields = {"Host": f"127.0.0.1:{app.server_port}", **(headers or {})}
    lines = [f"{method} {path} HTTP/1.1", *(f"{key}: {value}" for key, value in fields.items()), "", ""]
    received = BytesIO("\r\n".join(lines).encode() + body)
    output = BytesIO()
    transport = SimpleNamespace(makefile=lambda *_: received, sendall=output.write, settimeout=lambda _: None)
    StudioRequestHandler(transport, ("127.0.0.1", 1), app)
    head, payload = output.getvalue().split(b"\r\n\r\n", 1)
    status, *raw_headers = head.decode().split("\r\n")
    parsed = dict(line.split(": ", 1) for line in raw_headers)
    return int(status.split()[1]), parsed, payload


def test_http_host_static_headers_and_404(app):
    status, headers, payload = local_request(app, "GET", "/")
    assert status == 200 and headers["Content-Type"] == "text/html; charset=utf-8"
    assert headers["Content-Security-Policy"] == CSP
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Cache-Control"] == "no-store"
    assert b'<meta name="apex-token" content="fixture-token">' in payload
    assert b"__APEX_TOKEN__" not in payload
    assert b'<script type="module" src="/js/main.js">' in payload
    for path, mime in [("/js/main.js", "text/javascript"), ("/css/base.css", "text/css"), ("/assets/mark.svg", "image/svg+xml")]:
        status, headers, body = local_request(app, "GET", path, {"Host": "localhost:8700"})
        assert status == 200 and headers["Content-Type"].startswith(mime)
        assert body
    status, headers, payload = local_request(app, "GET", "/api/missing")
    assert status == 404 and headers["Cache-Control"] == "no-store"
    assert json.loads(payload)["error"]["code"] == "not_found"
    assert local_request(app, "GET", "/js/%2e%2e/index.html")[0] == 400
    assert local_request(app, "GET", "/%61pi/jobs", {"Host": "localhost"})[0] == 403
    assert local_request(app, "GET", "/api/jobs", {"Host": "127.0.0.1:8701"})[0] == 403
    assert local_request(app, "GET", "/api/jobs", {"Host": "elsewhere:8700"})[0] == 403
    assert local_request(app, "OPTIONS", "/api/jobs", {"Host": "elsewhere:8700"})[0] == 403


def test_mutations_require_matching_origin_json_and_token(app):
    valid = {"Origin": "http://127.0.0.1:8700", "Content-Type": "application/json",
             "X-Apex-Token": app.token, "Content-Length": "2"}
    bad = [
        ({"Origin": "http://localhost:8700"}, 403, "invalid_origin"),
        ({"Origin": "https://127.0.0.1:8700"}, 403, "invalid_origin"),
        ({"X-Apex-Token": "unknown"}, 403, "invalid_token"),
        ({"Content-Type": "text/plain"}, 415, "invalid_content_type"),
        ({"Content-Length": "0"}, 400, "invalid_json"),
        ({"Content-Length": "1048577"}, 413, "body_too_large"),
        ({"Transfer-Encoding": "chunked"}, 400, "invalid_length"),
    ]
    for headers, expected, code in bad:
        status, response, data = local_request(app, "POST", "/api/refresh", {**valid, **headers}, b"{}")
        assert status == expected and response["Cache-Control"] == "no-store"
        assert json.loads(data)["error"]["code"] == code
    status, _, data = local_request(app, "POST", "/api/refresh", valid, b"{}")
    assert status == 200 and json.loads(data) == {"ok": True}
    assert local_request(app, "POST", "/api/refresh", valid, b"[]")[0] == 400
    assert local_request(app, "DELETE", "/api/missing", {"Content-Length": "2"}, b"{}")[0] == 403
    assert local_request(app, "PUT", "/api/missing", valid, b"{}")[0] == 404


def test_sse_stream_formats_keepalive_and_unsubscribes():
    timeouts = []
    subscriptions = []

    def get(timeout):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            raise Empty
        if len(timeouts) == 2:
            return {"state": "running"}
        raise BrokenPipeError

    queue = SimpleNamespace(get=get)
    manager = SimpleNamespace(subscribe=lambda: queue, unsubscribe=subscriptions.append)
    output = BytesIO()
    stream = job_events(manager)
    with pytest.raises(BrokenPipeError):
        stream.body(output)
    assert timeouts == [15, 15, 15]
    assert subscriptions == [queue]
    assert output.getvalue() == b': connected\n\n: keep-alive\n\nevent: job\ndata: {"state": "running"}\n\n'


@pytest.fixture
def loopback(tmp_path):
    try:
        server = StudioServer(0, tmp_path)
    except PermissionError as exc:
        pytest.skip(f"Loopback sockets unavailable: {exc}")
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)


def test_loopback_transport_and_port(loopback):
    assert loopback.server_address == ("127.0.0.1", loopback.server_port)
    assert loopback.server_port > 0
    connection = http.client.HTTPConnection("127.0.0.1", loopback.server_port, timeout=3)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Security-Policy") == CSP
        assert loopback.token.encode() in response.read()
        connection.request("GET", "/api/jobs", headers={"Host": "invalid.local"})
        response = connection.getresponse()
        assert response.status == 403
        assert json.loads(response.read())["error"]["code"] == "invalid_host"
        connection.request("GET", "/api/jobs")
        response = connection.getresponse()
        assert response.status == 200 and json.loads(response.read()) == {"jobs": []}
    finally:
        connection.close()


def test_loopback_sse_publishes_job_changes(loopback):
    connection = http.client.HTTPConnection("127.0.0.1", loopback.server_port, timeout=3)
    try:
        connection.request("GET", "/api/events")
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type").startswith("text/event-stream")
        assert response.getheader("Cache-Control") == "no-store"
        assert response.readline() == b": connected\n"
        assert response.readline() == b"\n"
        job = loopback.jobs.start("test", "SSE example", [sys.executable, "-c", "print(42)"], loopback.workspace)
        for state in ("queued", "running", "succeeded"):
            assert response.readline() == b"event: job\n"
            data = json.loads(response.readline().removeprefix(b"data: "))
            assert data["id"] == job["id"] and data["state"] == state
            assert response.readline() == b"\n"
        response.close()
    finally:
        connection.close()
