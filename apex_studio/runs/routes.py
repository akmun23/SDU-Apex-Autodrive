"""Run inspection and explicit analysis job endpoints."""

from __future__ import annotations

import re
import shlex

from apex_studio.runs.recording_analysis import analyze_recording
from apex_studio.runs.report import analysis_command, start_analysis
from apex_studio.core.paths import ApiError, TEXT_LIMIT, open_file
from apex_studio.runs.catalog import LOGS, REPORT, Run
from apex_studio.core.server import Request, Response, Router, StudioServer


def _integer(raw: str, minimum: int, maximum: int, label: str) -> int:
    if re.fullmatch(r"-?[0-9]{1,18}", raw) and minimum <= (value := int(raw)) <= maximum:
        return value
    raise ApiError(400, "invalid_range", f"{label} must be between {minimum} and {maximum}.")


def _points(req: Request, default: int) -> int:
    return _integer(req.query.get("max_points", str(default)), 2, 4000, "Point limit")


def _active(app: StudioServer) -> set[str]:
    return {job["links"]["run_id"] for job in app.jobs.list()
            if job["state"] == "running" and job.get("links", {}).get("run_id")}


def _run(app: StudioServer, req: Request) -> Run:
    return app.runs.find(req.params["id"])


def _series(app: StudioServer, req: Request) -> dict:
    run = _run(app, req)
    lap = req.query.get("lap", "all")
    if lap != "all":
        _integer(lap, 0, 99_999, "Lap")
    names = req.query.get("cols", "").split(",")
    return app.runs.cycles(run).series(names, lap, req.query.get("x", "progress_m"), _points(req, 1500))


def _path(app: StudioServer, req: Request) -> dict:
    return app.runs.path(_run(app, req), req.query.get("source", "map_pose"), _points(req, 4000))


def _topic(app: StudioServer, req: Request) -> dict:
    return app.runs.topic(_run(app, req), req.query.get("name", ""), req.query.get("field", ""), _points(req, 2000))


def _logs(app: StudioServer, req: Request) -> dict:
    run = _run(app, req)
    name = req.params["name"]
    if name not in LOGS:
        raise ApiError(404, "log_not_found", "Choose a listed run log.")
    limit = _integer(req.query.get("limit", "65536"), 1, 65536, "Byte limit")
    offset = _integer(req.query.get("offset", "0"), -1, 10**18 - 1, "Offset")
    directory, filename = run.directory, LOGS[name]
    if name == "analysis":
        job = next((j for j in app.jobs.list() if j["kind"] == "analysis-docker"
                    and j.get("links", {}).get("run_id") == run.id), None)
        if job:
            directory, filename = app.jobs.directory, job["id"] + ".log"
    if run.source == "imported":
        raise ApiError(404, "log_not_found", "Imported recordings have no run logs.")
    with open_file(directory, filename) as (stream, info):
        start = max(0, info.st_size - 65536) if offset == -1 else min(offset, info.st_size)
        stream.seek(start)
        raw = stream.read(limit)
    return dict(name=name, size=info.st_size, offset=start, next_offset=start + len(raw), text=raw.decode(errors="replace"))


def _analysis_preview(app: StudioServer, req: Request) -> dict:
    argv = analysis_command(app, _run(app, req))
    return dict(argv_summary=shlex.join(argv), env_summary={})


def _analyze(app: StudioServer, req: Request) -> Response:
    return Response.json({"job": start_analysis(app, _run(app, req))}, 202)


def _download(app: StudioServer, req: Request) -> Response:
    run = _run(app, req)
    if run.source != "trial":
        raise ApiError(404, "report_unavailable", "This recording has no report.")
    with open_file(run.directory, REPORT) as (stream, info):
        if info.st_size > TEXT_LIMIT:
            return Response.json({"name": REPORT, "size": info.st_size, "truncated": True})
        data = stream.read(TEXT_LIMIT + 1)
    if len(data) > TEXT_LIMIT:
        return Response.json({"name": REPORT, "size": len(data), "truncated": True})
    return Response(data, "application/json", headers={"Content-Disposition": 'attachment; filename="mpc_run_report.json"'})


def register(router: Router) -> None:
    base = "/api/runs/<id>"
    router.add("GET", "/api/runs", lambda app, _: app.runs.catalog(_active(app)))
    router.add("GET", base, lambda app, req: app.runs.record(_run(app, req), _active(app), detail=True))
    router.add("GET", base + "/analyze", _analysis_preview)
    router.add("POST", base + "/analyze", _analyze)
    router.add("GET", base + "/report", _download)
    router.add("GET", base + "/series", _series)
    router.add("GET", base + "/laps", lambda app, req: {"laps": app.runs.laps(_run(app, req))})
    router.add("GET", base + "/path", _path)
    router.add("GET", base + "/recording-analysis",
               lambda app, req: analyze_recording(app.runs, _run(app, req), req.query.get("world_to_map")))
    router.add("GET", base + "/bag", lambda app, req: app.runs.bag(_run(app, req)))
    router.add("GET", base + "/bag/topic", _topic)
    router.add("GET", base + "/logs/<name>", _logs)
