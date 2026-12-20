"""Curated repository test suites run as jobs; their last results are read back from the job logs."""

from __future__ import annotations

import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from apex_studio.core.paths import ApiError
from apex_studio.core.server import Response, Router

ISOLATE = ("env", "-u", "PYTHONPATH", "-u", "AMENT_PREFIX_PATH", "-u", "COLCON_PREFIX_PATH")
PYTEST_ENV = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
HISTORY = 5
TAIL = 8192
PYTEST_SUMMARY = re.compile(r"(\d+) (passed|failed|errors?|skipped)")
NODE_SUMMARY = re.compile(r"ℹ (tests|pass|fail|skipped) (\d+)")


@dataclass(frozen=True)
class Suite:
    id: str
    label: str
    component: str
    command: str
    argv: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    missing: str | None = None


def parse_counts(text: str) -> dict[str, int] | None:
    """Passed, failed, errors, skipped and total from a pytest or `node --test` summary."""
    node = NODE_SUMMARY.findall(text)
    if node:
        found = {"tests": "total", "pass": "passed", "fail": "failed", "skipped": "skipped"}
        counts = {found[name]: int(count) for name, count in node}
    else:
        line = next((line for line in reversed(text.splitlines()) if " in " in line and PYTEST_SUMMARY.search(line)), None)
        if line is None:
            return None
        counts = {("errors" if name.startswith("error") else name): int(count) for count, name in PYTEST_SUMMARY.findall(line)}
        counts["total"] = sum(counts.values())
    return {key: counts.get(key, 0) for key in ("passed", "failed", "errors", "skipped", "total")}


def _seconds(started: str | None, ended: str | None) -> float | None:
    try:
        return round((datetime.fromisoformat(ended) - datetime.fromisoformat(started)).total_seconds(), 1)
    except (TypeError, ValueError):
        return None


class Suites:
    def __init__(self, app: Any):
        self.app = app
        self.root: Path = app.repository.root
        self._counts: dict[str, dict[str, int] | None] = {}

    def _all(self) -> list[Suite]:
        python = sys.executable
        venv = self.root / "raceline_optimizer/.venv/bin/python"
        optimizer = str(venv) if venv.is_file() else python

        def pytest(interpreter: str, *paths: str) -> tuple[str, ...]:
            return (*ISOLATE, interpreter, "-m", "pytest", "-q", *paths)

        workflow_paths = ("f1tenth_planning/test", "sdu_apex_autodrive/test", "docs")
        ros = ("bash", "-c", f'. {ROS_SETUP}; exec "$@"', "workflow-tests", python, "-m", "pytest", "-q", *workflow_paths) \
            if ROS_SETUP.is_file() else (*ISOLATE, python, "-m", "pytest", "-q", *workflow_paths)
        studio_js = "apex_studio/web/tests/studio.test.mjs"
        return [
            Suite("studio-py", "Studio · Python", "studio", "python -m pytest apex_studio/tests", pytest(python, "apex_studio/tests"), env=PYTEST_ENV),
            Suite("studio-js", "Studio · JavaScript", "studio", f"node --test {studio_js}", ("node", "--test", studio_js),
                  missing=None if shutil.which("node") else "node is not on PATH."),
            Suite("optimizer", "Raceline optimizer", "optimizer", "python -m pytest -q raceline_optimizer/tests",
                  pytest(optimizer, "raceline_optimizer/tests"), env=PYTEST_ENV),
            Suite("workflows", "Pipeline workflows", "planning", f"python -m pytest {' '.join(workflow_paths)}", ros, env=PYTEST_ENV),
            Suite("topic-policy", "Runtime topic policy", "bridge", "python sdu_apex_autodrive/verify_runtime_topic_policy.py",
                  (python, "sdu_apex_autodrive/verify_runtime_topic_policy.py")),
        ]

    def _jobs(self, suite: str, jobs: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        return [job for job in (self.app.jobs.list() if jobs is None else jobs)
                if job["kind"] == "test" and job["links"].get("suite") == suite]

    def _result(self, job: dict[str, Any]) -> dict[str, Any]:
        counts = None
        if job["state"] not in ("queued", "running"):
            if job["id"] not in self._counts:
                try:
                    size = (self.app.jobs.directory / f"{job['id']}.log").stat().st_size
                    text = self.app.jobs.read_log(job["id"], max(0, size - TAIL), TAIL)["text"]
                    self._counts[job["id"]] = parse_counts(text)
                except FileNotFoundError:
                    pass  # The job can outlive its archived or removed log.
                except ApiError as exc:
                    if exc.status != 404:
                        raise
            counts = self._counts.get(job["id"])
        return {"job_id": job["id"], "state": job["state"], "started": job["started"], "ended": job["ended"],
                "duration_s": _seconds(job["started"], job["ended"]), "exit_code": job["exit_code"], "counts": counts}

    def suites(self) -> list[dict[str, Any]]:
        listed = []
        snapshot = self.app.jobs.list()
        for suite in self._all():
            jobs = self._jobs(suite.id, snapshot)
            active = next((job["id"] for job in jobs if job["state"] in ("queued", "running")), None)
            history = [self._result(job) for job in jobs[:HISTORY]]
            listed.append({"id": suite.id, "label": suite.label, "component": suite.component, "command": suite.command,
                           "unavailable": suite.missing, "running": active, "last": history[0] if history else None, "history": history})
        return listed

    def run(self, body: dict[str, Any]) -> dict[str, Any]:
        if set(body) != {"suite"}:
            raise ApiError(400, "invalid_request", "Send exactly one field: suite.")
        suite = next((item for item in self._all() if item.id == body["suite"]), None)
        if suite is None:
            raise ApiError(400, "unknown_suite", "Choose one of the listed suites.")
        if suite.missing:
            raise ApiError(409, "suite_unavailable", suite.missing)
        if any(job["state"] in ("queued", "running") for job in self._jobs(suite.id)):
            raise ApiError(409, "suite_running", f"{suite.label} is already running.")
        job = self.app.jobs.start("test", f"Tests · {suite.label}", suite.argv, self.root, env=suite.env,
                                  links={"suite": suite.id}, summary=suite.command)
        return {"job": job}


def register(router: Router) -> None:
    router.add("GET", "/api/tests/suites", lambda app, _: {"suites": app.suites.suites()})
    router.add("POST", "/api/tests/run", lambda app, req: Response.json(app.suites.run(req.body), 202))
