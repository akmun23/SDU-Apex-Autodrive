from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from apex_studio import suites
from apex_studio.api import register_all
from apex_studio.paths import REPO, ApiError
from apex_studio.server import Router
from apex_studio.suites import Suites, parse_counts
from apex_studio.tests.test_server import local_request

PYTEST_LOG = "........\n=== 159 passed, 1 deselected in 5.10s ===\n"
FAILED_LOG = "FAILED a.py::t\n1 failed, 30 passed, 2 skipped in 0.41s\n"
NODE_LOG = "ℹ tests 32\nℹ suites 0\nℹ pass 31\nℹ fail 1\nℹ cancelled 0\nℹ skipped 0\nℹ todo 0\n"


class FakeJobs:
    def __init__(self, directory: Path):
        self.directory = directory
        self.items: list[dict] = []
        self.logs: dict[str, str] = {}
        self.reads = 0

    def start(self, kind, title, argv, cwd, env=None, links=None, summary=None):
        job = {"id": f"job-{len(self.items)}", "kind": kind, "title": title, "state": "running", "links": links or {},
               "started": "2026-12-04T10:00:00.000+00:00", "ended": None, "exit_code": None,
               "argv": list(argv), "cwd": str(cwd), "env": env, "summary": summary}
        self.items.insert(0, job)
        return job

    def finish(self, job, state, log, seconds=5):
        job.update(state=state, ended=f"2026-12-04T10:00:{seconds:02d}.000+00:00", exit_code=0 if state == "succeeded" else 1)
        self.logs[job["id"]] = log
        (self.directory / f"{job['id']}.log").write_text(log)

    def list(self):
        return list(self.items)

    def read_log(self, job_id, offset, limit):
        self.reads += 1
        return {"text": self.logs[job_id][offset:offset + limit]}


@pytest.fixture
def app(tmp_path):
    jobs = FakeJobs(tmp_path)
    router = Router()
    register_all(router)
    namespace = SimpleNamespace(repository=SimpleNamespace(root=REPO), jobs=jobs, router=router, server_port=8700, token="fixture",
                                web=tmp_path, workspace=tmp_path)
    namespace.suites = Suites(namespace)
    return namespace


@pytest.mark.parametrize("log, expected", [
    (PYTEST_LOG, {"passed": 159, "failed": 0, "errors": 0, "skipped": 0, "total": 159}),
    (FAILED_LOG, {"passed": 30, "failed": 1, "errors": 0, "skipped": 2, "total": 33}),
    ("1 error in 0.30s\n", {"passed": 0, "failed": 0, "errors": 1, "skipped": 0, "total": 1}),
    (NODE_LOG, {"passed": 31, "failed": 1, "errors": 0, "skipped": 0, "total": 32}),
    ("runtime topic policy: PASS\n", None),
])
def test_summary_lines_become_counts(log, expected):
    assert parse_counts(log) == expected


def test_every_suite_points_at_existing_files(app):
    for suite in app.suites._all():
        for part in suite.argv:
            if part.startswith(("apex_studio/", "tools/", "raceline_optimizer/")):
                assert (REPO / part).exists(), (suite.id, part)
    assert {suite.id for suite in app.suites._all()} == {"studio-py", "studio-js", "optimizer", "tools", "topic-policy"}


def test_run_starts_one_job_with_the_isolated_environment(app):
    started = app.suites.run({"suite": "studio-py"})["job"]
    assert started["kind"] == "test" and started["links"] == {"suite": "studio-py"} and started["cwd"] == str(REPO)
    assert started["argv"][:7] == list(suites.ISOLATE) and started["argv"][-3:] == ["pytest", "-q", "apex_studio/tests"]
    assert started["env"] == {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"} and started["summary"] == "python -m pytest apex_studio/tests"
    assert app.suites.suites()[0]["running"] == started["id"]
    with pytest.raises(ApiError) as error:
        app.suites.run({"suite": "studio-py"})
    assert (error.value.status, error.value.code) == (409, "suite_running")
    optimizer = app.suites.run({"suite": "optimizer"})["job"]
    assert optimizer["cwd"] == str(REPO) and optimizer["argv"][-1] == "raceline_optimizer/tests"


@pytest.mark.parametrize("body, code", [({"suite": "nope"}, "unknown_suite"), ({"suite": ["a"]}, "unknown_suite"), ({}, "invalid_request"),
                                         ({"suite": "tools", "extra": 1}, "invalid_request")])
def test_run_rejects_unknown_requests(app, body, code):
    with pytest.raises(ApiError) as error:
        app.suites.run(body)
    assert error.value.code == code and error.value.status == 400 and app.jobs.items == []


def test_unavailable_suite_is_listed_and_refused(app, monkeypatch):
    monkeypatch.setattr(suites.shutil, "which", lambda name: None)
    listed = {item["id"]: item for item in app.suites.suites()}
    assert listed["studio-js"]["unavailable"] == "node is not on PATH." and listed["studio-py"]["unavailable"] is None
    with pytest.raises(ApiError) as error:
        app.suites.run({"suite": "studio-js"})
    assert (error.value.status, error.value.code) == (409, "suite_unavailable")


def test_last_results_and_history_come_from_the_logs(app):
    first = app.suites.run({"suite": "studio-js"})["job"]
    app.jobs.finish(first, "failed", NODE_LOG, seconds=3)
    second = app.suites.run({"suite": "studio-js"})["job"]
    app.jobs.finish(second, "succeeded", "ℹ tests 32\nℹ pass 32\nℹ fail 0\n", seconds=7)
    third = app.suites.run({"suite": "studio-js"})["job"]
    entry = {item["id"]: item for item in app.suites.suites()}["studio-js"]
    assert entry["running"] == third["id"] and entry["last"]["state"] == "running" and entry["last"]["counts"] is None
    assert [item["state"] for item in entry["history"]] == ["running", "succeeded", "failed"]
    assert entry["history"][1]["counts"]["passed"] == 32 and entry["history"][1]["duration_s"] == 7.0
    assert entry["history"][2]["counts"]["failed"] == 1 and entry["history"][2]["exit_code"] == 1
    reads = app.jobs.reads
    app.suites.suites()
    assert app.jobs.reads == reads


def test_history_is_bounded(app):
    for index in range(suites.HISTORY + 3):
        job = app.suites.run({"suite": "optimizer"})["job"]
        app.jobs.finish(job, "succeeded", PYTEST_LOG)
    assert len({item["id"]: item for item in app.suites.suites()}["optimizer"]["history"]) == suites.HISTORY


def test_http_contract(app):
    status, _, payload = local_request(app, "GET", "/api/tests/suites")
    assert status == 200 and [item["id"] for item in json.loads(payload)["suites"]][:2] == ["studio-py", "studio-js"]
    raw = json.dumps({"suite": "optimizer"}).encode()
    headers = {"Origin": "http://127.0.0.1:8700", "Content-Type": "application/json", "X-Apex-Token": "fixture", "Content-Length": str(len(raw))}
    status, _, payload = local_request(app, "POST", "/api/tests/run", headers, raw)
    assert status == 202 and json.loads(payload)["job"]["links"] == {"suite": "optimizer"}
