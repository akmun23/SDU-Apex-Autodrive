from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from apex_studio.repo import suites
from apex_studio.core.paths import REPO, ApiError
from apex_studio.core.server import register_all, Router
from apex_studio.repo.suites import Suites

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


def test_every_suite_points_at_existing_files(app):
    for suite in app.suites._all():
        for part in suite.argv:
            if part.startswith(("apex_studio/", "sdu_apex_autodrive/", "f1tenth_planning/", "docs", "raceline_optimizer/")):
                assert (REPO / part).exists(), (suite.id, part)
    assert {suite.id for suite in app.suites._all()} == {"studio-py", "studio-js", "optimizer", "workflows", "topic-policy"}
    js = next(suite for suite in app.suites._all() if suite.id == "studio-js")
    assert js.argv == ("node", "--test", "apex_studio/web/tests/studio.test.mjs")
    assert js.command == " ".join(js.argv)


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

    # Archived logs must not hide other suites or make a finished job disappear.
    log = app.jobs.directory / f"{second['id']}.log"
    saved = log.read_text()
    log.unlink()
    view = Suites(app)
    history = next(s for s in view.suites() if s["id"] == "studio-js")["history"]
    assert history[1]["job_id"] == second["id"] and history[1]["counts"] is None
    assert history[2]["counts"]["failed"] == 1
    log.write_text(saved)
    history = next(s for s in view.suites() if s["id"] == "studio-js")["history"]
    assert history[1]["counts"]["passed"] == 32
