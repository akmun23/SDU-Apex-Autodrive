from __future__ import annotations

import hashlib
import json
import shutil
import time
from queue import Queue
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apex_studio.sim import trials as sim
from apex_studio.repo.browser import Repository
from apex_studio.maps.catalog import MapCatalog
from apex_studio.sim.params import Params
from apex_studio.core.paths import REPO, ApiError, init_workspace
from apex_studio.runs.catalog import Runs
from apex_studio.core.server import register_all, Router, WEB
from apex_studio.tests.test_server import local_request

FIXTURES = Path(__file__).parent / "fixtures/runs"
REFERENCE = REPO / "f1tenth_planning/trajectories/practice/raceline.csv"
OVERLAY = "/**:\n  ros__parameters:\n    horizon_weight: 2.0\n    speed_gain: 1.1\n"


class FakeJobs:
    def __init__(self, directory: Path):
        self.directory = directory
        self.items: list[dict] = []
        self.start = Mock(side_effect=self._start)

    def _start(self, kind, title, argv, cwd, env=None, links=None, summary=None):
        job = {"id": f"job-{len(self.items)}", "kind": kind, "title": title, "state": "running", "links": links or {},
               "started": "2026-12-04T10:00:00.000+00:00", "ended": None, "exit_code": None,
               "argv_summary": summary, "env_summary": env}
        self.items.insert(0, job)
        return job

    def list(self):
        return list(self.items)

    def subscribe(self):
        raise AssertionError("not used")


def wait_for(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "follower did not react"
        time.sleep(0.01)


def checks(**overrides):
    names = ("docker", "dev", "simulator_practice", "simulator_iros", "simulator_icra", "power")
    return [{"id": name, "label": name.title(), "status": "ok", "detail": "fine", "hint": "inherited hint", **overrides.get(name, {})}
            for name in names]


@pytest.fixture
def app(tmp_path, monkeypatch):
    init_workspace(tmp_path)
    (tmp_path / "live_runs").mkdir()
    (tmp_path / "jobs").mkdir(exist_ok=True)
    reference = tmp_path / "f1tenth_planning/trajectories/practice/raceline.csv"
    reference.parent.mkdir(parents=True)
    shutil.copy(REFERENCE, reference)
    shutil.copy(REFERENCE, tmp_path / "racelines/candidates/candidate_a.csv")
    (tmp_path / "overlays/gentle.yaml").write_text(OVERLAY)
    (tmp_path / "overlays/broken.yaml").write_text("/wrong_node:\n  ros__parameters:\n    a: 1\n")
    maps = MapCatalog(tmp_path, tmp_path)
    state = SimpleNamespace(checks=checks(), containers=[])
    system = SimpleNamespace(snapshot=lambda: {"checks": state.checks, "docker": {"containers": state.containers}},
                             refresh=Mock())
    router = Router()
    register_all(router)
    namespace = SimpleNamespace(
        workspace=tmp_path, maps=maps, runs=Runs(tmp_path / "live_runs", tmp_path, maps), jobs=FakeJobs(tmp_path / "jobs"),
        repository=Repository(tmp_path), params=Params(tmp_path, tmp_path), system=system, router=router, server_port=8700, token="fixture", web=WEB, state=state)
    namespace.sim = sim.Sim(namespace)
    monkeypatch.setattr(sim, "trial_lock_free", lambda: True)
    monkeypatch.setattr(sim, "shutil", Mock(wraps=shutil, disk_usage=lambda _: SimpleNamespace(free=12 << 30)))
    monkeypatch.setattr(sim, "_topic_policy", lambda root: (True, "runtime topic policy: PASS"))
    monkeypatch.setattr(sim.Sim, "_containers_alive", lambda self, run_id: False)
    return namespace


def failing(preflight):
    return {check["id"]: check for check in preflight["checks"] if check["status"] != "ok"}


@pytest.mark.parametrize("body, code", [
    ({"track": "practice", "run_id": "../escape"}, "invalid_run_id"),
    ({"track": "practice", "advanced": {"shell": "rm"}}, "invalid_advanced"),
    ({"track": "practice", "advanced": {"sensor_delay_ms": 5, "sensor_min_age_ms": 5}}, "invalid_sensor_delay"),
    ({"track": "practice", "overlay_id": "../gentle"}, "unknown_overlay"),
])
def test_plan_rejects_invalid_input(app, body, code):
    with pytest.raises(ApiError) as error:
        app.sim.plan(body)
    assert error.value.status == 400 and error.value.code == code


def test_existing_run_name_conflicts(app, tmp_path):
    (tmp_path / "live_runs/taken").mkdir()
    (tmp_path / "live_runs/link").symlink_to(tmp_path)
    for name in ("taken", "link"):
        with pytest.raises(ApiError) as error:
            app.sim.plan({"track": "practice", "run_id": name})
        assert error.value.status == 409 and error.value.code == "run_exists"


def test_repo_raceline_is_selected_in_place_and_workspace_inputs_are_staged_on_start(app, tmp_path):
    repo_line = app.sim.plan({"track": "practice", "run_id": "ref", "raceline_id": "practice"})
    assert repo_line.env["SDU_APEX_TRIAL_TRAJECTORY_FILE"] == "f1tenth_planning/trajectories/practice/raceline.csv"
    assert repo_line.inputs == []

    ids = {item["id"]: item for item in app.maps.racelines()}
    candidate = next(ident for ident, item in ids.items() if item["source"] == "workspace")
    body = {"track": "practice", "run_id": "staged", "raceline_id": candidate, "overlay_id": "gentle"}
    plan = app.sim.plan(body)
    assert [target for _, target in plan.inputs] == ["live_runs/_inputs/staged/raceline.csv", "live_runs/_inputs/staged/mpc_overlay.yaml"]
    assert plan.describe()["inputs"] == [{"from": "candidate_a.csv", "to": plan.inputs[0][1]},
                                         {"from": "gentle.yaml", "to": plan.inputs[1][1]}]
    assert not (tmp_path / "live_runs/_inputs").exists()

    staged = tmp_path / "live_runs/_inputs/staged"
    busy = ApiError(409, "resource_busy", "Another simulator task started.")
    app.jobs.start.side_effect = busy
    assert post(app, "start", body)[1]["error"]["code"] == "resource_busy"
    assert not staged.exists()  # A failed owner can retry its run name.
    app.jobs.start.side_effect = None
    app.jobs.start.return_value = {"state": "failed", "started": None}
    status, failed = post(app, "start", body)
    assert status == 202 and failed["job"]["state"] == "failed"
    assert not staged.exists()

    def start_with_competing_requests(*args, **kwargs):
        # Both requests pass preflight before the first job is registered.
        app.jobs.start.side_effect = busy
        status, error = post(app, "start", {**body, "overlay_id": None})
        assert (status, error["error"]["code"]) == (409, "trial_inputs_exist")
        status, error = post(app, "start", {"track": "practice", "run_id": "staged"})
        assert (status, error["error"]["code"]) == (409, "resource_busy")
        assert (staged / "raceline.csv").read_bytes() == REFERENCE.read_bytes()
        assert (staged / "mpc_overlay.yaml").read_text() == OVERLAY
        return app.jobs._start(*args, **kwargs)

    app.jobs.start.side_effect = start_with_competing_requests
    status, result = post(app, "start", body)
    assert status == 202 and result["run_id"] == "staged"
    assert (tmp_path / "live_runs/_inputs/staged/raceline.csv").read_bytes() == REFERENCE.read_bytes()
    assert (tmp_path / "live_runs/_inputs/staged/mpc_overlay.yaml").read_text() == OVERLAY
    call = app.jobs.start.call_args_list[-2]
    assert call.args[:2] == ("trial", "Trial staged")
    assert call.kwargs["env"]["SDU_APEX_MPC_PARAMETER_OVERLAY"] == "live_runs/_inputs/staged/mpc_overlay.yaml"
    assert call.kwargs["summary"] == "simulation/trials/run_closed_loop_trial.sh practice staged"
    assert call.kwargs["links"]["laps"] == "6"


def test_preflight_names_each_blocker_with_its_fix(app, monkeypatch, tmp_path):
    assert app.sim.preflight("practice")["ok"]
    app.state.checks = checks(power={"status": "warn", "detail": "balanced"}, simulator_practice={"status": "fail", "detail": "missing"})
    app.state.containers = [{"name": "old_controller", "image": "x", "status": "Up 3 minutes"},
                            {"name": "rec_old", "image": "x", "status": "Exited (0) 1 hour ago"},
                            {"name": "unrelated", "image": "x", "status": "Up 3 minutes"}]
    monkeypatch.setattr(sim, "trial_lock_free", lambda: False)
    monkeypatch.setattr(sim, "_topic_policy", lambda root: (False, "runtime topic policy: FAIL"))
    blocked = app.sim.preflight("practice")
    problems = failing(blocked)
    assert not blocked["ok"]
    assert set(problems) == {"power", "simulator_practice", "trial_lock", "containers", "topic_policy"}
    assert "powerprofilesctl set performance" in problems["power"]["hint"] and problems["power"]["detail"] == "balanced"
    assert problems["containers"]["detail"] == "old_controller"
    assert app.sim.preflight("competition")["checks"][2]["id"] == "simulator_iros"
    assert app.sim.preflight("icra")["checks"][2]["id"] == "simulator_icra"
    with pytest.raises(ApiError) as error:
        app.sim.preflight("monza")
    assert error.value.code == "invalid_track"


def start_trial(app, run_id="live", laps=6):
    job = app.sim.start({"track": "practice", "run_id": run_id, "total_laps": laps})["job"]
    (app.workspace / "live_runs" / run_id).mkdir(exist_ok=True)  # created by the runner script
    return job


def write(app, tmp_path, name, text, run_id="live"):
    target = tmp_path / "live_runs" / run_id / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def test_live_completed_trial_reports_laps_and_analysis_progress(app, tmp_path):
    job = start_trial(app)
    shutil.copy(FIXTURES / "finished/watcher.log", tmp_path / "live_runs/live/watcher.log")
    job.update(state="succeeded", ended="2026-12-04T10:01:00.000+00:00", exit_code=0)
    app.jobs.items.insert(0, {"id": "analysis-1", "kind": "analysis-docker", "state": "running", "links": {"run_id": "live"}})
    live = app.sim.live()
    assert (live["active"], live["state"], live["elapsed_s"]) == (False, "done", 60.0)
    assert live["outcome"] == {"kind": "complete", "text": "SCREEN_COMPLETE: lap limit"}
    assert [lap["time_s"] for lap in live["laps"]] == [5.751, 4.831, 4.813, 4.807, 4.810]
    assert all(stage["state"] == "done" for stage in live["stages"])
    assert live["analysis"] == {"job_id": "analysis-1", "state": "running"}
    assert live["run_available"] and not live["recording_available"]


def test_live_lap_reference_uses_the_sealed_run_csv_not_the_track_default(app, tmp_path):
    start_trial(app)
    assert app.sim.live()["reference"] is None
    target = tmp_path / "live_runs/_inputs/live/raceline.csv"
    target.parent.mkdir(parents=True)
    lines = REFERENCE.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("#"):
            continue
        row = line.split(",")
        row[5] = str(0.5 * float(row[5]))
        lines[i] = ",".join(row)
    target.write_text("\n".join(lines) + "\n")
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = {"sealed_before_launch": True, "runtime": {"track": "practice",
                "trajectory": {"path": str(target), "sha256": sha}}}
    write(app, tmp_path, "run_manifest.json", json.dumps(manifest))
    status, _, data = local_request(app, "GET", "/api/sim/live")
    assert status == 200
    lap_time = app.sim.options("practice")["tracks"][0]["reference_lap_s"]
    assert json.loads(data)["reference"]["lap_time_s"] == pytest.approx(2 * lap_time)

    target.write_bytes(REFERENCE.read_bytes())
    assert app.sim.live()["reference"] is None
    target.unlink()
    assert app.sim.live()["reference"] is None


def test_replay_links_require_a_finished_recording(app, tmp_path):
    job = start_trial(app)
    run_dir = tmp_path / "live_runs/live"
    shutil.copytree(FIXTURES / "finished/run", run_dir / "run")

    def live():
        status, _, data = local_request(app, "GET", "/api/sim/live")
        assert status == 200
        return json.loads(data)

    active = live()
    assert active["active"] and not active["recording_available"]
    job.update(state="stopped", ended="2026-12-04T10:01:00+00:00", exit_code=130)
    finished = live()
    assert not finished["active"] and finished["run_available"] and finished["recording_available"]

    other = tmp_path / "other_runs"
    shutil.copytree(run_dir, other / "live")
    original_runs, app.runs = app.runs, Runs(other, tmp_path, app.maps)
    unrelated = live()
    assert not unrelated["run_available"] and not unrelated["recording_available"]

    app.runs = original_runs
    shutil.rmtree(run_dir)
    missing = live()
    assert not missing["run_available"] and not missing["recording_available"]


def finished_trial(app, tmp_path, *, auto="1", metadata=True, run_id="done"):
    job = app.sim.start({"track": "practice", "run_id": run_id, "auto_analyze": auto == "1"})["job"]
    job.update(state="succeeded", exit_code=0, ended="2026-12-04T10:05:00.000+00:00")
    if metadata:
        write(app, tmp_path, "run/metadata.yaml", "rosbag2_bagfile_information: {}\n", run_id)
    return job


def test_follower_analyzes_trials_finished_while_studio_was_closed_and_later_events(app, tmp_path, monkeypatch):
    starter = Mock()
    monkeypatch.setattr(sim, "start_analysis", starter)
    finished_trial(app, tmp_path, run_id="before")
    events = Queue()
    app.jobs.subscribe = lambda: events
    app.sim.watch()
    wait_for(lambda: starter.call_count == 1)
    events.put(finished_trial(app, tmp_path, run_id="after"))
    wait_for(lambda: starter.call_count == 2)
    assert [call.args[1].id for call in starter.call_args_list] == ["before", "after"]


def post(app, path, body):
    raw = json.dumps(body).encode()
    headers = {"Origin": "http://127.0.0.1:8700", "Content-Type": "application/json",
               "X-Apex-Token": app.token, "Content-Length": str(len(raw))}
    status, _, payload = local_request(app, "POST", "/api/sim/" + path, headers, raw)
    return status, json.loads(payload)


def test_http_contract(app):
    status, _, payload = local_request(app, "GET", "/api/sim/options?track=competition")
    assert status == 200 and json.loads(payload)["preflight"]["checks"][2]["id"] == "simulator_iros"
    app.system.refresh.assert_not_called()
    local_request(app, "GET", "/api/sim/options?refresh=1")
    app.system.refresh.assert_called_once()
    assert local_request(app, "GET", "/api/sim/options?track=monza")[0] == 400
    assert json.loads(local_request(app, "GET", "/api/sim/live")[2]) == {"active": False, "job_id": None}

    status, plan = post(app, "plan", {"track": "practice", "run_id": "http", "total_laps": 4})
    assert status == 200 and plan["argv_summary"] == "simulation/trials/run_closed_loop_trial.sh practice http"
    assert plan["env_summary"]["SDU_APEX_TRIAL_TOTAL_LAPS"] == "4" and plan["inputs"] == [] and plan["warnings"] == []
    app.jobs.start.assert_not_called()

    status, error = post(app, "plan", {"track": "practice", "total_laps": 1})
    assert status == 400 and error["error"]["code"] == "invalid_total_laps"
    status, started = post(app, "start", {"track": "practice", "run_id": "http"})
    assert status == 202 and started["run_id"] == "http" and started["job"]["kind"] == "trial"
