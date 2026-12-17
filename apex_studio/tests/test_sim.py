from __future__ import annotations

import json
import shutil
import time
from queue import Queue
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apex_studio import sim
from apex_studio.api import register_all
from apex_studio.api.repo import Repository
from apex_studio.maps import MapCatalog
from apex_studio.params import Params
from apex_studio.paths import REPO, ApiError, init_workspace
from apex_studio.runs import Runs
from apex_studio.server import WEB, Router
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
    monkeypatch.setattr(sim, "_trial_lock_free", lambda: True)
    monkeypatch.setattr(sim, "shutil", Mock(wraps=shutil, disk_usage=lambda _: SimpleNamespace(free=12 << 30)))
    monkeypatch.setattr(sim, "_topic_policy", lambda root: (True, "runtime topic policy: PASS"))
    monkeypatch.setattr(sim.Sim, "_containers_alive", lambda self, run_id: False)
    return namespace


def failing(preflight):
    return {check["id"]: check for check in preflight["checks"] if check["status"] != "ok"}


def test_plan_defaults_describe_the_exact_runner_invocation(app, tmp_path):
    plan = app.sim.plan({"track": "practice", "run_id": "demo"})
    assert plan.argv == [str(tmp_path / "tools/sim/run_trial.sh"), "practice", "demo"]
    assert plan.summary == "tools/sim/run_trial.sh practice demo"
    assert plan.env == {
        "SDU_APEX_TRIAL_TOTAL_LAPS": "6", "SDU_APEX_TRIAL_WALL_TIMEOUT_S": "240", "SDU_APEX_MPC_NATIVE_TUNING": "false",
        "SDU_APEX_MPC_LTO": "false", "SDU_APEX_MPC_HORIZON": "30", "SDU_APEX_TRIAL_CPU_ISOLATION": "true",
        "SDU_APEX_DEV_SENSOR_DELAY_MS": "0", "SDU_APEX_DEV_SENSOR_MIN_AGE_MS": "0", "SDU_APEX_DEV_ACTUATOR_DELAY_MS": "0",
        "SDU_APEX_TRIAL_TRAJECTORY_FILE": "", "SDU_APEX_MPC_PARAMETER_OVERLAY": "",
    }
    assert plan.links == {"run_id": "demo", "track": "practice", "laps": "6", "auto_analyze": "1"}
    assert plan.inputs == [] and plan.warnings == []
    assert not (tmp_path / "live_runs/_inputs").exists()


def test_default_run_name_is_track_and_timestamp(app):
    assert sim.RUN_ID.fullmatch(app.sim.plan({"track": "competition"}).run_id)
    assert app.sim.plan({"track": "competition"}).run_id.startswith("competition-")


@pytest.mark.parametrize("body, code", [
    ({}, "invalid_track"), ({"track": "monza"}, "invalid_track"), ({"track": ["practice"]}, "invalid_track"),
    ({"track": "practice", "total_laps": 1}, "invalid_total_laps"),
    ({"track": "practice", "total_laps": 6.5}, "invalid_total_laps"),
    ({"track": "practice", "total_laps": True}, "invalid_total_laps"),
    ({"track": "practice", "total_laps": "6"}, "invalid_total_laps"),
    ({"track": "practice", "total_laps": 51}, "invalid_total_laps"),
    ({"track": "practice", "wall_timeout_s": 10}, "invalid_wall_timeout_s"),
    ({"track": "practice", "run_id": "../escape"}, "invalid_run_id"),
    ({"track": "practice", "run_id": "-leading"}, "invalid_run_id"),
    ({"track": "practice", "run_id": "x" * 65}, "invalid_run_id"),
    ({"track": "practice", "extra": 1}, "unknown_field"),
    ({"track": "practice", "advanced": []}, "invalid_advanced"),
    ({"track": "practice", "advanced": {"shell": "rm"}}, "invalid_advanced"),
    ({"track": "practice", "advanced": {"horizon": 9}}, "invalid_horizon"),
    ({"track": "practice", "advanced": {"horizon": 81}}, "invalid_horizon"),
    ({"track": "practice", "advanced": {"lto": "yes"}}, "invalid_lto"),
    ({"track": "practice", "advanced": {"cpu_isolation": 0}}, "invalid_cpu_isolation"),
    ({"track": "practice", "advanced": {"sensor_delay_ms": 76}}, "invalid_sensor_delay_ms"),
    ({"track": "practice", "advanced": {"actuator_delay_ms": -1}}, "invalid_actuator_delay_ms"),
    ({"track": "practice", "advanced": {"sensor_delay_ms": float("inf")}}, "invalid_sensor_delay_ms"),
    ({"track": "practice", "advanced": {"sensor_delay_ms": 5, "sensor_min_age_ms": 5}}, "invalid_sensor_delay"),
    ({"track": "practice", "raceline_id": "nope"}, "unknown_raceline"),
    ({"track": "practice", "raceline_id": 7}, "unknown_raceline"),
    ({"track": "practice", "overlay_id": "broken"}, "unknown_overlay"),
    ({"track": "practice", "overlay_id": "../gentle"}, "unknown_overlay"),
    ({"track": "practice", "auto_analyze": "yes"}, "invalid_auto_analyze"),
])
def test_plan_rejects_invalid_input(app, body, code):
    with pytest.raises(ApiError) as error:
        app.sim.plan(body)
    assert error.value.status == 400 and error.value.code == code


def test_plan_reports_latency_injection_and_advanced_environment(app):
    plan = app.sim.plan({"track": "practice", "run_id": "tuned", "total_laps": 11, "wall_timeout_s": 600, "advanced": {
        "native_tuning": True, "lto": True, "horizon": 40, "cpu_isolation": False, "actuator_delay_ms": 12.5}})
    assert plan.env["SDU_APEX_TRIAL_TOTAL_LAPS"] == "11" and plan.env["SDU_APEX_TRIAL_WALL_TIMEOUT_S"] == "600"
    assert (plan.env["SDU_APEX_MPC_NATIVE_TUNING"], plan.env["SDU_APEX_MPC_LTO"], plan.env["SDU_APEX_MPC_HORIZON"]) == ("true", "true", "40")
    assert plan.env["SDU_APEX_TRIAL_CPU_ISOLATION"] == "false" and plan.env["SDU_APEX_DEV_ACTUATOR_DELAY_MS"] == "12.5"
    assert plan.warnings == ["Injected delays make this run incomparable with standard runs."]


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

    result = app.sim.start(body)
    assert result["run_id"] == "staged"
    assert (tmp_path / "live_runs/_inputs/staged/raceline.csv").read_bytes() == REFERENCE.read_bytes()
    assert (tmp_path / "live_runs/_inputs/staged/mpc_overlay.yaml").read_text() == OVERLAY
    call = app.jobs.start.call_args
    assert call.args[:2] == ("trial", "Trial staged")
    assert call.kwargs["env"]["SDU_APEX_MPC_PARAMETER_OVERLAY"] == "live_runs/_inputs/staged/mpc_overlay.yaml"
    assert call.kwargs["summary"] == "tools/sim/run_trial.sh practice staged"
    assert call.kwargs["links"]["laps"] == "6"


def test_failed_start_removes_staged_inputs(app, tmp_path):
    app.jobs.start.side_effect = ApiError(409, "resource_busy", "The simulator resource is in use.")
    with pytest.raises(ApiError) as error:
        app.sim.start({"track": "practice", "run_id": "busy", "overlay_id": "gentle"})
    assert error.value.code == "resource_busy"
    assert not (tmp_path / "live_runs/_inputs/busy").exists()


def test_raceline_of_the_other_track_is_refused(app, tmp_path):
    other = tmp_path / "f1tenth_planning/trajectories/competition/raceline.csv"
    other.parent.mkdir(parents=True)
    shutil.copy(REFERENCE, other)
    with pytest.raises(ApiError) as error:
        app.sim.plan({"track": "practice", "raceline_id": "competition"})
    assert error.value.code == "raceline_track_mismatch"


def test_options_list_tracks_racelines_and_only_valid_overlays(app):
    options = app.sim.options("practice")
    assert [track["id"] for track in options["tracks"]] == ["practice", "competition", "icra"]
    assert options["tracks"][0]["reference_lap_s"] == pytest.approx(4.800224) and options["tracks"][1]["reference_lap_s"] is None
    assert options["laps"] == {"min": 2, "default": 6, "scored_run": 11, "max": 50}
    assert {"practice", "workspace-racelines-candidates-candidate_a"} <= {item["id"] for item in options["racelines"]}
    assert [(o["id"], o["keys"], o["path"]) for o in options["overlays"]] == [("gentle", ["horizon_weight", "speed_gain"], "overlays/gentle.yaml")]
    assert options["defaults"]["wall_timeout_s"] == 240 and options["preflight"]["ok"]


def test_preflight_names_each_blocker_with_its_fix(app, monkeypatch, tmp_path):
    assert app.sim.preflight("practice")["ok"]
    app.state.checks = checks(power={"status": "warn", "detail": "balanced"}, simulator_practice={"status": "fail", "detail": "missing"})
    app.state.containers = [{"name": "old_controller", "image": "x", "status": "Up 3 minutes"},
                            {"name": "rec_old", "image": "x", "status": "Exited (0) 1 hour ago"},
                            {"name": "unrelated", "image": "x", "status": "Up 3 minutes"}]
    monkeypatch.setattr(sim, "_trial_lock_free", lambda: False)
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


def test_preflight_requires_the_folder_studio_reads(app, tmp_path):
    app.runs.directory = tmp_path / "elsewhere"
    assert "runs_dir" in failing(app.sim.preflight("practice"))


def test_start_is_refused_while_preflight_fails_and_never_starts_a_job(app):
    app.state.checks = checks(docker={"status": "fail", "detail": "Docker daemon unreachable"})
    with pytest.raises(ApiError) as error:
        app.sim.start({"track": "practice", "run_id": "blocked"})
    assert error.value.status == 409 and error.value.code == "preflight_failed"
    assert "Docker daemon unreachable" in error.value.message
    app.jobs.start.assert_not_called()


def test_busy_studio_job_blocks_pre_flight(app):
    app.jobs.items.append({"id": "other", "kind": "analysis-docker", "state": "running", "links": {}})
    assert "trial_lock" in failing(app.sim.preflight("practice"))


def start_trial(app, run_id="live", laps=6):
    job = app.sim.start({"track": "practice", "run_id": run_id, "total_laps": laps})["job"]
    (app.workspace / "live_runs" / run_id).mkdir(exist_ok=True)  # created by the runner script
    return job


def write(app, tmp_path, name, text, run_id="live"):
    target = tmp_path / "live_runs" / run_id / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def test_live_without_a_trial_is_inactive(app):
    assert app.sim.live() == {"active": False, "job_id": None}


def test_live_stages_follow_log_markers_and_never_move_back(app, tmp_path):
    job = start_trial(app)
    live = app.sim.live()
    assert (live["active"], live["state"], live["stage_index"], live["job_id"]) == (True, "preparing", 0, job["id"])
    assert live["target_laps"] == 6 and live["laps"] == [] and live["outcome"] is None
    assert [stage["state"] for stage in live["stages"]] == ["active"] + ["pending"] * 6

    write(app, tmp_path, "controller.log", "Building the mounted runtime and its package dependencies\n")
    assert (app.sim.live()["state"], app.sim.live()["stage_index"]) == ("building", 1)
    write(app, tmp_path, "controller.log", "x\nLoaded MPC trajectory from 'a.csv'\n")
    write(app, tmp_path, "recorder.log", "Starting >>> msgs\nRecording started\n")
    live = app.sim.live()
    assert (live["state"], live["stage_index"]) == ("starting", 3)
    write(app, tmp_path, "simulator.log", "Starting practice simulator image in batchmode mode: image\n")
    assert app.sim.live()["stage_index"] == 4
    write(app, tmp_path, "watcher.log", "WATCHER_READY: x\nlap_count_start=0\nlap_count=0\nLAP_TIME lap=1 time_s=5.751\nlap_count=1\n")
    live = app.sim.live()
    assert (live["state"], live["stage_index"], live["lap_count"]) == ("driving", 5, 1)
    assert live["laps"] == [{"lap": 1, "time_s": 5.751, "warmup": True}]
    assert [stage["state"] for stage in live["stages"]] == ["done"] * 5 + ["active", "pending"]

    (tmp_path / "live_runs/live/controller.log").unlink()
    assert app.sim.live()["stage_index"] == 5, "a marker that disappears must not move the stage back"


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


def test_live_aborted_trial_fails_at_the_stage_it_reached(app, tmp_path):
    job = start_trial(app)
    shutil.copy(FIXTURES / "aborted/watcher.log", tmp_path / "live_runs/live/watcher.log")
    job.update(state="failed", ended="2026-12-04T10:00:30.000+00:00", exit_code=1)
    live = app.sim.live()
    assert (live["active"], live["state"], live["stage_index"]) == (False, "failed", 5)
    assert live["outcome"]["kind"] == "abort" and live["outcome"]["text"].startswith("SCREEN_ABORT: MPC fault")
    assert [stage["state"] for stage in live["stages"]][5] == "failed"
    assert all(len(text) <= sim.TAIL_BYTES for text in live["tails"].values())
    assert max(len(line) for line in live["tails"]["watcher"].splitlines()) <= sim.TAIL_LINE + 1


def test_live_runner_failure_before_docker_explains_itself(app, tmp_path):
    job = start_trial(app)
    (tmp_path / "jobs" / f"{job['id']}.log").write_text("Another trial already owns the simulator/ROS domain\n")
    job.update(state="failed", ended="2026-12-04T10:00:01.000+00:00", exit_code=73)
    live = app.sim.live()
    assert (live["state"], live["stage_index"]) == ("failed", 0)
    assert live["outcome"]["text"] == "Another trial already owns the simulator."
    assert live["tails"]["runner"].startswith("Another trial")


def test_live_stopped_trial_waits_for_containers_to_exit(app, monkeypatch):
    job = start_trial(app)
    job.update(state="stopped", ended="2026-12-04T10:00:20.000+00:00", exit_code=-2)
    monkeypatch.setattr(sim, "_seconds", lambda start, end: 5.0 if end is None else 20.0)
    monkeypatch.setattr(sim.Sim, "_containers_alive", lambda self, run_id: True)
    assert (app.sim.live()["state"], app.sim.live()["active"]) == ("finishing", True)
    monkeypatch.setattr(sim.Sim, "_containers_alive", lambda self, run_id: False)
    live = app.sim.live()
    assert (live["state"], live["active"]) == ("stopped", False)


def test_container_check_ignores_trials_that_ended_long_ago(app, monkeypatch):
    job = start_trial(app)
    job.update(state="failed", ended="2026-12-04T10:00:20.000+00:00", exit_code=1)
    monkeypatch.setattr(sim.Sim, "_containers_alive", Mock(side_effect=AssertionError("must not call docker")))
    assert app.sim.live()["state"] == "failed"


def test_tail_drops_a_partial_first_line_and_truncates_long_lines(tmp_path):
    (tmp_path / "log").write_text("a" * 40000 + "\nshort\n" + "b" * 1000 + "\n")
    lines = sim._tail(tmp_path, "log").splitlines()
    assert lines[0] == "short" and lines[1].endswith("…") and len(lines[1]) == sim.TAIL_LINE + 1
    assert sim._tail(tmp_path, "missing") == ""


def finished_trial(app, tmp_path, *, auto="1", metadata=True, run_id="done"):
    job = app.sim.start({"track": "practice", "run_id": run_id, "auto_analyze": auto == "1"})["job"]
    job.update(state="succeeded", exit_code=0, ended="2026-12-04T10:05:00.000+00:00")
    if metadata:
        write(app, tmp_path, "run/metadata.yaml", "rosbag2_bagfile_information: {}\n", run_id)
    return job


def test_finished_trials_are_analyzed_once_when_their_bag_is_complete(app, tmp_path, monkeypatch):
    starter = Mock()
    monkeypatch.setattr(sim, "start_analysis", starter)
    job = finished_trial(app, tmp_path)
    app.sim.analyze_finished(job)
    starter.assert_called_once()
    assert starter.call_args.args[1].id == "done"
    app.jobs.items.insert(0, {"id": "analysis-1", "kind": "analysis-docker", "state": "running", "links": {"run_id": "done"}})
    app.sim.analyze_finished(job)
    starter.assert_called_once()


@pytest.mark.parametrize("variant", ["opt-out", "no-bag", "report-exists", "still-running", "other-kind"])
def test_analysis_is_skipped_when_it_is_not_wanted_or_possible(app, tmp_path, monkeypatch, variant):
    starter = Mock()
    monkeypatch.setattr(sim, "start_analysis", starter)
    job = finished_trial(app, tmp_path, auto="0" if variant == "opt-out" else "1", metadata=variant != "no-bag")
    if variant == "report-exists":
        write(app, tmp_path, "mpc_run_report.json", "{}", "done")
    if variant == "still-running":
        job["state"] = "running"
    if variant == "other-kind":
        job["kind"] = "analysis-docker"
    app.sim.analyze_finished(job)
    starter.assert_not_called()


def test_analysis_waits_for_the_simulator_resource_and_gives_up_on_other_errors(app, tmp_path, monkeypatch):
    sleeps = Mock()
    monkeypatch.setattr(sim.time, "sleep", sleeps)
    starter = Mock(side_effect=[ApiError(409, "resource_busy", "busy"), ApiError(409, "resource_busy", "busy"), {"id": "analysis-1"}])
    monkeypatch.setattr(sim, "start_analysis", starter)
    app.sim.analyze_finished(finished_trial(app, tmp_path))
    assert starter.call_count == 3 and sleeps.call_count == 2

    starter.reset_mock(side_effect=True)
    starter.side_effect = ApiError(400, "missing_image", "image gone")
    app.sim.analyze_finished(finished_trial(app, tmp_path, run_id="other"))
    starter.assert_called_once()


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
    assert status == 200 and plan["argv_summary"] == "tools/sim/run_trial.sh practice http"
    assert plan["env_summary"]["SDU_APEX_TRIAL_TOTAL_LAPS"] == "4" and plan["inputs"] == [] and plan["warnings"] == []
    app.jobs.start.assert_not_called()

    status, error = post(app, "plan", {"track": "practice", "total_laps": 1})
    assert status == 400 and error["error"]["code"] == "invalid_total_laps"
    status, started = post(app, "start", {"track": "practice", "run_id": "http"})
    assert status == 202 and started["run_id"] == "http" and started["job"]["kind"] == "trial"


def test_docker_daemon_selection_matches_the_launch_scripts(monkeypatch, tmp_path):
    socket = tmp_path / "docker.sock"
    monkeypatch.setattr(Path, "is_socket", lambda path: path == socket)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    sim.select_docker_host()
    assert sim.os.environ["DOCKER_HOST"] == f"unix://{socket}"
    monkeypatch.setenv("DOCKER_HOST", "tcp://elsewhere:1")
    sim.select_docker_host()
    assert sim.os.environ["DOCKER_HOST"] == "tcp://elsewhere:1"


def test_optimizer_blocks_trial_preflight_and_start(app):
    app.jobs.items.append(dict(kind="optimizer", state="running"))
    assert "optimizer" in failing(app.sim.preflight("practice"))
    with pytest.raises(ApiError, match="optimizer job"):
        app.sim.start({"track": "practice", "run_id": "busy"})
    app.jobs.start.assert_not_called()
