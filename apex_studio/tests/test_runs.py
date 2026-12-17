from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from apex_studio.api import register_all
from apex_studio import analysis, bags, runs
from apex_studio.api import runs as api
from apex_studio.api.repo import Repository
from apex_studio.maps import MapCatalog
from apex_studio.paths import REPO, init_workspace
from apex_studio.runs import CYCLES, MANIFEST, MAX_LINE, REPORT, CycleData, Runs
from apex_studio.server import Router, WEB
from apex_studio.tests.test_server import local_request


FIXTURES = Path(__file__).parent / "fixtures/runs"


@pytest.fixture
def app(tmp_path):
    workspace = tmp_path / "workspace"
    init_workspace(workspace)
    recordings = tmp_path / "recordings"
    shutil.copytree(FIXTURES, recordings)
    maps = MapCatalog(REPO, workspace)
    jobs = SimpleNamespace(list=Mock(return_value=[]), start=Mock(return_value={"id": "analysis-fixture"}))
    router = Router()
    register_all(router)
    return SimpleNamespace(server_port=8700, token="fixture", web=WEB, jobs=jobs, maps=maps,
                           runs=Runs(recordings, workspace, maps), repository=Repository(REPO), router=router)


def get(app, path, status=200):
    response, headers, raw = local_request(app, "GET", "/api/" + path)
    assert response == status, raw
    assert headers["Cache-Control"] == "no-store"
    return json.loads(raw)


def post(app, path, status):
    auth = {"Origin": "http://127.0.0.1:8700", "Content-Type": "application/json",
            "X-Apex-Token": app.token, "Content-Length": "2"}
    response, _, raw = local_request(app, "POST", "/api/" + path, auth, b"{}")
    assert response == status, raw
    return json.loads(raw)


def test_runs_list_detail_and_report_contract(app):
    catalog = get(app, "runs")
    assert [run["id"] for run in catalog["runs"]] == ["finished", "aborted"]
    assert catalog["tracks"]["practice"]["reference_lap_s"] == pytest.approx(4.800224)
    finished = get(app, "runs/finished")
    assert finished["outcome"]["kind"] == "complete"
    assert finished["laps_done"] == finished["target_laps"] == 6 and finished["scored_laps"] == 5
    assert finished["laps"][0]["warmup"] and finished["best_lap_s"] == pytest.approx(4.8068)
    assert finished["report"]["gate_ms"]["p95"] == pytest.approx(20.548338)
    assert finished["report"]["solver"]["iterations"]["p95"] == 7
    assert finished["report"]["rollout"]["endpoint_rmse_m"] == pytest.approx(0.0331381)
    assert finished["report"]["clearance_mm"]["min"] == pytest.approx(17.8473)
    bins = finished["report"]["per_progress_bin"]
    assert len(bins) == 24 and all(row["gate_ms_p95"] > 0 for row in bins)
    assert bins[0]["start_m"] == 0
    assert bins[-1]["end_m"] == pytest.approx(finished["reference"]["length_m"])
    assert finished["cpu"]["power_profile"] == "performance"
    assert finished["reference"]["id"] == "practice"
    assert any(file["name"] == CYCLES for file in finished["files"])
    aborted = get(app, "runs/aborted")
    assert aborted["outcome"]["kind"] == "abort" and aborted["report"] is None
    assert aborted["fault"]["progress_m"] == pytest.approx(25.763578)
    assert "rejected_nonlinear_rollout" in aborted["fault"]["reason"]
    status, headers, report = local_request(app, "GET", "/api/runs/finished/report")
    assert status == 200 and REPORT in headers["Content-Disposition"]
    assert json.loads(report)["schema"] == "sdu_apex_mpc_run_report/v4"


def test_progress_bins_fold_circuits_recompute_metrics_and_keep_empty_bins(tmp_path):
    (tmp_path / CYCLES).write_text(
        "progress_m,callback_to_gate_ms,e_y_m,speed_error_mps,score_eligible\n"
        "0.5,10,-0.05,3,True\n"
        "24.5,30,0.01,4,True\n"
        "-0.5,25,0.02,,True\n"
        "48.5,200,9,10,False\n"
        ",200,9,10,True\n"
    )
    cycles = CycleData(tmp_path, {})
    assert cycles.progress_bins(None) == []
    bins = cycles.progress_bins(24)
    assert [row["start_m"] for row in bins] == list(range(24))
    assert [row["end_m"] for row in bins] == list(range(1, 25))
    assert sum(row["cycles"] for row in bins) == 3
    assert bins[0]["cycles"] == 2 and bins[0]["gate_ms_p95"] == pytest.approx(29)
    assert bins[0]["max_abs_cross_track_m"] == pytest.approx(0.05)
    assert bins[0]["speed_error_rmse_mps"] == pytest.approx(np.sqrt(12.5))
    assert bins[1]["gate_ms_p95"] is None
    assert bins[-1]["gate_ms_p95"] == 25 and bins[-1]["speed_error_rmse_mps"] is None


def test_series_decimation_lap_split_and_blank_fields(app):
    data = get(app, "runs/finished/series?cols=e_y_m,status,actual_steering_rad&lap=all&x=t_s&max_points=40")
    assert data["units"] == {"e_y_m": "m", "status": "", "actual_steering_rad": "rad"}
    assert data["warmup_lap"] == 1 and {lap["lap"] for lap in data["laps"]} == set(range(7))
    for lap in data["laps"]:
        assert len(lap["x"]) <= 40 and all(len(column) == len(lap["x"]) for column in lap["values"].values())
    assert any(None in lap["values"]["e_y_m"] for lap in data["laps"])
    lap4 = get(app, "runs/finished/series?cols=e_y_m&lap=4&max_points=12")
    assert lap4["x_key"] == "progress_m" and [lap["lap"] for lap in lap4["laps"]] == [4]
    assert len(lap4["laps"][0]["x"]) <= 12
    warmup = get(app, "runs/finished/series?cols=e_y_m&lap=1")
    assert None in warmup["laps"][0]["x"]
    laps = get(app, "runs/finished/laps")["laps"]
    assert len(laps) == 6 and laps[1]["diagnostic_cycles"] > 0
    assert laps[1]["callback_to_gate_ms"]["p95"] > 0 and laps[1]["status_counts"]["accepted_feasible"] > 0
    assert get(app, "runs/finished/series?cols=missing", 400)["error"]["code"] == "invalid_columns"
    assert get(app, "runs/aborted/series?cols=e_y_m", 404)["error"]["code"] == "path_not_found"


def test_run_config_paths_are_relative_or_basenames(app, tmp_path):
    manifest_path = app.runs.directory / "finished" / MANIFEST
    manifest = json.loads(manifest_path.read_text())
    runtime = manifest["runtime"]
    repo_path = REPO / "f1tenth_mpc/config/mpc_practice.yaml"
    external_path = tmp_path / "private/overlay.yaml"
    trajectory_path = REPO / "f1tenth_planning/trajectories/practice/raceline.csv"
    runtime["loaded_configs"] = [
        {"name": "mpc", "path": str(repo_path), "sha256": "profile"},
        {"name": "overlay", "path": str(external_path), "sha256": "overlay"},
    ]
    runtime["trajectory"]["path"] = str(trajectory_path)
    manifest_path.write_text(json.dumps(manifest))

    for data in (get(app, "runs/finished"), get(app, "runs")["runs"][0]):
        assert [row["path"] for row in data["configs"]] == ["f1tenth_mpc/config/mpc_practice.yaml", "overlay.yaml"]
        assert data["reference"]["path"] == "f1tenth_planning/trajectories/practice/raceline.csv"
        assert str(REPO) not in json.dumps(data) and str(tmp_path) not in json.dumps(data)
    assert app.runs.reference(manifest)[1] == trajectory_path

    runtime["trajectory"] = {"path": str(tmp_path / "private/custom.csv"), "sha256": "different"}
    manifest_path.write_text(json.dumps(manifest))
    data = get(app, "runs/finished")
    assert data["reference"]["path"] == "custom.csv"
    assert str(tmp_path) not in json.dumps(data)


def test_bag_topic_table_path_sources_and_recorder_join(app):
    recording = get(app, "runs/finished/bag")
    assert recording["format"] == "sqlite3" and recording["files"] == ["run_0.db3"]
    topic = next(row for row in recording["topics"] if row["name"] == "/current_map_pose")
    count = topic["count"]
    assert count > 40 and topic["rate_hz"] > 0
    assert topic["first_ns"] < topic["last_ns"] and topic["fields"] == ["x", "y", "yaw"]
    assert {row["decoder"] for row in recording["topics"]} >= {"Bool", "Float64", "Float64MultiArray", "JSON"}
    for source in ("map_pose", "ground_truth", "odom", "ekf"):
        result = get(app, f"runs/finished/path?source={source}&max_points=24")
        assert result["frame"] and result["source"] == source and len(result["x"]) <= 24
        assert sorted(result["t_s"]) == result["t_s"] and any(result["lap"])
        assert "e_y_m" in result["metrics"] and len(result["metrics"]["e_y_m"]) == len(result["x"])
        assert any(value is not None for value in result["speed"])
    pose = get(app, "runs/finished/bag/topic?name=%2Fcurrent_map_pose&field=yaw&max_points=12")
    assert 2 <= len(pose["t_s"]) <= 12 and len(pose["values"]["yaw"]) == len(pose["t_s"])
    scalar = get(app, "runs/finished/bag/topic?name=%2Famcl_timing&field=data")
    assert len(scalar["values"]["data"]) == len(scalar["t_s"]) > 0
    assert get(app, "runs/finished/bag/topic?name=%2Fmap", 404)["error"]["code"] == "topic_unavailable"


def test_path_speed_uses_ground_truth_twist_and_full_resolution_domain(app):
    run = app.runs.find("finished")
    stamp = app.runs.bag_stamp(run)
    pose_stamps, _, _ = runs._pose(run.bag, stamp, "/current_map_pose")
    truth_stamps, truth, _ = runs._pose(run.bag, stamp, runs.GROUND_TRUTH_TOPIC)
    pose = get(app, "runs/finished/path?source=map_pose")
    gaps = np.abs(pose_stamps[:, None] - truth_stamps)
    nearest = gaps.argmin(axis=1)
    covered = gaps.min(axis=1) <= 250_000_000
    assert covered.sum() > len(pose_stamps) // 2
    assert np.asarray(pose["speed"])[covered] == pytest.approx(truth["speed"][nearest[covered]], rel=1e-5)
    assert max(pose["speed"]) == pytest.approx(9.28255)
    assert pose["speed_domain"] == pytest.approx(np.percentile(pose["speed"], [2, 98]), rel=1e-5)
    assert get(app, "runs/finished/path?source=map_pose&max_points=12")["speed_domain"] == pose["speed_domain"]


def test_path_speed_uses_controller_when_ground_truth_is_unavailable(app, monkeypatch):
    pose_series = runs._pose

    def pose_without_truth(path, stamp, name):
        if name == runs.GROUND_TRUTH_TOPIC:
            raise bags.BagError("Ground-truth samples are unavailable.")
        return pose_series(path, stamp, name)

    monkeypatch.setattr(runs, "_pose", pose_without_truth)
    pose = get(app, "runs/finished/path?source=map_pose")
    assert sum(speed == abs(forward) for speed, forward in zip(pose["speed"], pose["metrics"]["u_mps"])
               if forward is not None) > len(pose["speed"]) // 2


def test_imports_size_and_path_whitelist(app, tmp_path):
    replays = app.runs.replays
    bag = FIXTURES / "aborted/run/run_0.db3"
    shutil.copyfile(bag, replays / "pulse.db3")
    shutil.copytree(FIXTURES / "aborted/run", replays / "directory")
    (replays / "escape.db3").symlink_to(bag)
    (app.runs.directory / "escape").symlink_to(FIXTURES / "finished", target_is_directory=True)
    records = {run["id"]: run for run in get(app, "runs")["runs"]}
    assert "escape" not in records
    assert records["pulse"]["source"] == records["directory"]["source"] == "imported"
    assert get(app, "runs/pulse")["bag"]["duration_s"] > 0
    assert get(app, "runs/directory/bag")["messages"] > 0
    assert get(app, "runs/pulse/logs/watcher", 404)["error"]["code"] == "log_not_found"
    assert get(app, "runs/finished/logs/%2e%2e", 404)["error"]["code"] == "log_not_found"
    assert get(app, "runs/finished/logs/mpc_parameters", 404)["error"]["code"] == "log_not_found"
    record = app.runs.directory / "aborted" / "watcher.log"
    with record.open("a") as stream:
        stream.write("\nFAULT " + "x" * MAX_LINE + "\nCOLLISION: wall\n")
    assert get(app, "runs/aborted")["outcome"]["kind"] == "collision"
    logs = get(app, "runs/aborted/logs/watcher?offset=-1&limit=65536")
    assert logs["offset"] == logs["size"] - 65536 and logs["text"].endswith("COLLISION: wall\n")


def test_analysis_preview_command_busy_image_and_artifact_visibility(app, monkeypatch):
    monkeypatch.setattr(analysis, "image_available", Mock(return_value=True))
    peek = get(app, "runs/aborted/analyze")
    assert "docker run" in peek["argv_summary"] and "mpc_cycle_detail_diagnostics.jsonl" in peek["argv_summary"]
    app.jobs.start.assert_not_called()
    app.jobs.list.return_value = [{"kind": "trial", "state": "running", "links": {"run_id": "aborted"}}]
    assert get(app, "runs/aborted")["outcome"]["kind"] == "running"
    assert post(app, "runs/aborted/analyze", 409)["error"]["code"] == "resource_busy"
    app.jobs.list.return_value = []
    analysis.image_available.return_value = False
    assert post(app, "runs/aborted/analyze", 400)["error"]["code"] == "missing_image"
    analysis.image_available.return_value = True
    assert post(app, "runs/aborted/analyze", 202)["job"]["id"] == "analysis-fixture"
    kind, title, command, cwd = app.jobs.start.call_args.args
    assert kind == "analysis-docker" and cwd == REPO and title == "Analyze aborted"
    assert app.jobs.start.call_args.kwargs["links"] == {"run_id": "aborted"}
    assert command[command.index("--trajectory") + 1].startswith("/workspace/src/")
    assert command[command.index("--output-csv") + 1] == "/apex-run/" + CYCLES
    for name in (CYCLES, REPORT):
        shutil.copyfile(FIXTURES / "finished" / name, app.runs.directory / "aborted" / name)
    assert get(app, "runs/aborted")["analysis"]["report"]
    assert get(app, "runs/aborted/series?cols=e_y_m")["laps"]
    (app.runs.directory / "aborted" / "run/run_0.db3").unlink()
    assert post(app, "runs/aborted/analyze", 400)["error"]["code"] == "missing_bag"


def test_map_png_and_reference_endpoints(app):
    result = get(app, "maps")
    assert {item["id"] for item in result["maps"]} == {"practice", "competition", "icra"}
    code, headers, data = local_request(app, "GET", "/api/maps/practice/image?theme=light")
    assert code == 200 and headers["Content-Type"] == "image/png" and data.startswith(b"\x89PNG")
    detail = get(app, "racelines/practice")
    assert len(detail["x"]) == 2000 and detail["points"] > 2000


def test_loopback_serves_run_payloads(app, tmp_path):
    import http.client
    import threading

    from apex_studio.server import StudioServer

    try:
        server = StudioServer(0, tmp_path / "transport", runs_dir=app.runs.directory)
    except PermissionError as exc:
        pytest.skip(f"Loopback sockets unavailable: {exc}")
    with server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("GET", "/api/runs/finished/bag")
            response = connection.getresponse()
            assert response.status == 200 and response.getheader("Cache-Control") == "no-store"
            assert json.loads(response.read())["messages"] > 0
        finally:
            connection.close()
            server.shutdown()
            worker.join()
