from __future__ import annotations

import json
import os
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from apex_studio.runs import catalog as runs, report as analysis
from apex_studio.repo.browser import Repository
from apex_studio.maps.catalog import MapCatalog
from apex_studio.core.paths import REPO, init_workspace
from apex_studio.runs.catalog import CYCLES, MAX_LINE, REPORT, Runs
from apex_studio.core.server import register_all, Router, WEB
from apex_studio.tests.test_maps_import import line_csv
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
    assert "apex_studio/analysis/export_trial_performance_report.py" in command[command.index("-lc") + 1]
    assert command[command.index("--trajectory") + 1].startswith("/workspace/src/")
    assert command[command.index("--output-csv") + 1] == "/apex-run/" + CYCLES
    assert peek["argv_summary"] == shlex.join(command)
    assert "--no-diagnostics-jsonl" not in command
    assert command[command.index("--output-diagnostics-jsonl") + 1] == "/apex-run/mpc_cycle_detail_diagnostics.jsonl"
    manifest = app.runs.directory / "aborted/run_manifest.json"
    backup = manifest.with_name("saved-manifest.json")
    manifest.rename(backup)
    manifest.symlink_to(backup.name)
    assert post(app, "runs/aborted/analyze", 400)["error"]["code"] == "analysis_unavailable"
    manifest.unlink()
    backup.rename(manifest)
    for name in (CYCLES, REPORT):
        shutil.copyfile(FIXTURES / "finished" / name, app.runs.directory / "aborted" / name)
    assert get(app, "runs/aborted")["analysis"]["report"]
    assert get(app, "runs/aborted/series?cols=e_y_m")["laps"]
    (app.runs.directory / "aborted" / "run/run_0.db3").unlink()
    assert post(app, "runs/aborted/analyze", 400)["error"]["code"] == "missing_bag"


def test_analysis_refuses_a_same_size_edit_to_the_recorded_raceline(app, monkeypatch):
    record = app.maps.import_raceline({"name": "snapshot", "kind": "accepted", "csv": line_csv()})["raceline"]
    manifest = app.runs.directory / "finished/run_manifest.json"
    data = json.loads(manifest.read_bytes())
    data["runtime"]["trajectory"] = {key: record[key] for key in ("path", "sha256")}
    manifest.write_text(json.dumps(data))
    monkeypatch.setattr(analysis, "image_available", Mock(return_value=True))
    assert get(app, "runs/finished/analyze")["argv_summary"]
    path = app.maps.workspace / record["path"]
    old, raw = path.stat(), path.read_bytes()
    changed = raw.replace(b"0.000000", b"0.001000", 1)
    assert changed != raw and len(changed) == len(raw)
    path.write_bytes(changed)
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert post(app, "runs/finished/analyze", 400)["error"]["code"] == "missing_reference"
    app.jobs.start.assert_not_called()


def test_loopback_serves_run_payloads(app, tmp_path):
    import http.client
    import threading

    from apex_studio.core.server import StudioServer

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


def test_sqlite_state_gap_inspector_accepts_studio_export_with_empty_topic(tmp_path):
    from apex_studio.analysis.inspect_sqlite_state_gaps import analyze

    bag = tmp_path / "run"
    bag.mkdir()
    with sqlite3.connect(bag / "recording.db3") as database:
        database.executescript("""
            create table topics(id integer, name text, type text);
            create table messages(topic_id integer, timestamp integer, data blob);
            insert into topics values (1,'/odom','nav_msgs/msg/Odometry'),
                                      (2,'/amcl_pose','geometry_msgs/msg/PoseWithCovarianceStamped');
            insert into messages values (1,2000000000,X'000100000100000000000000');
        """)
    (tmp_path / "mpc_cycle_detail_diagnostics.jsonl").touch()
    topics = analyze(tmp_path)["state_topics"]
    assert topics["/odom"]["last_stamp_ns"] == 10**9
    assert topics["/amcl_pose"] == dict(last_receipt_ns=None, last_stamp_ns=None, receipt_gap_ms=None)



def test_clearance_gate_reuses_complete_studio_analysis(tmp_path):
    run = tmp_path / "run"
    export = run / "analysis"
    export.mkdir(parents=True)
    report = export / "report.json"
    diagnostics = export / "diag.jsonl"
    report.write_text(json.dumps({
        "per_official_lap_tracking": [{"bag_receipt_end_s": t} for t in range(1, 12)],
        "summary": {"recorded_lap_times_s": [7.0] * 11},
    }))
    diagnostics.write_text("".join(json.dumps({
        "bag_receipt_epoch_s": lap + 0.5,
        "payload": {"progress_m": 38.95 + 17.5, "solver": {
            "physical_minimum_corner_clearance_m": 0.065,
            "desired_clearance_reserve_satisfied": True,
        }},
    }) + "\n" for lap in range(1, 11)))
    output = tmp_path / "gate.json"
    command = [sys.executable, str(REPO / "apex_studio/analysis/compare_mpc_state_to_recorded_truth.py"),
               str(run), "--trajectory", str(REPO / "f1tenth_planning/trajectories/competition/raceline.csv"),
               "--hairpin-gate", "--output", str(output)]

    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    expected = output.read_bytes()
    assert json.loads(expected)["runs"][0]["passed"]

    report.rename(run / "mpc_run_report.json")
    studio_diagnostics = diagnostics.rename(run / "mpc_cycle_detail_diagnostics.jsonl")
    report.write_text("{")  # An incomplete explicit pair is not selected.
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    assert output.read_bytes() == expected

    shutil.copyfile(studio_diagnostics, diagnostics)
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "JSONDecodeError" in result.stderr

    report.unlink()
    studio_diagnostics.unlink()
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "no complete report and diagnostics pair" in result.stderr


def test_recording_analysis_does_not_assume_world_is_map(app):
    run = app.runs.find("finished")
    manifest = run.directory / "run_manifest.json"
    initial = manifest.read_bytes()
    path = "runs/finished/recording-analysis"
    result = get(app, path)
    assert result["reference"]["sha256"] == json.loads(initial)["runtime"]["trajectory"]["sha256"]
    assert result["tracking"]["source"] == "estimate"
    assert result["ground_truth"]["frame"] == "world"
    assert result["localization"]["status"] == "unavailable"
    assert "common map frame" in result["localization"]["reason"]

    # Test the explicit override mechanism; identity is not inferred or stored.
    aligned = get(app, path + "?world_to_map=0%2C0%2C0")
    assert aligned["ground_truth"]["frame"] == "map"
    assert aligned["ground_truth"]["native_frame"] == "world"
    assert aligned["tracking"]["source"] == "ground_truth"
    location = aligned["localization"]
    assert location["matched_estimates"] == 5
    assert location["eligible_estimates"] == 96
    assert location["p95_m"] == pytest.approx(0.0592713012)
    assert "peak_point" in location
    assert get(app, path + "?world_to_map=nan%2C0%2C0", 400)["error"]["code"] == "invalid_world_to_map"
    assert get(app, path)["localization"]["status"] == "unavailable"
    assert manifest.read_bytes() == initial


def test_recording_localization_matches_native_time_cautiously():
    from apex_studio.runs.recording_analysis import _localization

    def native(offsets):
        return dict(stamps=np.array(offsets, dtype=np.int64) + 10**9,
                    recorder_ns=np.arange(len(offsets), dtype=np.int64) * 90_000_000 + 2 * 10**9)

    estimate = native([0, 12_500_000, 55_000_000, 120_000_000])
    truth = native([0, 25_000_000, 100_000_000])
    exy = np.array([[0, 1], [1, .5], [1, 99], [1, 99]], dtype=float)
    txy = np.array([[0, 0], [2, 0], [7, 0]], dtype=float)
    result = _localization(estimate, truth, exy, txy, 2 * 10**9)
    assert result["matched_estimates"] == 2  # Reject wide brackets and extrapolation.
    np.testing.assert_allclose(result["error_m"], [1, .5])
    assert result["p95_m"] == pytest.approx(.975)
    assert result["peak_point"] == {"x": 0.0, "y": 0.0, "t_s": 0.0}

    duplicate = native([0, 25_000_000, 25_000_000, 100_000_000])
    assert _localization(estimate, duplicate, exy, txy[[0, 1, 1, 2]], 2 * 10**9)["matched_estimates"] == 1
    rewound = native([0, 100_000_000, 25_000_000])
    assert _localization(estimate, rewound, exy, txy[[0, 2, 1]], 2 * 10**9)["status"] == "unavailable"


def test_recording_directional_error_uses_truth_heading_and_omits_ambiguous_pairs():
    from apex_studio.runs.recording_analysis import _localization

    offsets = np.arange(4, dtype=np.int64) * 20_000_000 + 10**9
    truth = dict(stamps=offsets, yaw=np.radians([170, -170, 10, np.nan]))
    estimate = dict(stamps=offsets[[0, 0, 1, 2]] + [0, 10**7, 10**7, 10**7],
                    recorder_ns=offsets)
    exy = np.array([[0, -1], [1, -2], [3, 0], [4, 0]])
    txy = np.zeros((4, 2))
    loc = _localization(estimate, truth, exy, txy, 10**9, truth_yaw_offset=np.pi/2)
    assert loc['matched_estimates'] == 4
    np.testing.assert_allclose(loc['error_m'], [1, np.sqrt(5), 3, 4], atol=5e-6)
    split = loc['directional']
    assert split['samples'] == 2  # Exact endpoint and wrapped heading; not 180° or missing.
    np.testing.assert_allclose(split['t_s'], [0, .02])
    np.testing.assert_allclose(split['forward']['signed_m'], [np.cos(np.pi/18), 2], atol=5e-6)
    np.testing.assert_allclose(split['left']['signed_m'], [np.sin(np.pi/18), 1], atol=5e-6)
    assert split['left']['p95_abs_m'] == pytest.approx(np.percentile([np.sin(np.pi/18), 1], 95))
    assert split['forward']['signed_median_m'] == pytest.approx((np.cos(np.pi/18) + 2)/2)


def test_recording_and_replay_map_is_pinned_to_both_sealed_assets(app, tmp_path):
    run = app.runs.find("finished")
    manifest = run.directory / "run_manifest.json"
    original = json.loads(manifest.read_bytes())
    repo = tmp_path / "atlas"
    shutil.copytree(REPO / "f1tenth_planning/maps", repo / "f1tenth_planning/maps")
    shutil.copytree(REPO / "f1tenth_planning/trajectories", repo / "f1tenth_planning/trajectories")
    app.maps.repo = repo

    path = "runs/finished"
    analysis = get(app, path + "/recording-analysis")
    detail = get(app, path)
    assert detail["reference"]["recorded_sha256"] == analysis["reference"]["sha256"]
    current = detail["recorded_map"]
    assert current == analysis["map"] and current["id"] == "practice"
    assert analysis["ground_truth"]["frame"] == "world"
    assert [current["width_px"], current["height_px"]] == [105, 312]
    expected = original["runtime"]["map"]
    assert current["version"] == expected["image"]["sha256"] + expected["yaml"]["sha256"]
    root = "/api/maps/practice/image"
    for theme in ("light", "dark"):
        base = local_request(app, "GET", f"{root}?theme={theme}")
        checked = local_request(app, "GET", f"{root}?theme={theme}&version={current['version']}")
        assert checked[0] == 200 and checked[2] == base[2] and checked[2].startswith(b"\x89PNG")

    pinned = f"{root}?version={current['version']}"
    local_map = repo / "f1tenth_planning/maps"
    for asset, change in (
        ("practice.yaml", lambda data: data.replace(b"-3.68", b"-3.67")),
        ("practice.pgm", lambda data: data[:-1] + bytes([data[-1] ^ 1])),
    ):
        file = local_map / asset
        raw = file.read_bytes()
        file.write_bytes(change(raw))
        assert local_request(app, "GET", pinned)[0] == 404
        assert local_request(app, "GET", root)[0] == 200
        assert get(app, path)["recorded_map"] is None
        file.write_bytes(raw)

    original["sealed_before_launch"] = False
    manifest.write_text(json.dumps(original))
    updated = get(app, path + "/recording-analysis")
    assert updated["map"] is None and updated["estimate"] == analysis["estimate"]
    assert updated["tracking"] == analysis["tracking"]

    # A legacy path can resolve in the catalog without authenticating an overlay.
    original["runtime"]["trajectory"].pop("sha256")
    original.pop("trajectory_sha256", None)
    manifest.write_text(json.dumps(original))
    assert get(app, path)["reference"]["recorded_sha256"] is None
    assert get(app, path + "/recording-analysis")["reference"] is None
