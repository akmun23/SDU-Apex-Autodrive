from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from apex_studio import mapping
from apex_studio.api import register_all
from apex_studio.maps import MapCatalog
from apex_studio.paths import REPO, ApiError, init_workspace
from apex_studio.server import Router
from apex_studio.tests.test_server import local_request
from apex_studio.tests.test_sim import FakeJobs, checks

REPORT = {"result": "completed_laps", "elapsed_s": 165.1, "distance_m": 54.7, "speed_mps": 0.35, "collisions": 0,
          "lap_count": 1, "map_size": [60, 60]}
YAML = ("image: map.pgm\nmode: trinary\nresolution: 0.05\norigin: [-1.0, -1.0, 0.0]\nnegate: 0\n"
        "occupied_thresh: 0.65\nfree_thresh: 0.25\n")


@pytest.fixture
def app(tmp_path, monkeypatch):
    init_workspace(tmp_path)
    (tmp_path / "jobs").mkdir(exist_ok=True)
    state = SimpleNamespace(checks=checks(simulator_icra={}), containers=[])
    system = SimpleNamespace(snapshot=lambda: {"checks": state.checks, "docker": {"containers": state.containers}},
                             refresh=Mock())
    router = Router()
    register_all(router)
    namespace = SimpleNamespace(
        workspace=tmp_path, maps=MapCatalog(REPO, tmp_path), jobs=FakeJobs(tmp_path / "jobs"),
        repository=SimpleNamespace(root=REPO), system=system, router=router, server_port=8700, token="fixture", state=state)
    namespace.mapping = mapping.Mapping(namespace)
    monkeypatch.setattr(mapping, "_trial_lock_free", lambda: True)
    monkeypatch.setattr(mapping, "shutil", Mock(wraps=mapping.shutil, disk_usage=lambda _: SimpleNamespace(free=12 << 30)))
    return namespace


def finished_run(app, run_id="icra-run", *, report=REPORT):
    folder = app.workspace / "mapping" / run_id
    folder.mkdir(parents=True)
    pixels = np.full((60, 60), 254, dtype=np.uint8)
    pixels[0, :] = pixels[-1, :] = pixels[:, 0] = pixels[:, -1] = 0
    pixels[30, 30] = 0
    (folder / "map.pgm").write_bytes(b"P5\n60 60\n255\n" + pixels.tobytes())
    (folder / "map.yaml").write_text(YAML)
    (folder / "report.json").write_text(json.dumps(report))
    return folder


def test_preflight_lists_both_tracks_and_names_what_blocks_a_run(app):
    options = app.mapping.options()
    assert [(t["id"], t["label"]) for t in options["tracks"]] == [("iros", "IROS 2026"), ("icra", "ICRA 2026")]
    assert all(t["preflight"]["ok"] for t in options["tracks"])
    assert [c["id"] for c in options["tracks"][1]["preflight"]["checks"]][:2] == ["docker", "simulator_icra"]
    app.state.checks = checks(simulator_icra={"status": "fail", "detail": "missing"})
    app.state.containers = [{"name": "sdu_apex_sim_icra", "status": "Up 3 minutes"}]
    blocked = app.mapping.preflight("icra")
    assert not blocked["ok"]
    assert {c["id"] for c in blocked["checks"] if c["status"] != "ok"} == {"simulator_icra", "containers"}
    with pytest.raises(ApiError) as error:
        app.mapping.preflight("monza")
    assert error.value.code == "invalid_track"


def test_start_runs_the_mapping_script_into_the_workspace(app):
    result = app.mapping.start({"track": "icra", "run_id": "first"})
    kind, title, argv, cwd = app.jobs.start.call_args.args[:4]
    assert (kind, argv, cwd) == ("mapping", [str(REPO / "tools/mapping/run_mapping.sh"), "icra"], REPO)
    env = app.jobs.start.call_args.kwargs["env"]
    assert env == {"SDU_APEX_MAPPING_OUTPUT": str(app.workspace / "mapping/first"),
                   "SDU_APEX_MAPPING_MAP_PREFIX": "/mapping/map"}
    assert result["run_id"] == "first" and app.jobs.start.call_args.kwargs["links"] == {"run_id": "first", "track": "icra"}


@pytest.mark.parametrize(("body", "code"), [
    ({}, "invalid_track"), ({"track": "monza"}, "invalid_track"), ({"track": "icra", "extra": 1}, "unknown_field"),
    ({"track": "icra", "run_id": "../x"}, "invalid_run_id"),
])
def test_start_rejects_bad_requests(app, body, code):
    with pytest.raises(ApiError) as error:
        app.mapping.start(body)
    assert error.value.code == code
    app.jobs.start.assert_not_called()


def test_start_refuses_existing_runs_and_failed_preflight(app):
    finished_run(app, "taken")
    with pytest.raises(ApiError) as error:
        app.mapping.start({"track": "icra", "run_id": "taken"})
    assert error.value.code == "run_exists"
    app.state.checks = checks(docker={"status": "fail", "detail": "down"})
    with pytest.raises(ApiError) as error:
        app.mapping.start({"track": "icra"})
    assert error.value.code == "preflight_failed" and "down" in error.value.message
    app.jobs.start.assert_not_called()


def test_live_follows_a_run_from_start_to_a_ready_map(app):
    assert app.mapping.live() == {"active": False, "job_id": None}
    app.mapping.start({"track": "icra", "run_id": "live"})
    assert app.mapping.live()["stage"] == "starting"
    folder = app.workspace / "mapping/live"
    folder.mkdir()  # the runner creates its output folder
    (folder / "status.json").write_text(json.dumps({**REPORT, "result": "running", "distance_m": 12.5}))
    running = app.mapping.live()
    assert (running["stage"], running["active"], running["progress"]["distance_m"]) == ("mapping", True, 12.5)
    for name, data in (("map.pgm", b"P5\n1 1\n255\n\xfe"), ("map.yaml", YAML), ("report.json", json.dumps(REPORT))):
        (folder / name).write_text(data) if isinstance(data, str) else (folder / name).write_bytes(data)
    app.jobs.items[0].update(state="succeeded", ended="2026-12-04T10:03:00.000+00:00", exit_code=0)
    done = app.mapping.live()
    assert (done["stage"], done["active"], done["map_ready"], done["text"]) == ("done", False, True, "The lap is complete.")
    assert done["progress"]["lap_count"] == 1


def test_live_reports_a_collision_and_a_run_that_never_reported(app):
    app.mapping.start({"track": "icra", "run_id": "hit"})
    folder = app.workspace / "mapping/hit"
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps({**REPORT, "result": "collision", "collisions": 2}))
    app.jobs.items[0].update(state="failed", ended="2026-12-04T10:01:00.000+00:00", exit_code=3)
    failed = app.mapping.live()
    assert (failed["stage"], failed["map_ready"], failed["text"]) == ("failed", False, "The car collided with a wall.")
    (folder / "report.json").unlink()
    assert "before it reported" in app.mapping.live()["text"]


def test_import_tidies_the_grid_and_adds_it_to_the_catalog(app):
    finished_run(app)
    added = app.mapping.import_map({"run_id": "icra-run", "name": "icra-own"})
    assert added["map"]["id"] == "workspace-icra-own" and added["report"]["pixels_changed"] == 1
    assert "free_thresh: 0.196" in (app.workspace / "maps/icra-own.yaml").read_text()
    assert app.mapping.live()["active"] is False
    assert json.loads((app.workspace / "mapping/icra-run/imported.json").read_text()) == {"name": "icra-own"}
    with pytest.raises(ApiError) as error:
        app.mapping.import_map({"run_id": "icra-run", "name": "icra-own"})
    assert error.value.code == "map_exists"


def test_import_refuses_runs_without_a_finished_lap_and_bad_names(app):
    finished_run(app, "crashed", report={**REPORT, "result": "collision"})
    with pytest.raises(ApiError) as error:
        app.mapping.import_map({"run_id": "crashed", "name": "x"})
    assert error.value.code == "map_unavailable"
    for body, code in (({"run_id": "../x", "name": "x"}, "invalid_run_id"), ({"run_id": "crashed", "name": "bad name"}, "invalid_name"),
                       ({"run_id": "crashed", "name": "x", "extra": 1}, "unknown_field")):
        with pytest.raises(ApiError) as error:
            app.mapping.import_map(body)
        assert error.value.code == code


def test_endpoints_are_registered(app):
    status, _, payload = local_request(app, "GET", "/api/mapping/options")
    assert status == 200 and [t["id"] for t in json.loads(payload)["tracks"]] == ["iros", "icra"]
    status, _, payload = local_request(app, "GET", "/api/mapping/live")
    assert status == 200 and json.loads(payload) == {"active": False, "job_id": None}
