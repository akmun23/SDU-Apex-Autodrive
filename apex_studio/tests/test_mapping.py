from __future__ import annotations

import json
from pathlib import Path
from subprocess import TimeoutExpired
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from apex_studio.sim import mapping
from apex_studio.maps.catalog import MapCatalog
from apex_studio.core.paths import REPO, ApiError, init_workspace
from apex_studio.core.server import register_all, Router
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
    monkeypatch.setattr(mapping, "trial_lock_free", lambda: True)
    monkeypatch.setattr(mapping, "shutil", Mock(wraps=mapping.shutil, disk_usage=Mock(return_value=SimpleNamespace(free=12 << 30))))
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


def test_import_retries_after_partial_cleanup_and_adds_the_grid_to_the_catalog(app, monkeypatch):
    folder = finished_run(app)
    raw = (folder / "map.pgm").read_bytes()
    stale = folder / "tidy"
    stale.mkdir()
    (stale / "map.pgm").write_bytes(b"unfinished old import")
    body = {"run_id": "icra-run", "name": "icra-own"}
    attempted = []
    encoded = json.dumps(body).encode()
    headers = {"Origin": f"http://127.0.0.1:{app.server_port}", "Content-Type": "application/json",
               "X-Apex-Token": app.token, "Content-Length": str(len(encoded))}

    def interrupted(args, **kwargs):
        output = Path(args[-1])
        attempted.append(output)
        output.mkdir()
        (output / "map.pgm").write_bytes(b"incomplete")
        raise TimeoutExpired(args, kwargs["timeout"])

    with monkeypatch.context() as patch:
        patch.setattr(mapping.subprocess, "run", interrupted)
        status, _, payload = local_request(app, "POST", "/api/mapping/import", headers, encoded)
        assert status == 504 and b"tidy_timeout" in payload
    assert len(attempted) == 1 and not attempted[0].parent.exists()
    assert not (folder / "imported.json").exists()
    assert not (app.workspace / "maps/icra-own.yaml").exists()
    status, _, payload = local_request(app, "POST", "/api/mapping/import", headers, encoded)
    assert status == 200
    added = json.loads(payload)
    assert (folder / "map.pgm").read_bytes() == raw
    assert (stale / "map.pgm").read_bytes() == b"unfinished old import"
    assert added["map"]["id"] == "workspace-icra-own" and added["report"]["pixels_changed"] == 1
    assert "free_thresh: 0.196" in (app.workspace / "maps/icra-own.yaml").read_text()
    assert app.mapping.live()["active"] is False
    assert json.loads((app.workspace / "mapping/icra-run/imported.json").read_text()) == {"name": "icra-own"}
    with pytest.raises(ApiError) as error:
        app.mapping.import_map({"run_id": "icra-run", "name": "icra-own"})
    assert error.value.code == "map_exists"


def test_mapping_options_uses_one_readiness_snapshot(app, monkeypatch):
    snapshot = Mock(wraps=app.system.snapshot)
    jobs = Mock(wraps=app.jobs.list)
    lock = Mock(return_value=True)
    monkeypatch.setattr(app.system, "snapshot", snapshot)
    monkeypatch.setattr(app.jobs, "list", jobs)
    monkeypatch.setattr(mapping, "trial_lock_free", lock)
    app.state.checks = checks(simulator_icra={"status": "fail", "detail": "missing"})

    status, _, payload = local_request(app, "GET", "/api/mapping/options?refresh=1")
    assert status == 200
    app.system.refresh.assert_called_once_with()
    for probe in (snapshot, jobs, lock, mapping.shutil.disk_usage):
        probe.assert_called_once()
    iros, icra = (row["preflight"] for row in json.loads(payload)["tracks"])
    assert iros["ok"] and not icra["ok"]
    assert iros["checks"][0] == icra["checks"][0]
    assert iros["checks"][2:] == icra["checks"][2:]


def test_endpoints_are_registered(app):
    status, _, payload = local_request(app, "GET", "/api/mapping/options")
    assert status == 200 and [t["id"] for t in json.loads(payload)["tracks"]] == ["iros", "icra"]
    status, _, payload = local_request(app, "GET", "/api/mapping/live")
    assert status == 200 and json.loads(payload) == {"active": False, "job_id": None}
