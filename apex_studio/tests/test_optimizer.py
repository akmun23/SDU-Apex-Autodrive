"""Use catalog fakes and source-export receipts to exercise Studio optimizer routes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from apex_studio.api import optimizer
from apex_studio.maps import MapCatalog
from apex_studio.paths import ApiError, REPO, init_workspace
from apex_studio.server import Router
from apex_studio.tests.test_server import local_request
from raceline_optimizer.optimizer_export import input_route_contract
from raceline_optimizer.optimizer_input_catalog import _input_storage

ROUTE = "b" * 64
REVISION = "d" * 32
ROUTES = [dict(id=ROUTE, preview=[[0, 0], [1, 0], [0, 1]], length_m=3)]
REV = dict(id=REVISION, phase="ready", mode="cold", source_only=True, stage="input_ready",
           actions=["start"], can_create=True, selected_route_id=ROUTE, direction="clockwise",
           routes=ROUTES, practice_reference=True)


class Catalog:
    def __init__(self, path: Path):
        self.path = path
        self.raw = dict(id=None, phase="empty", mode=None, actions=[], source_only=True, can_create=True)
        self.work: Path | None = None
        self.calls = []

    def observation(self) -> tuple[dict, Path | None]:
        return self.raw, self.work

    def status(self) -> dict:
        return self.raw

    def preview_for_create(self, pgm: bytes, metadata: bytes) -> dict:
        self.calls.append(("preview", pgm, metadata))
        return dict(routes=ROUTES, selected_route_id=ROUTE)

    def create(self, pgm: bytes, metadata: bytes, seed: bytes | None, **selection) -> dict:
        self.calls.append(("prepare", pgm, metadata, seed, selection))
        self.raw = REV.copy()
        return self.raw

    def action(self, name: str, *, expected_revision: str) -> dict:
        self.calls.append((name, expected_revision))
        if expected_revision != self.raw["id"]:
            raise RuntimeError("The selected input revision changed.")
        phase, stage, actions = {
            "start": ("running", "starting", ["pause"]),
            "pause": ("pausing", "starting", []),
            "resume": ("running", "starting", ["pause"]),
        }[name]
        self.raw = dict(self.raw, phase=phase, actions=actions, stage=stage)
        return self.raw


@pytest.fixture
def app(tmp_path, monkeypatch):
    init_workspace(tmp_path)
    maps = MapCatalog(REPO, tmp_path)
    monkeypatch.setattr(optimizer, "InputCampaignCatalog", Catalog)
    monkeypatch.setattr(optimizer.Optimizer, "capability", staticmethod(
        lambda: dict(python="/local/python", casadi=True, native_kernel=True)
    ))
    control = optimizer.Optimizer(tmp_path, maps)
    router = Router()
    optimizer.register(router)
    yield SimpleNamespace(router=router, token="fixture-token", server_port=8700, optimizer=control)
    control.close()


def request(app, path: str, body: dict | None = None) -> tuple[int, dict]:
    route = optimizer.BASE + path
    if body is None:
        status, _, data = local_request(app, "GET", route)
    else:
        raw = json.dumps(body).encode()
        headers = {"Content-Type": "application/json", "Content-Length": str(len(raw)),
                   "Origin": "http://127.0.0.1:8700", "X-Apex-Token": app.token}
        status, _, data = local_request(app, "POST", route, headers, raw)
    return status, json.loads(data)


def change(app, path: str, body: dict) -> tuple[int, dict]:
    status, result = request(app, path, body)
    assert status == 202
    ident, future = app.optimizer.operations[-1]
    assert ident == result["operation"]
    try:
        future.result(timeout=3)
    except ApiError:
        pass
    return request(app, f"/operations/{ident}")


def test_open_preview_prepare_and_revision_checked_actions(app):
    code, initial = request(app, "/state")
    assert code == 200 and not initial["opened"] and initial["status"] is None
    assert not Path(initial["catalog_dir"]).exists()
    assert initial["capable"] == dict(python="/local/python", casadi=True, native_kernel=True)
    code, opened = change(app, "/open", {})
    assert code == 200 and opened["opened"] and opened["status"]["phase"] == "empty"
    catalog = app.optimizer.catalog
    assert catalog.path == Path(initial["catalog_dir"])

    code, preview = change(app, "/preview", {"map_id": "practice"})
    assert code == 200 and preview["selected_route_id"] == ROUTE and preview["routes"] == ROUTES
    base = REPO / "f1tenth_planning/maps/practice"
    pgm, yaml = base.with_suffix(".pgm").read_bytes(), base.with_suffix(".yaml").read_bytes()
    assert catalog.calls == [("preview", pgm, yaml)]
    seed = app.optimizer.workspace / "racelines/accepted/witness.npz"
    seed.write_bytes(b"fixture witness")
    code, seeds = request(app, "/seeds")
    assert code == 200 and len(seeds["seeds"]) == 1
    code, result = change(app, "/prepare", dict(route_id=ROUTE, direction="clockwise",
                          seed_id=seeds["seeds"][0]["id"], expected_revision=None))
    assert code == 200 and result["id"] == REVISION and result["actions"] == ["start"]
    assert catalog.calls[-1] == ("prepare", pgm, yaml, b"fixture witness",
                                 dict(route_id=ROUTE, direction="clockwise", expected_revision=None))
    assert change(app, "/action", dict(name="start", expected_revision="0" * 32))[0] == 409
    assert change(app, "/action", dict(name="start", expected_revision=REVISION))[1]["phase"] == "running"
    assert change(app, "/action", dict(name="pause", expected_revision=REVISION))[1]["phase"] == "pausing"
    catalog.raw.update(phase="paused", actions=["resume"])
    assert change(app, "/action", dict(name="resume", expected_revision=REVISION))[1]["phase"] == "running"
    assert catalog.calls[-1] == ("resume", REVISION)


def test_rejected_selections_and_private_storage(app, tmp_path):
    assert change(app, "/open", {"state_dir": "../private"})[0] == 400
    assert change(app, "/open", {"state_dir": str(REPO / ".git")})[0] == 400
    (tmp_path / "attached").mkdir(mode=0o700)
    assert change(app, "/open", {"state_dir": "attached"})[0] == 200
    assert change(app, "/preview", {"map_id": "../path"})[0] == 400
    assert change(app, "/prepare", dict(route_id=ROUTE, direction="clockwise", expected_revision=None))[0] == 400
    assert change(app, "/action", {"name": "start"})[0] == 400
    assert change(app, "/action", {"name": "arbitrary", "expected_revision": None})[0] == 400
    with pytest.raises(ValueError):
        _input_storage(REPO / "f1tenth_planning/optimizer-v3")
    with pytest.raises(ValueError):
        _input_storage(REPO / ".git/optimizer-v3")
    for rel in ("studio-data/optimizer-v3", "studio-data/private-catalog"):
        assert _input_storage(REPO / rel) == REPO / rel


def test_preview_tells_why_the_optimizer_refused_a_map(app, monkeypatch):
    assert change(app, "/open", {})[0] == 200

    def refuse(pgm, metadata):
        raise ValueError("More than eight occupied interior islands are present; topology is ambiguous.")

    monkeypatch.setattr(app.optimizer.catalog, "preview_for_create", refuse)
    code, body = change(app, "/preview", {"map_id": "practice"})
    assert code == 400 and body["error"]["code"] == "optimizer_input"
    assert body["error"]["message"] == ("The optimizer cannot use this map: "
                                        "More than eight occupied interior islands are present; topology is ambiguous.")
    monkeypatch.setattr(app.optimizer.catalog, "preview_for_create", lambda pgm, metadata: dict(routes=[], selected_route_id=None))
    assert "closed driveable circuit" in change(app, "/preview", {"map_id": "practice"})[1]["error"]["message"]


def write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_export_fixture(workspace: Path, catalog: Catalog) -> tuple[str, bytes, Path]:
    job = workspace / "optimizer-v3" / "run-fixture" / "job"
    bundle, run = job / "inputs", job / "run"
    bundle.mkdir(parents=True)
    source = REPO / "f1tenth_planning/maps/practice"
    image = source.with_suffix(".pgm").read_bytes()
    (bundle / "map.pgm").write_bytes(image)
    (bundle / "map.yaml").write_bytes(source.with_suffix(".yaml").read_bytes())
    map_sha, source_sha = digest(image), "c" * 64
    inputs = dict(direction="clockwise", route_gates=[[0, i, 1, i] for i in range(4)],
                  files={"map.pgm": map_sha, "selected_route.csv": "a" * 64})
    write(bundle / "manifest.json", inputs)
    route, route_sha = input_route_contract(inputs)
    trace = run / "starts" / "seed" / "source_trace.npz"
    trace.parent.mkdir(parents=True)
    trace.write_bytes(b"fixture source trace")
    witness = b"fixture witness"
    ident = digest(witness)[:16]
    export = run / "exports" / ident
    export.mkdir(parents=True)
    csv = b"s_m,x_m,y_m,body_forward_speed_mps\n0,0,0,4\n1,1,0,5\n2,0,1,6\n"
    csv_path = export / "reference.csv"
    csv_path.write_bytes(csv)
    (export / "witness.npz").write_bytes(witness)
    write(export / "report.json", dict(status="source_witness_passed", source_plant_sha256=source_sha,
        required_margin_m=.05, map_sha256=map_sha, trial_lap_s=4.8, max_periodicity_defect=1e-8,
        max_local_dynamic_defect=1e-8, clearance_numerical_tolerance_m=1e-6,
        reference_export=dict(sha256=digest(csv)), rollout=dict(minimum_1ms_footprint_slack_m=.008, full_lap_xy_max_m=.012, source_trace=str(trace)),
        map_route_validation=dict(schema="sdu-native-map-route-proof/v1", status="passed",
            direction="clockwise", route_sha256=route_sha, crossing_ticks=[1, 2, 3, 4],
            trace_sha256=digest(trace.read_bytes()))))
    manifest = export / "manifest.json"
    write(manifest, dict(files=dict(witness=str(export / "witness.npz"), validation=str(export / "report.json"),
                                   raceline=str(csv_path)), source_only=True, witness_sha256=digest(witness),
                         lap_s=4.8, direction="clockwise", map_route_sha256=route_sha,
                         source_plant_sha256=source_sha, unity_validated=False, mpc_validated=False, runtime_promoted=False))
    write(run / "optimizer.json", dict(best_manifest=str(manifest), stage="adaptive_minimum_time_search",
        contract=dict(source_sha256=source_sha, map_route=route, map_route_sha256=route_sha)))
    write(job / "clock.json", dict(id=REVISION, start_wall_ns=time.time_ns() - 3_000_000_000))
    (job / "worker.log").write_text('{"stage":"periodic_bootstrap"}\n  2 3.2 0.0004 1.0 next\n')
    catalog.work = run
    catalog.raw = dict(REV, phase="running", stage="adaptive_minimum_time_search", actions=["pause"],
                       best_lap_s=4.8, best_reserve_m=.008)
    return ident, csv, csv_path


def test_snapshot_tracks_verified_exports_and_promotion(app, tmp_path):
    assert change(app, "/open", {})[0] == 200
    ident, csv, csv_path = make_export_fixture(tmp_path, app.optimizer.catalog)
    app.optimizer.observe()
    status, snapshot = request(app, "/snapshot")
    assert status == 200 and snapshot["best_id"] == ident
    assert snapshot["history"][0]["lap_s"] == 4.8
    assert snapshot["ipopt_history"][0]["primal_infeasibility"] == .0004
    assert snapshot["stages"] == ["periodic_bootstrap", "adaptive_minimum_time_search"]
    assert all(gate["status"] == "passed" for gate in snapshot["acceptance"]["gates"])
    assert request(app, "/track")[1]["layers"][-1]["v"] == [4., 5., 6.]
    assert request(app, "/exports")[1]["exports"][0]["sha256"] == digest(csv)
    assert local_request(app, "GET", optimizer.BASE + f"/exports/{ident}/download")[2] == csv
    assert local_request(app, "GET", optimizer.BASE + f"/map/{REVISION}/image?theme=light")[2].startswith(b"\x89PNG")
    endpoint = f"/exports/{ident}/promote"
    assert change(app, endpoint, {"as": "accepted"})[0] == 400
    status, promoted = change(app, endpoint, {"as": "candidate"})
    assert status == 200 and (tmp_path / promoted["path"]).read_bytes() == csv
    assert app.optimizer.maps.raceline(promoted["id"])["sha256"] == digest(csv)
    assert change(app, endpoint, {"as": "candidate"}) == (200, promoted)
    csv_path.write_bytes(b"changed")
    assert change(app, endpoint, {"as": "candidate"})[0] == 404


def test_promotion_rejects_source_and_destination_symlinks(app, tmp_path):
    assert change(app, "/open", {})[0] == 200
    ident, csv, csv_path = make_export_fixture(tmp_path, app.optimizer.catalog)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "tracked.csv"
    target.write_bytes(csv)
    csv_path.unlink()
    csv_path.symlink_to(target)
    endpoint = f"/exports/{ident}/promote"
    assert change(app, endpoint, {"as": "candidate"})[0] == 404
    csv_path.unlink()
    csv_path.write_bytes(csv)
    candidates = tmp_path / "racelines/candidates"
    candidates.rmdir()
    candidates.symlink_to(outside, target_is_directory=True)
    assert change(app, endpoint, {"as": "candidate"})[0] == 403
    assert list(outside.iterdir()) == [target]
