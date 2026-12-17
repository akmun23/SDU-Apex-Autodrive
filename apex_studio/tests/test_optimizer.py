"""Optimizer API with synthetic evidence and a recording job launcher."""

import base64
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from apex_studio.api import optimizer, register_all
from apex_studio.jobs import JobManager
from apex_studio.maps import MapCatalog
from apex_studio.optimizer import OptimizerObserver, WITNESS_LIMIT
from apex_studio.paths import ApiError, REPO, init_workspace
from apex_studio.server import Router
from apex_studio.tests.test_server import local_request
from raceline_optimizer.ros_map_io import read_ros_yaml

INPUT = dict(map_id="practice", direction="clockwise")
FILE = "practice-orbit-1234.npz"
DATA = b"fixture"
PROOF = dict(witness=FILE, witness_sha=hashlib.sha256(DATA).hexdigest(), lap_s=4.811, extra_mm=.975)
ATTEMPT = dict(event="candidate", target_ms=4811, cut_ms=4, last_defect=3.12e-14,
               solver="target local residual", iterations=86, verified=PROOF, paid_s=51.98)


def line(row):
    return json.dumps(row) + "\n"


@pytest.fixture
def app(tmp_path, monkeypatch):
    init_workspace(tmp_path)
    router = Router()
    register_all(router)
    jobs = Mock()
    jobs.list.return_value = []
    jobs.start.return_value = dict(id="job", kind="optimizer", state="running")
    monkeypatch.setattr(optimizer, "preflight", Mock())
    return SimpleNamespace(router=router, token="fixture", server_port=8700, jobs=jobs,
                           optimizer=optimizer.Optimizer(tmp_path, MapCatalog(REPO, tmp_path), jobs))


def request(app, body=None, query="", status=200):
    raw = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "Content-Length": str(len(raw)),
               "Origin": "http://127.0.0.1:8700", "X-Apex-Token": app.token}
    response = (local_request(app, "GET", "/api/optimizer" + query) if body is None else
                local_request(app, "POST", "/api/optimizer/start", headers, raw))
    assert response[0] == status, response[2]
    return json.loads(response[2])


def test_private_map_launch_and_recovered_job(app, tmp_path):
    ident = request(app, INPUT, status=202)["id"]
    folder = tmp_path / "optimizer-searches" / ident
    assert folder.stat().st_mode & 0o777 == 0o700
    assert not (folder / "output").exists()
    yaml = (folder / "map.yaml").read_bytes()
    assert read_ros_yaml(yaml, require_mode=True)["image"] == "map.pgm"
    metadata = json.loads((folder / "studio.json").read_bytes())
    assert metadata["map_id"] == "practice" and metadata["direction"] == "clockwise"
    assert metadata["map_sha256"] == hashlib.sha256((folder / "map.pgm").read_bytes() + b"\0" + yaml).hexdigest()
    args, kwargs = app.jobs.start.call_args
    assert args[0] == "optimizer" and args[3] == REPO
    assert args[2] == [sys.executable, str(optimizer.SCRIPT), "--map", str(folder / "map.yaml"), "--direction",
                       "clockwise", "--output-dir", str(folder / "output"), "--budget-s", "600", "--workers", "1"]
    assert kwargs["links"] == {"optimizer": ident}
    assert kwargs["env"] == dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    app.jobs.list.return_value = [dict(app.jobs.start.return_value, links=kwargs["links"],
                                      started="2026-01-01T10:00:00+00:00")]
    run = request(app)["current"]
    assert run["phase"] == "starting" and run["budget_s"] == 600 and run["job_id"] == "job"
    app.jobs.list.return_value[0].update(state="stopped", ended="2026-01-01T10:00:09+00:00")
    out = folder / "output"
    out.mkdir()
    (out / FILE).write_bytes(DATA)
    (out / "run.jsonl").write_text(line(ATTEMPT))
    app.optimizer = optimizer.Optimizer(tmp_path, app.optimizer.maps, app.jobs)
    run = request(app, query="?run=" + ident)["current"]
    assert run["phase"] == "stopped" and run["elapsed_s"] == 9
    assert run["stop"] is None and run["best"]["lap_s"] == 4.811
    app.jobs.list.return_value[0]["state"] = "failed"
    assert request(app)["current"]["phase"] == "failed"


def test_incremental_log_partial_line_and_replacement(tmp_path):
    observer = OptimizerObserver(tmp_path, Path("."))
    job = dict(id="job", state="running")
    proposal = dict(event="proposal", score=4.9, profile_sha="a" * 64, paid_s=4)
    log = tmp_path / "run.jsonl"
    log.write_text(line(proposal) + "broken\n" + line(ATTEMPT)[:-1])
    (tmp_path / FILE).write_bytes(DATA)
    first = observer.snapshot(job)
    assert first["phase"] == "searching" and first["proposal"]["score"] == 4.9
    assert first["proposal"]["profile_sha"] == "a" * 64 and not first["candidates"]
    assert not first["witnesses"][0]["verified"]
    with log.open("a") as stream:
        stream.write("\n")
    second = observer.snapshot(job)
    assert second["last_target_ms"] == 4811 and second["best"]["extra_mm"] == .975
    assert second["candidates"] == [dict({k: v for k, v in ATTEMPT.items() if k not in ("event", "verified")},
                                         **PROOF, verified=True, refused=None)]
    assert observer.snapshot(job) == second
    log.write_text(line(dict(event="candidate", paid_s=7, refused="outside road")))
    assert observer.snapshot(job)["best"] is None
    assert observer.snapshot(job)["candidates"][0]["refused"] == "outside road"


def test_cli_baseline_continue_download_and_tamper(app, tmp_path):
    folder = tmp_path / "cli"
    folder.mkdir()
    (folder / "run.jsonl").write_text(line(dict(event="resume", target_ms=4807,
        baseline=dict(PROOF, proof_paid_s=14.82, paid_s=14.83))))
    (folder / FILE).write_bytes(DATA)
    (folder / "orphan.npz").write_bytes(DATA)
    (folder / "run-summary.json").write_text(line(dict(best=PROOF, stop="search budget reserve", budget_s=600,
                                                       paid_s=597.5, last_target_ms=4805)))
    state = request(app)
    run = state["current"]
    assert run["phase"] == "finished" and run["elapsed_s"] == 597.5
    assert run["baseline"]["proof_paid_s"] == 14.82 and run["last_target_ms"] == 4805
    assert run["best"]["lap_s"] == 4.811 and len(state["seeds"]) == 1
    assert not next(w for w in run["witnesses"] if w["witness"] == "orphan.npz")["verified"]
    url = f'/api/optimizer/{run["id"]}/witness/{FILE}'
    status, headers, data = local_request(app, "GET", url)
    assert status == 200 and data == DATA and "attachment" in headers["Content-Disposition"]
    resume = {k: state["seeds"][0][k] for k in ("run", "witness", "witness_sha")}
    (folder / "pending").mkdir()
    (folder / "pending" / "speed-a.pending.npz").write_bytes(b"draft")
    (folder / "pending" / "notes.txt").write_bytes(b"not a draft")
    (folder / "pending" / "link.pending.npz").symlink_to(folder / FILE)
    result = request(app, dict(INPUT, resume=resume, budget_s=7200, workers=4), status=202)
    copy = tmp_path / optimizer.ROOT / result["id"] / "resume" / "resume.npz"
    assert copy.read_bytes() == DATA
    assert app.jobs.start.call_args.args[2][-4:] == ["--workers", "4", "--resume-witness", str(copy)]
    assert (copy.parent / "run.jsonl").read_bytes() == (folder / "run.jsonl").read_bytes()
    assert sorted(p.name for p in (copy.parent / "pending").iterdir()) == ["speed-a.pending.npz"]
    assert (copy.parent / "pending" / "speed-a.pending.npz").read_bytes() == b"draft"
    assert request(app, query="?run=" + result["id"])["current"]["workers"] == 4
    (folder / FILE).write_bytes(b"changed")
    state = request(app, query="?run=" + run["id"])
    assert state["current"]["best"] is None and not state["seeds"]
    request(app, dict(INPUT, resume=resume), status=409)
    request(app, dict(INPUT, resume=dict(resume, witness="orphan.npz")), status=409)


def test_import_and_setup_error_without_events(app, tmp_path):
    upload = dict(name="lap.npz", data=base64.b64encode(DATA).decode())
    ident = request(app, dict(INPUT, upload=upload, budget_s=1), status=202)["id"]
    folder = tmp_path / optimizer.ROOT / ident
    assert (folder / "resume" / "resume.npz").read_bytes() == DATA
    output = folder / "output"
    output.mkdir()
    failure = "map, model or route identity mismatch"
    (output / "run-summary.json").write_text(line(dict(stop="search error", failure=failure, paid_s=.6)))
    run = request(app)["current"]
    assert run["phase"] == "failed" and run["failure"] == failure and run["resume_source"] == "lap.npz"
    assert not run["candidates"] and run["elapsed_s"] == .6
    for name in ("../escape.npz", "/tmp/input.npz", "file.csv"):
        request(app, dict(INPUT, upload=dict(upload, name=name)), status=400)
    request(app, dict(INPUT, upload=dict(upload, data="!")), status=400)
    large = base64.b64encode(b"x" * (WITNESS_LIMIT + 1)).decode()
    request(app, dict(INPUT, upload=dict(upload, data=large)), status=413)
    app.jobs.start.assert_called_once()


def test_symlinks_and_path_escape(app, tmp_path):
    root = tmp_path / optimizer.ROOT
    folder = root / "example"
    folder.mkdir()
    (folder / "run.jsonl").write_text(line(ATTEMPT))
    (tmp_path / "asset.npz").write_bytes(DATA)
    (folder / FILE).symlink_to(tmp_path / "asset.npz")
    (tmp_path / "summary").write_text(line(dict(stop="search error", failure="secret")))
    (folder / "run-summary.json").symlink_to(tmp_path / "summary")
    (root / "alias").symlink_to(folder)
    state = request(app)
    assert len(state["runs"]) == 1 and not state["current"]["witnesses"] and not state["current"]["stop"]
    assert local_request(app, "GET", "/api/optimizer/example/witness/" + FILE)[0] == 409
    (folder / FILE).unlink()
    (folder / FILE).write_bytes(DATA)
    (folder / "run.jsonl").rename(tmp_path / "events")
    (folder / "run.jsonl").symlink_to(tmp_path / "events")
    assert request(app)["current"]["best"] is None
    request(app, query="?run=..", status=404)
    request(app, dict(INPUT, resume=dict(run="example", witness="../asset.npz", witness_sha="x")), status=400)
    root.rename(tmp_path / "redirect")
    root.symlink_to(tmp_path / "redirect")
    request(app, INPUT, status=403)
    app.jobs.start.assert_not_called()


def test_invalid_inputs_and_trial_conflict(app):
    for changes in (dict(direction="counterclockwise"), dict(direction="sideways"), dict(map_id="../map"), dict(budget_s=True),
                    dict(budget_s=0), dict(budget_s=float("inf")), dict(budget_s=float("nan")), dict(workers=0), dict(workers=17), dict(workers=True), dict(workers=2.0), dict(adaptive_phases=1), dict(output_dir="/tmp")):
        request(app, {**INPUT, **changes}, status=400)
    app.jobs.list.return_value = [dict(kind="trial", state="running")]
    assert request(app)["trial_active"]
    assert request(app, INPUT, status=409)["error"]["code"] == "resource_busy"
    app.jobs.start.assert_not_called()


def test_competition_counterclockwise_search_exports_in_its_direction(app, tmp_path, exporter):
    ident = request(app, dict(map_id="competition", direction="counterclockwise"), status=202)["id"]
    argv = app.jobs.start.call_args[0][2]
    assert argv[argv.index("--direction") + 1] == "counterclockwise"
    out = tmp_path / optimizer.ROOT / ident / "output"
    out.mkdir()
    (out / FILE).write_bytes(DATA)
    sha = hashlib.sha256(DATA).hexdigest()
    (out / "run.jsonl").write_text(line(dict(ATTEMPT, verified=dict(PROOF, witness_sha=sha))))
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha))[0] == 200
    assert exporter[0][exporter[0].index("--direction") + 1] == "counterclockwise"


@pytest.mark.parametrize("kind,active", [("optimizer", "trial"), ("trial", "optimizer")])
def test_job_admission_rechecks_conflict(tmp_path, monkeypatch, kind, active):
    jobs = JobManager(tmp_path)
    monkeypatch.setattr(jobs, "list", lambda: [dict(kind=active, state="queued")])
    with pytest.raises(ApiError, match="cannot run together"):
        jobs.start(kind, "test", ["unused"], tmp_path)


def test_preflight_checks_toolchain_and_exact_interpreter(monkeypatch):
    monkeypatch.setattr(optimizer.shutil, "which", lambda _: None)
    with pytest.raises(ApiError, match="C\\+\\+17"):
        optimizer.preflight()
    monkeypatch.setattr(optimizer.shutil, "which", lambda _: "/usr/bin/g++")
    monkeypatch.setattr(optimizer, "find_library", lambda _: "libgeos_c.so")
    library = SimpleNamespace()
    monkeypatch.setattr(optimizer.ctypes, "CDLL", lambda _: library)
    with pytest.raises(ApiError, match="GEOSPreparedDistance_r"):
        optimizer.preflight()
    library.GEOSPreparedDistance_r = object()
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    with pytest.raises(ApiError, match="venv"):
        optimizer.preflight()
    monkeypatch.setattr(sys, "prefix", "/venv")
    probe = Mock(return_value=SimpleNamespace(returncode=1, stderr="missing module"))
    monkeypatch.setattr(optimizer.subprocess, "run", probe)
    with pytest.raises(ApiError, match="missing module"):
        optimizer.preflight()
    assert probe.call_args.args[0] == [sys.executable, str(optimizer.SCRIPT), "--help"]


def test_cli_files_without_log_and_complete_event(app, tmp_path):
    folder = tmp_path / optimizer.ROOT / "copied"
    folder.mkdir()
    (folder / FILE).write_bytes(DATA)
    run = request(app)["current"]
    assert run["phase"] == "unknown" and run["best"] is None
    assert run["witnesses"][0]["verified"] is False
    (folder / "run-summary.json").write_text('{"stop":')
    (folder / "run.jsonl").write_text("x" * (80 << 10) + "\n" + line(ATTEMPT) +
        line(dict(event="complete", stop="search budget reserve", paid_s=62, budget_s=70, last_target_ms=4810)))
    run = request(app)["current"]
    assert run["phase"] == "finished" and run["last_target_ms"] == 4810
    assert run["best"]["witness_sha"] == PROOF["witness_sha"]
    assert run["elapsed_s"] == 62 and run["budget_s"] == 70
    (folder / FILE).write_bytes(b"x" * (WITNESS_LIMIT + 1))
    assert local_request(app, "GET", "/api/optimizer/copied/witness/" + FILE)[0] == 409


def test_phase_and_verified_speed_and_margin_events(app, tmp_path):
    ident = request(app, INPUT, status=202)["id"]
    folder = tmp_path / optimizer.ROOT / ident
    app.jobs.list.return_value = [dict(app.jobs.start.return_value, links=app.jobs.start.call_args[1]["links"])]
    out = folder / "output"
    out.mkdir()
    speed, margin = "practice-adaptive-1.npz", "practice-margin-1.npz"
    (out / speed).write_bytes(b"speed")
    (out / margin).write_bytes(b"margin")
    proof = lambda name, data, lap, extra: dict(witness=name, witness_sha=hashlib.sha256(data).hexdigest(),
                                                lap_s=lap, extra_mm=extra)
    (out / "run.jsonl").write_text(
        line(dict(event="verified_speed", **proof(speed, b"speed", 4.8, .9)))
        + line(dict(event="phase", phase="margin", reason="two distinct paid speed attempts resolved without proof"))
        + line(dict(event="verified_margin", **proof(margin, b"margin", 4.8, 1.4))))
    run = request(app)["current"]
    assert run["note"] == dict(phase="margin", reason="two distinct paid speed attempts resolved without proof")
    (out / "run.jsonl").write_text((out / "run.jsonl").read_text()
        + line(dict(event="search_redirect", reason="natural stall on tight parent", failed_cut_ms=8)))
    assert request(app)["current"]["note"] == dict(phase="redirect", reason="natural stall on tight parent")
    assert {w["witness"]: w["verified"] for w in run["witnesses"]} == {speed: True, margin: True}
    assert run["best"]["witness"] == margin


def test_verified_witness_line_for_the_map(app, tmp_path):
    knots = np.zeros((4, 21))
    knots[:, 0], knots[:, 1], knots[:, 3] = [0, 1, 2, 0], [0, 0, 1, 1], [2.5, 3, 4, 2.5]
    path = tmp_path / "archive.npz"
    np.savez(path, knots=knots)
    data = path.read_bytes()
    folder = tmp_path / "cli"
    folder.mkdir()
    (folder / FILE).write_bytes(data)
    proof = dict(PROOF, witness_sha=hashlib.sha256(data).hexdigest())
    (folder / "run.jsonl").write_text(line(dict(ATTEMPT, verified=proof)))
    url = f"/api/optimizer/workspace:cli/line/{FILE}?sha={proof['witness_sha']}"
    status, _, body = local_request(app, "GET", url)
    assert status == 200 and json.loads(body) == dict(x=[0, 1, 2, 0], y=[0, 0, 1, 1], speed=[2.5, 3, 4, 2.5])
    assert local_request(app, "GET", f"/api/optimizer/workspace:cli/line/{FILE}")[0] == 400
    assert local_request(app, "GET", f"/api/optimizer/workspace:cli/line/{FILE}?sha={'0' * 64}")[0] == 409
    (folder / FILE).write_bytes(DATA)
    (folder / "run.jsonl").write_text(line(dict(ATTEMPT, verified=dict(PROOF, witness_sha=hashlib.sha256(DATA).hexdigest()))))
    status, _, body = local_request(app, "GET", f"/api/optimizer/workspace:cli/line/{FILE}?sha={hashlib.sha256(DATA).hexdigest()}")
    assert status == 422 and "readable raceline" in body.decode()


CSV = "# s_m,x_m,y_m,psi_rad,kappa_radpm,body_forward_speed_mps,acceleration_mps2,d_left_m,d_right_m\n" + "".join(
    f"{s / 10},{x},{y},0,0,4,0,1,1\n" for s, (x, y) in enumerate([(0, 0), (1, 0), (2, 0), (2, 1), (1, 1)]))


def export_post(app, ident, body):
    raw = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "Content-Length": str(len(raw)),
               "Origin": "http://127.0.0.1:8700", "X-Apex-Token": app.token}
    status, _, data = local_request(app, "POST", f"/api/optimizer/{ident}/export", headers, raw)
    return status, json.loads(data)


@pytest.fixture
def exporter(monkeypatch):
    calls = []

    def run(argv, **_):
        calls.append(argv)
        flags = dict(zip(argv[2::2], argv[3::2]))
        assert Path(flags["--map"]).read_bytes() and Path(flags["--witness"]).read_bytes() == DATA
        Path(flags["--output"]).write_text(CSV)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(optimizer.subprocess, "run", run)
    return calls


def test_export_creates_a_simulator_raceline_from_a_verified_witness(app, tmp_path, exporter):
    ident = request(app, INPUT, status=202)["id"]
    out = tmp_path / optimizer.ROOT / ident / "output"
    out.mkdir()
    (out / FILE).write_bytes(DATA)
    sha = hashlib.sha256(DATA).hexdigest()
    (out / "run.jsonl").write_text(line(dict(ATTEMPT, verified=dict(PROOF, witness_sha=sha))))
    status, result = export_post(app, ident, dict(witness=FILE, witness_sha=sha))
    assert status == 200 and result["raceline"]["group"] == "candidates"
    assert result["raceline"]["name"] == f"Optimizer-{sha[:8]}"
    assert (tmp_path / "racelines/candidates" / f"optimizer-{sha[:8]}.csv").read_text() == CSV
    assert exporter[0][1] == str(optimizer.EXPORT) and "--direction" in exporter[0]
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha))[0] == 409
    assert len(exporter) == 2


def test_export_rejects_unverified_witnesses_missing_maps_and_failures(app, tmp_path, exporter, monkeypatch):
    folder = tmp_path / "cli"
    folder.mkdir()
    (folder / FILE).write_bytes(DATA)
    sha = hashlib.sha256(DATA).hexdigest()
    (folder / "run.jsonl").write_text(line(dict(ATTEMPT, verified=dict(PROOF, witness_sha=sha))))
    ident = "workspace:cli"
    assert export_post(app, ident, dict(witness=FILE, witness_sha="0" * 64, map_id="practice"))[0] == 409
    assert export_post(app, ident, dict(witness=FILE))[0] == 400
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha, map_id="practice", extra=1))[0] == 400
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha))[0] == 400
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha, map_id="nowhere"))[0] == 400
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha, map_id="practice", direction="up"))[0] == 400
    assert not exporter
    app.jobs.list.return_value = [dict(kind="trial", state="running")]
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha, map_id="practice"))[0] == 409
    app.jobs.list.return_value = []
    monkeypatch.setattr(optimizer.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stderr="Traceback\nValueError: witness is from a different declared map, route, or native plant\n"))
    status, result = export_post(app, ident, dict(witness=FILE, witness_sha=sha, map_id="practice"))
    assert status == 422 and "different declared map" in result["error"]["message"]
    assert not list((tmp_path / "racelines/candidates").glob("*.csv"))


def sector(i, base):
    return dict(sector=i, length_m=6.5, min_mm=base, p10_mm=base + 1, p25_mm=base + 2, median_mm=base + 3)


def profile(base):
    return dict(sectors=[sector(i, base + i) for i in range(4)], mean_sector_p10_mm=base + 2.5)


def test_clearance_by_sector_and_widest_witness_claims(app, tmp_path):
    folder = tmp_path / "cli"
    folder.mkdir()
    names = {key: f"practice-{key}-1.npz" for key in ("orbit", "profile")}
    for name in names.values():
        (folder / name).write_bytes(name.encode())
    proof = lambda key, extra, **more: dict(witness=names[key], lap_s=4.8, extra_mm=extra, clearance_profile=profile(extra),
                                            witness_sha=hashlib.sha256(names[key].encode()).hexdigest(), **more)
    (folder / "run.jsonl").write_text(
        line(dict(ATTEMPT, verified=proof("orbit", 1.)))
        + line(dict(event="verified_distributed_margin", sectors=[0, 1, 2, 3], **proof("profile", 2.)))
        + line(dict(event="verified_distributed_margin", sectors=[1, 2], **proof("orbit", 1.)))
        + line(dict(event="verified_distributed_margin", sectors=[7, "x", True], **proof("orbit", 1.)))
        + line(dict(event="complete", stop="user interrupted", paid_s=30, budget_s=70)))
    run = request(app, query="?run=workspace:cli")["current"]
    rows = {w["witness"]: w for w in run["witnesses"]}
    assert abs(run["logged_at"] - (folder / "run.jsonl").stat().st_mtime) < 1
    assert run["phase"] == "stopped" and all(w["verified"] for w in rows.values())
    assert rows[names["profile"]]["widest_sectors"] == [0, 3] and rows[names["orbit"]]["widest_sectors"] == [1, 2]
    assert rows[names["profile"]]["clearance"]["mean_p10_mm"] == 4.5
    assert rows[names["profile"]]["clearance"]["sectors"][2] == {k: v for k, v in sector(2, 4.).items() if k != "sector"}
    assert "clearance" not in run["candidates"][0]
    assert run["best"]["witness"] == names["profile"]


def test_unusable_clearance_profile_is_dropped_not_guessed(app, tmp_path):
    folder = tmp_path / "cli"
    folder.mkdir()
    (folder / FILE).write_bytes(DATA)
    broken = dict(profile(1.), sectors=profile(1.)["sectors"][:3])
    bad_value = dict(profile(1.))
    bad_value["sectors"] = [dict(s, p10_mm="wide") for s in bad_value["sectors"]]
    for index, clearance in enumerate((broken, bad_value, "none")):
        (folder / "run.jsonl").write_text(line(dict(ATTEMPT, verified=dict(PROOF, clearance_profile=clearance))))
        row = request(app, query="?run=workspace:cli")["current"]["witnesses"][0]
        assert row["verified"] and row["clearance"] is None, index
