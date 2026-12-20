"""Optimizer API with synthetic evidence and a recording job launcher."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apex_studio.optimizer import searches as optimizer
from apex_studio.core.jobs import JobManager
from apex_studio.maps.catalog import MapCatalog
from apex_studio.core.paths import ApiError, REPO, init_workspace
from apex_studio.core.server import register_all, Router
from apex_studio.tests.test_server import local_request
from raceline_optimizer.track.ros_map_io import read_ros_yaml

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
    assert args[2] == [sys.executable, *optimizer.SEARCH, "--map", str(folder / "map.yaml"), "--direction",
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


@pytest.mark.parametrize("problem", ["draft", "log", "vanished"])
def test_continue_skips_unreadable_optional_context(app, tmp_path, monkeypatch, problem):
    folder = tmp_path / "cli"
    pending = folder / "pending"
    pending.mkdir(parents=True)
    (folder / FILE).write_bytes(DATA)
    log = line(ATTEMPT).encode()
    if problem == "log":
        # Keep the verified witness event visible while overflowing the
        # whole-log copy limit with subsequent search events.
        event = line(dict(event="phase", reason="candidate retry")).encode()
        log += event * (optimizer.TEXT_LIMIT // len(event) + 1)
    (folder / "run.jsonl").write_bytes(log)
    (pending / "a-empty.pending.npz").touch()
    (pending / "b-large.pending.npz").write_bytes(b"x" * (optimizer.WITNESS_LIMIT + 1))
    (pending / "c-good.pending.npz").write_bytes(b"draft")

    seed = request(app)["seeds"][0]
    resume = {k: seed[k] for k in ("run", "witness", "witness_sha")}
    if problem == "vanished":
        original = app.optimizer.witness

        def witness_then_move(*args):
            data = original(*args)
            folder.rename(tmp_path / ".moved")
            return data

        monkeypatch.setattr(app.optimizer, "witness", witness_then_move)
    result = request(app, dict(INPUT, resume=resume), status=202)
    copy = tmp_path / optimizer.ROOT / result["id"] / "resume"
    assert (copy / "resume.npz").read_bytes() == DATA
    if problem == "draft":
        assert (copy / "run.jsonl").read_bytes() == log
    else:
        assert not (copy / "run.jsonl").exists()
    if problem == "vanished":
        assert not (copy / "pending").exists()
    else:
        assert {p.name: p.read_bytes() for p in (copy / "pending").iterdir()} == {"c-good.pending.npz": b"draft"}
    assert app.jobs.start.call_args.args[2][-2:] == ["--resume-witness", str(copy / "resume.npz")]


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


def test_competition_counterclockwise_search_exports_in_its_direction(app, tmp_path, exporter):
    for map_id, reversed_direction in (("competition", "clockwise"), ("practice", "counterclockwise"),
                                       ("icra", "counterclockwise")):
        assert request(app, dict(map_id=map_id, direction=reversed_direction), status=400)["error"]["code"] == "invalid_direction"
    app.jobs.start.assert_not_called()
    ident = request(app, dict(map_id="competition"), status=202)["id"]
    argv = app.jobs.start.call_args[0][2]
    assert argv[argv.index("--direction") + 1] == "counterclockwise"
    out = tmp_path / optimizer.ROOT / ident / "output"
    out.mkdir()
    (out / FILE).write_bytes(DATA)
    sha = hashlib.sha256(DATA).hexdigest()
    (out / "run.jsonl").write_text(line(dict(ATTEMPT, verified=dict(PROOF, witness_sha=sha))))
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha))[0] == 200
    assert exporter[0][exporter[0].index("--direction") + 1] == "counterclockwise"
    meta = tmp_path / optimizer.ROOT / ident / "studio.json"
    values = json.loads(meta.read_text())
    meta.write_text(json.dumps(dict(values, direction="clockwise")))
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha))[0] == 400
    assert len(exporter) == 1


@pytest.mark.parametrize("kind,active", [("optimizer", "trial"), ("trial", "optimizer")])
def test_job_admission_rechecks_conflict(tmp_path, monkeypatch, kind, active):
    jobs = JobManager(tmp_path)
    monkeypatch.setattr(jobs, "list", lambda: [dict(kind=active, state="queued")])
    with pytest.raises(ApiError, match="cannot run together"):
        jobs.start(kind, "test", ["unused"], tmp_path)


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
        flags = dict(zip(argv[3::2], argv[4::2]))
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
    assert exporter[0][1:3] == list(optimizer.EXPORT) and "--direction" in exporter[0]
    assert export_post(app, ident, dict(witness=FILE, witness_sha=sha))[0] == 409
    assert len(exporter) == 2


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
    proof = lambda key, extra, **more: dict(witness=names[key], lap_s=4.800000000000001 if key == "profile" else 4.8, extra_mm=extra, clearance_profile=profile(extra),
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


def test_sidecar_proof_and_handoff_are_shown_separately(app, tmp_path):
    folder = tmp_path / "cli"
    folder.mkdir()
    second = dict(PROOF, witness="parallel.npz", lap_s=4.790, extra_mm=2, paid_s=80.)
    for row in (PROOF, second):
        (folder / row["witness"]).write_bytes(DATA)
    log = folder / "run.jsonl"
    log.write_text(line(ATTEMPT) + line(dict(event="direct_attempt_start", target_ms=4731, stage="preparing")) +
                   line(dict(event="direct_sidecar_start", target_ms=4790)) +
                   line(dict(event="verified_direct_sidecar", **second)))
    def current():
        return request(app, query="?run=workspace:cli")["current"]
    evidence = current()
    assert evidence["initial"]["lap_s"] == 4.811 and evidence["best"]["lap_s"] == 4.790
    assert evidence["foreground"]["target_ms"] == 4731 and evidence["sidecar"]["active"]
    assert evidence["proof_updates"][0]["lap_s"] == 4.790 and evidence["promoted"] is None
    with log.open("a") as out:
        out.write(line(dict(event="direct_sidecar_promoted", **dict(second, lap_s=1))))
    assert current()["promoted"] is None
    with log.open("a") as out:
        out.write(line(dict(event="direct_sidecar_terminal", target_ms=4790)) +
                  line(dict(ATTEMPT, target_ms=4731, solver="sidecar handoff", verified=None)) +
                  line(dict(event="direct_sidecar_promoted", **second)))
    assert current()["promoted"]["lap_s"] == 4.790
    assert not current()["sidecar"]["active"] and current()["foreground"] is None
    (folder / second["witness"]).write_bytes(b"changed")
    evidence = current()
    assert evidence["promoted"] is None and not evidence["proof_updates"]
    assert evidence["best"]["lap_s"] == 4.811


def test_custom_direction_is_declared_and_pinned_to_map_bytes(app, tmp_path):
    import base64

    source = REPO / "f1tenth_planning/maps"
    image = base64.b64encode((source / "practice.pgm").read_bytes()).decode()
    metadata = (source / "practice.yaml").read_text().replace("-3.68", "-3.67")
    payload = dict(name="custom", image=image, yaml=metadata)
    assert app.optimizer.maps.import_map(payload)["map"]["optimizer_direction"] is None
    blocked = request(app, {"map_id": "workspace-custom"}, status=400)
    assert blocked["error"]["code"] == "unknown_direction"
    app.jobs.start.assert_not_called()
    registered = app.optimizer.maps.import_map(dict(payload, name="signed", official_direction="clockwise"))["map"]
    assert registered["optimizer_direction"] == "clockwise"
    result = request(app, {"map_id": registered["id"]}, status=202)
    assert result["job"]["state"] == "running"
    current = tmp_path / "maps/signed.yaml"
    current.write_text(current.read_text().replace("-3.67", "-3.66"))
    assert request(app, {"map_id": registered["id"]}, status=400)["error"]["code"] == "unknown_direction"


def test_long_run_keeps_first_and_late_sidecar_evidence(app, tmp_path, exporter):
    ident = request(app, INPUT, status=202)["id"]
    folder = tmp_path / optimizer.ROOT / ident / "output"
    folder.mkdir()
    second = dict(PROOF, witness="parallel.npz", lap_s=4.790, paid_s=800.)
    for row in (PROOF, second):
        (folder / row["witness"]).write_bytes(DATA)
    log = folder / "run.jsonl"
    log.write_text(line(ATTEMPT) + line(dict(event="direct_sidecar_promoted", **second)))
    assert request(app)["current"]["best"]["lap_s"] == 4.811
    with log.open("a") as out:
        out.write(line(dict(event="direct_attempt_progress", stage="projecting", target_ms=4791)) * 1100)
        out.write(line(dict(event="debug", pad="x" * 8192)) * 150)
        out.write(line(dict(event="verified_direct_sidecar", **second)).rstrip("\n"))
    run = request(app)["current"]
    assert run["promoted"] is None and run["best"]["lap_s"] == 4.811
    assert run["foreground"]["target_ms"] == 4791
    with log.open("a") as out:
        out.write("\n")
        out.write("x" * 80000 + "\n")  # skip an oversized record and retain framing
        out.write(line(dict(event="direct_sidecar_promoted", **second)))
    assert log.stat().st_size > 1024 ** 2
    run = request(app)["current"]
    assert not run["log_limited"]
    assert run["initial"]["lap_s"] == 4.811 and run["best"]["lap_s"] == 4.790
    assert run["promoted"]["witness"] == second["witness"] and len(run["proof_updates"]) == 1
    assert export_post(app, ident, {k: second[k] for k in ("witness", "witness_sha")})[0] == 200
    (folder / second["witness"]).write_bytes(b"changed")
    assert request(app)["current"]["promoted"] is None
    assert export_post(app, ident, {k: second[k] for k in ("witness", "witness_sha")})[0] == 409


def test_log_reader_catches_up_and_drops_stale_proof_after_rewrite(app, tmp_path, monkeypatch):
    from apex_studio.optimizer import evidence

    monkeypatch.setattr(evidence, "POLL_BYTES", 512)
    folder = tmp_path / "cli"
    folder.mkdir()
    (folder / FILE).write_bytes(DATA)
    log = folder / "run.jsonl"
    old = line(ATTEMPT)
    log.write_text(old + line(dict(event="debug", pad="x" * 600)) * 3 +
                   line(dict(event="phase", phase="portfolio")))
    state = lambda: request(app, query="?run=workspace:cli")["current"]
    assert state()["log_backlog"]
    states = [state() for _ in range(5)]
    assert not states[-1]["log_limited"] and states[-1]["note"]["phase"] == "portfolio"
    assert states[-1]["best"]["lap_s"] == 4.811
    with log.open("r+") as out:
        out.write(" " * (len(old) - 1) + "\n")
        out.seek(0, 2)
        out.write(line(dict(event="phase", phase="margin")))
    assert state()["best"] is None


def test_display_and_fresh_witness_share_index_horizon(app, tmp_path, monkeypatch):
    from apex_studio.optimizer import evidence

    monkeypatch.setattr(evidence, "INDEX_BYTES", 512)
    monkeypatch.setattr(evidence, "POLL_BYTES", 64)
    folder = tmp_path / "cli"
    folder.mkdir()
    second = dict(PROOF, witness="late.npz", lap_s=4.790)
    for row in (PROOF, second):
        (folder / row["witness"]).write_bytes(DATA)
    (folder / "run.jsonl").write_text(line(ATTEMPT) + line(dict(event="debug", pad="x" * 512))
                                     + line(dict(event="verified_speed", **second)))
    for _ in range(10):
        run = request(app, query="?run=workspace:cli")["current"]
    assert run["log_limited"] and not run["log_backlog"]
    assert run["best"]["witness"] == FILE
    assert app.optimizer.witness("workspace:cli", FILE, PROOF["witness_sha"]) == DATA
    with pytest.raises(ApiError, match="Witness unavailable"):
        app.optimizer.witness("workspace:cli", second["witness"], second["witness_sha"])
