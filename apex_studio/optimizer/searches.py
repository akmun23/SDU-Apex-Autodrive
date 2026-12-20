"""Workspace searches and immutable inputs for the optimizer CLI."""

from __future__ import annotations

import ctypes
from ctypes.util import find_library
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid

from raceline_optimizer.track.ros_map_io import MAX_PGM, MAX_YAML, decode_pgm, read_ros_yaml

from apex_studio.maps.catalog import decode_upload
from raceline_optimizer.track.direction import OFFICIAL_DIRECTIONS, map_identity
from apex_studio.optimizer.evidence import ACTIVE, OptimizerObserver, WITNESS, WITNESS_LIMIT, receipt, witness_line
from apex_studio.core.paths import ApiError, OPTIMIZER_DIR, REPO, TEXT_LIMIT, open_directory, read_bounded
from apex_studio.core.server import Response, Router

BASE = "/api/optimizer"
SEARCH = ("-m", "raceline_optimizer.search.literal_cold")
EXPORT = ("-m", "raceline_optimizer.export")
EXPORT_TIMEOUT_S = 300
ENV = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
ROOT = Path(OPTIMIZER_DIR)
MAX_WORKERS = 16  # raceline_optimizer.search.literal_cold --workers
DIRECTIONS = ("clockwise", "counterclockwise")
NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_. -]{0,126}")
PENDING = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,119}\.pending\.npz")
MAX_PENDING = 256


def _approved_direction(approved, requested=None):
    if approved not in DIRECTIONS:
        raise ApiError(400, "unknown_direction",
                       "No approved driving direction for this map. Confirm it when importing the map.")
    if requested is not None and requested != approved:
        raise ApiError(400, "invalid_direction", f"This map must be driven {approved}.")
    return approved


def preflight():
    if not shutil.which("g++"):
        raise ApiError(503, "compiler_missing", "Install g++ with C++17 support for the vehicle model.")
    try:
        library = find_library("geos_c")
        supported = library and hasattr(ctypes.CDLL(library), "GEOSPreparedDistance_r")
    except OSError:
        supported = False
    if not supported:
        raise ApiError(503, "geos_missing", "Install system libgeos_c with GEOSPreparedDistance_r.")
    hint = "Start Studio with raceline_optimizer/.venv and install raceline_optimizer/requirements.txt."
    if sys.prefix == sys.base_prefix:
        raise ApiError(503, "optimizer_environment", hint)
    # Probe the precise entry point and interpreter.
    try:
        result = subprocess.run([sys.executable, *SEARCH, "--help"], cwd=REPO, env={**os.environ, **ENV},
                                capture_output=True, timeout=10, text=True, errors="replace")
    except (OSError, subprocess.SubprocessError) as error:
        raise ApiError(503, "optimizer_import", f"Could not load the optimizer. {hint}") from error
    if result.returncode:
        reason = (result.stderr.strip() or "Optimizer import failed.").splitlines()[-1]
        raise ApiError(503, "optimizer_import", f"{reason} {hint}")


def _runs(workspace):
    """Studio bundles contain output/. CLI runs can also sit directly in either directory."""
    for parent, prefix in ((ROOT, ""), (Path("."), "workspace:")):
        with open_directory(workspace, str(parent), follow_links=False) as (fd, _):
            with os.scandir(fd) as entries:
                for entry in islice(entries, 1024):
                    if not NAME.fullmatch(entry.name) or not entry.is_dir(follow_symlinks=False):
                        continue
                    folder = parent / entry.name
                    try:
                        with open_directory(workspace, str(folder), follow_links=False) as (child, _):
                            with os.scandir(child) as files:
                                names = {f.name for f in islice(files, 512) if f.is_file(follow_symlinks=False)}
                        if parent == ROOT and "studio.json" in names:
                            output = folder / "output"
                        elif names & {"run.jsonl", "run-summary.json"} or any(
                                n.startswith("practice-orbit-") and WITNESS.fullmatch(n) for n in names):
                            output = folder
                        else:
                            continue
                        yield prefix + entry.name, folder, output, entry.stat(follow_symlinks=False).st_mtime
                    except (OSError, ApiError):
                        continue


def _write(parent, name, data):
    fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=parent)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class Optimizer:
    def __init__(self, workspace, maps, jobs):
        self.workspace, self.maps, self.jobs = workspace, maps, jobs
        self.observers = {}
        self.lock = threading.Lock()

    def state(self, selected):
        jobs = self.jobs.list()
        linked = {j["links"]["optimizer"]: j for j in jobs if j["kind"] == "optimizer"
                  and isinstance(j.get("links"), dict) and isinstance(j["links"].get("optimizer"), str)}
        runs, seeds, current = [], [], None
        with self.lock:
            observed = {}
            for ident, bundle, folder, _ in sorted(_runs(self.workspace), key=lambda r: r[3], reverse=True):
                observer = self.observers.get(folder) or OptimizerObserver(self.workspace, folder)
                observed[folder] = observer
                meta = receipt(self.workspace, bundle / "studio.json") if bundle != folder else {}
                snapshot = observer.snapshot(linked.get(ident), meta)
                runs.append(dict(id=ident, phase=snapshot["phase"], map_id=snapshot["map_id"],
                                 best=snapshot["best"], started=linked.get(ident, {}).get("started")))
                for row in snapshot["witnesses"]:
                    if row["verified"]:
                        seeds.append(dict(row, run=ident, map_id=snapshot["map_id"], direction=snapshot["direction"]))
                if ident == selected or (not selected and current is None):
                    current = dict(snapshot, id=ident)
            self.observers = observed
        if selected and current is None:
            raise ApiError(404, "search_missing", "Choose a listed search.")
        busy = any(j["kind"] == "trial" and j["state"] in ACTIVE for j in jobs)
        return dict(runs=runs, seeds=seeds, current=current, trial_active=busy)

    def witness(self, ident, name, sha=None):
        if not isinstance(name, str) or not WITNESS.fullmatch(name):
            raise ApiError(400, "invalid_witness", "Choose a listed NPZ file.")
        for key, _, folder, _ in _runs(self.workspace):
            if key != ident:
                continue
            if sha is not None:
                rows = OptimizerObserver(self.workspace, folder).snapshot(witness_name=name)["witnesses"]
                if not any(r["verified"] and r["witness"] == name and r["witness_sha"] == sha for r in rows):
                    break
            try:
                data = read_bounded(self.workspace, str(folder / name), WITNESS_LIMIT, follow_links=False)
            except (ApiError, OSError, ValueError):
                break
            if sha is None or hashlib.sha256(data).hexdigest() == sha:
                return data
            break
        raise ApiError(409, "witness_unavailable", "Witness unavailable or changed. Refresh the search.")

    def line(self, ident, name, sha):
        """A verified witness path in map metres with its speed, from the archive's knot states."""
        if not isinstance(sha, str) or not sha:
            raise ApiError(400, "invalid_witness", "Give the verified witness SHA-256.")
        try:
            return witness_line(self.witness(ident, name, sha))
        except ValueError as error:
            raise ApiError(422, "witness_unreadable", "This witness has no readable raceline.") from error

    def _write_input(self, folder, witness, log, drafts):
        """Private input directory: the witness beside the earlier search's log and drafts."""
        with open_directory(self.workspace, str(folder.parent), follow_links=False) as (parent, _):
            os.mkdir(folder.name, mode=0o700, dir_fd=parent)
        with open_directory(self.workspace, str(folder), follow_links=False) as (fd, _):
            _write(fd, "resume.npz", witness)
            if log:
                _write(fd, "run.jsonl", log)
            if drafts:
                os.mkdir("pending", mode=0o700, dir_fd=fd)
        if drafts:
            with open_directory(self.workspace, str(folder / "pending"), follow_links=False) as (fd, _):
                for name, data in drafts.items():
                    _write(fd, name, data)

    def _frozen_map(self, ident):
        """The catalog map as canonical `map.pgm` and `map.yaml` bytes, which define replay identity."""
        try:
            item, image, yaml = self.maps.optimizer_input(ident)
            _, image = decode_pgm(image)
            config = dict(read_ros_yaml(yaml), image="map.pgm")
            yaml = (json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        except ValueError as error:
            raise ApiError(400, "invalid_map", str(error)) from error
        return item, image, yaml

    def export(self, ident, body):
        """Replay a verified witness afresh and add its controller raceline to the workspace candidates."""
        if (not isinstance(body, dict) or not {"witness", "witness_sha"} <= set(body) <= {"witness", "witness_sha", "map_id", "direction"}
                or not all(isinstance(v, str) for v in body.values()) or body.get("direction", "clockwise") not in DIRECTIONS):
            raise ApiError(400, "invalid_export", "Choose a verified witness.")
        if any(j["kind"] == "trial" and j["state"] in ACTIVE for j in self.jobs.list()):
            raise ApiError(409, "resource_busy", "Wait for the Unity trial to finish or stop it from Jobs.")
        data = self.witness(ident, body["witness"], body["witness_sha"])
        bundle, folder = next((path, out) for key, path, out, _ in _runs(self.workspace) if key == ident)
        preflight()
        cache = self.workspace / ROOT / ".native-cache"
        cache.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            (work / "witness.npz").write_bytes(data)
            if bundle == folder:  # a command-line search carries no map or direction: use the ones chosen
                if not isinstance(body.get("map_id"), str):
                    raise ApiError(400, "invalid_map", "Choose the map this witness was searched on.")
                item, image, yaml = self._frozen_map(body["map_id"])
                direction = _approved_direction(item["optimizer_direction"], body.get("direction"))
            else:
                try:
                    image, yaml, meta = (read_bounded(self.workspace, str(bundle / name), limit, follow_links=False)
                                         for name, limit in (("map.pgm", MAX_PGM), ("map.yaml", MAX_YAML),
                                                             ("studio.json", TEXT_LIMIT)))
                    meta = json.loads(meta)
                    if not isinstance(meta, dict) or meta.get("direction") not in DIRECTIONS:
                        raise ValueError("Invalid frozen driving direction.")
                    digest = map_identity(decode_pgm(image)[1], read_ros_yaml(yaml))
                    approved = OFFICIAL_DIRECTIONS.get(digest)
                    if approved is None and meta.get("map_sha256") == digest and meta.get("approved_direction") == "clockwise":
                        approved = "clockwise"
                    requested = meta["direction"]
                except (ApiError, OSError, ValueError, KeyError, TypeError) as error:
                    raise ApiError(409, "map_missing", "The frozen map of this search is unavailable.") from error
                direction = _approved_direction(approved, requested)
                _approved_direction(approved, body.get("direction"))
            (work / "map.pgm").write_bytes(image)
            (work / "map.yaml").write_bytes(yaml)
            try:
                result = subprocess.run(
                    [sys.executable, *EXPORT, "--map", str(work / "map.yaml"), "--direction", direction,
                     "--witness", str(work / "witness.npz"), "--native-cache", str(cache), "--output", str(work / "line.csv")],
                    cwd=REPO, env={**os.environ, **ENV}, capture_output=True, text=True, errors="replace",
                    timeout=EXPORT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                raise ApiError(504, "export_timeout", "The replay took too long. Try again.") from None
            if result.returncode:
                reason = (result.stderr.strip() or "Export failed.").splitlines()[-1]
                raise ApiError(422, "export_failed", reason)
            csv = (work / "line.csv").read_text()
        name = f'optimizer-{body["witness_sha"][:8]}'
        return self.maps.import_raceline(dict(name=name, kind="candidates", csv=csv))

    def _history(self, ident):
        """Copy available scheduling hints; the staged witness is re-proved independently."""
        folder = next((out for key, _, out, _ in _runs(self.workspace) if key == ident), None)
        if folder is None:
            return None, {}
        try:
            log = read_bounded(self.workspace, str(folder / "run.jsonl"), TEXT_LIMIT, follow_links=False)
        except (ApiError, OSError, ValueError):
            log = None
        drafts = {}
        try:
            with open_directory(self.workspace, str(folder / "pending"), follow_links=False) as (fd, _):
                with os.scandir(fd) as entries:
                    names = [e.name for e in islice(entries, MAX_PENDING) if PENDING.fullmatch(e.name)
                             and e.is_file(follow_symlinks=False)]
        except (ApiError, OSError):
            names = []
        for name in names:
            try:
                drafts[name] = read_bounded(self.workspace, str(folder / "pending" / name), WITNESS_LIMIT,
                                            follow_links=False)
            except (ApiError, OSError, ValueError):
                continue
        return log, drafts

    def start(self, body):
        budget, direction, ident = body.get("budget_s", 600), body.get("direction"), body.get("map_id")
        workers = body.get("workers", 1)
        if (set(body) - {"map_id", "direction", "budget_s", "workers", "resume", "upload"}
                or not isinstance(ident, str)
                or ("direction" in body and direction not in DIRECTIONS) or type(budget) not in (int, float) or not math.isfinite(budget) or budget < 1
                or type(workers) is not int or not 1 <= workers <= MAX_WORKERS):
            raise ApiError(400, "invalid_search", f"Choose a map, a budget of at least 1 second "
                                                  f"and 1–{MAX_WORKERS} workers.")
        item, image, yaml = self._frozen_map(ident)
        direction = _approved_direction(item["optimizer_direction"], direction)
        if any(j["kind"] == "trial" and j["state"] in ACTIVE for j in self.jobs.list()):
            raise ApiError(409, "resource_busy", "Wait for the Unity trial to finish or stop it from Jobs.")
        resume, upload = body.get("resume"), body.get("upload")
        seed = source = None
        log, drafts = None, {}
        if upload is not None:
            if (resume is not None or not isinstance(upload, dict) or set(upload) != {"name", "data"}
                    or not isinstance(upload["name"], str) or not NAME.fullmatch(upload["name"])
                    or not upload["name"].lower().endswith(".npz")):
                raise ApiError(400, "invalid_upload", "Choose a single .npz witness file.")
            seed = decode_upload(upload["data"], "NPZ witness", WITNESS_LIMIT)
            source = upload["name"]
        elif resume is not None:
            if (not isinstance(resume, dict) or set(resume) != {"run", "witness", "witness_sha"}
                    or not all(isinstance(v, str) for v in resume.values())):
                raise ApiError(400, "invalid_resume", "Choose a verified witness.")
            seed = self.witness(resume["run"], resume["witness"], resume["witness_sha"])
            source = f'{resume["run"]}/{resume["witness"]}'
            log, drafts = self._history(resume["run"])
        preflight()
        search = uuid.uuid4().hex
        folder = ROOT / search
        path = self.workspace / folder
        meta = dict(map_id=ident, map_sha256=hashlib.sha256(image + b"\0" + yaml).hexdigest(),
                    direction=direction, approved_direction=direction, budget_s=budget, workers=workers, resume_source=source,
                    resume_sha256=hashlib.sha256(seed).hexdigest() if seed else None)
        with open_directory(self.workspace, str(ROOT), follow_links=False) as (parent, _):
            os.mkdir(search, mode=0o700, dir_fd=parent)
        with open_directory(self.workspace, str(folder), follow_links=False) as (fd, _):
            _write(fd, "map.pgm", image)
            _write(fd, "map.yaml", yaml)
            _write(fd, "studio.json", json.dumps(meta).encode())
        if seed:
            self._write_input(folder / "resume", seed, log, drafts)
        argv = [sys.executable, *SEARCH, "--map", str(path / "map.yaml"), "--direction", direction,
                "--output-dir", str(path / "output"), "--budget-s", str(budget), "--workers", str(workers)]
        if seed:
            argv.extend(["--resume-witness", str(path / "resume" / "resume.npz")])
        job = self.jobs.start("optimizer", f'Optimizer · {item["name"]}', argv, REPO,
                              env=ENV, links={"optimizer": search})
        return dict(id=search, job=job)


def _download(app, req):
    name = req.params["name"]
    data = app.optimizer.witness(req.params["id"], name)
    return Response(data, "application/octet-stream", headers={"Content-Disposition": f'attachment; filename="{name}"'})


def register(router: Router):
    router.add("GET", BASE, lambda app, req: app.optimizer.state(req.query.get("run")))
    router.add("POST", BASE + "/start", lambda app, req: Response.json(app.optimizer.start(req.body), 202),
               body_limit=WITNESS_LIMIT * 4 // 3 + 4096)
    router.add("GET", BASE + "/<id>/witness/<name>", _download)
    router.add("POST", BASE + "/<id>/export", lambda app, req: app.optimizer.export(req.params["id"], req.body))
    router.add("GET", BASE + "/<id>/line/<name>", lambda app, req: app.optimizer.line(
        req.params["id"], req.params["name"], req.query.get("sha")))
