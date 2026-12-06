"""Explicit, revision-checked control of the detached offline optimizer."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from importlib.util import find_spec
from itertools import islice
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import threading
import time
from typing import Callable
import uuid

from raceline_optimizer.optimizer_export import export_digest
from raceline_optimizer.optimizer_input_catalog import INPUT_SOURCE_FILES, MAX_INPUT_SEED, InputCampaignCatalog

from ..maps import MapCatalog, MAX_CSV, PALETTES, raceline_id
from ..optimizer_view import CampaignView, INPUT_DIRECTIONS, ROUTE_ID, SESSION_ACTIONS, public_inputs, public_route_preview
from ..paths import ApiError, REPO, open_directory, open_file, read_bounded
from ..server import Request, Response, Router, StudioServer

BASE = "/api/optimizer"
ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
HEX_ID = re.compile(r"[a-f0-9]{32}")
EXPORT_ID = re.compile(r"[a-f0-9]{16}")
REJECTED = {
    "preview": "No usable preview. Check that the P5 PGM and metric ROS YAML describe a closed driveable circuit.",
    "prepare": "Inputs did not match the previewed route, map settings or NPZ command-witness format.",
    "action": "Invalid optimizer action.",
    "open": "Choose a private catalog directory inside the Studio workspace.",
}
CONFLICT = "The run changed or this action is no longer available. Refresh its status."
UNAVAILABLE = "Local optimizer service unavailable. No action was confirmed."


@dataclass(frozen=True)
class Observation:
    status: dict
    view: CampaignView | None = None
    checkpoint: dict | None = None
    snapshot: dict | None = None
    exports: tuple[dict, ...] = ()
    track: dict | None = None


class Optimizer:
    def __init__(self, workspace: Path, maps: MapCatalog):
        self.workspace = workspace
        self.maps = maps
        self.catalog_dir = workspace / "optimizer-v3"
        self.catalog: InputCampaignCatalog | None = None
        self.preview_inputs: tuple[bytes, bytes, set[str]] | None = None
        self.observed: Observation | None = None
        self.status: dict | None = None
        self.last_observed = 0.
        self.read_error = False
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-optimizer")
        self.admission = threading.Lock()
        self.pending: Future | None = None
        self.mutation: Future | None = None
        self.operations: deque[tuple[str, Future]] = deque(maxlen=32)

    @staticmethod
    def capability() -> dict:
        return dict(python=sys.executable, casadi=find_spec("casadi") is not None,
                    native_kernel=bool(shutil.which("g++")) and all((REPO / name).is_file() for name in INPUT_SOURCE_FILES))

    def close(self) -> None:
        self.worker.shutdown(wait=False)

    def state(self) -> dict:
        self.refresh()
        if self.read_error:
            raise ApiError(503, "optimizer_unavailable", "Input campaign status is temporarily unavailable.")
        return dict(opened=self.catalog is not None, capable=self.capability(),
                    catalog_dir=str(self.catalog_dir), status=self.status)

    def refresh(self) -> None:
        with self.admission:
            if (self.catalog is not None and time.monotonic() - self.last_observed >= 1
                    and (self.pending is None or self.pending.done())):
                self.pending = self.worker.submit(self.observe)

    def observe(self) -> None:
        catalog = self.catalog
        if catalog is None:
            return
        try:
            raw, work = catalog.observation()
            status = public_inputs(raw)
            observed = Observation(raw)
            if work and raw.get("direction") and raw.get("selected_route_id") and raw["stage"] != "evidence_changed":
                prior = self.observed
                view = prior.view if prior and prior.view and prior.view.work == work else CampaignView(self.workspace, work)
                checkpoint = view.checkpoint()
                rows, best, report = view.exports(checkpoint) if status["best_lap_s"] is not None else ([], None, None)
                snapshot = view.snapshot(status, checkpoint, rows, best, report)
                for row in rows:
                    rel = self.candidate_path(row)
                    path = self.workspace / rel
                    try:
                        if export_digest(path, MAX_CSV) == row["sha256"]:
                            row["raceline_id"] = raceline_id("workspace", rel.as_posix())
                    except (OSError, ValueError):
                        pass
                try:
                    track = view.track(best, checkpoint, raw)
                except (ApiError, OSError, ValueError):
                    track = view.track(None, checkpoint, raw)
                observed = Observation(raw, view, checkpoint, snapshot, tuple(rows), track)
            self.observed, self.status = observed, status
            self.read_error = False
        except (ApiError, OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError, ImportError):
            self.observed = None
            self.read_error = True
        finally:
            self.last_observed = time.monotonic()

    def observation(self) -> Observation | None:
        self.refresh()
        if self.read_error:
            raise ApiError(503, "optimizer_unavailable", "Optimizer observations are temporarily unavailable.")
        return self.observed

    def begin(self, name: str, action: Callable[[], dict]) -> str:
        with self.admission:
            if self.mutation is not None and not self.mutation.done():
                raise ApiError(409, "optimizer_busy", "Another change is in progress.")
            ident = uuid.uuid4().hex
            self.pending = self.mutation = self.worker.submit(self.execute, name, action)
            self.operations.append((ident, self.pending))
            return ident

    def execute(self, name: str, action: Callable[[], dict]) -> dict:
        try:
            return action()
        except ApiError:
            raise
        except ImportError as error:
            raise ApiError(503, "optimizer_environment", "Start Studio with raceline_optimizer/.venv.") from error
        except RuntimeError as error:
            raise ApiError(409, "optimizer_conflict", CONFLICT) from error
        except (ValueError, TypeError) as error:
            raise ApiError(400, "optimizer_input", REJECTED.get(name, "The selected optimizer input was rejected.")) from error
        except Exception as error:
            raise ApiError(503, "optimizer_unavailable", UNAVAILABLE) from error

    def operation(self, ident: str) -> Response:
        with self.admission:
            task = next((task for key, task in self.operations if key == ident), None)
        if task is None:
            raise ApiError(404, "operation_not_found", "Optimizer operation does not exist.")
        return Response.json(task.result()) if task.done() else Response.json({"operation": ident}, 202)

    def require_catalog(self) -> InputCampaignCatalog:
        if self.catalog is None:
            raise ApiError(400, "optimizer_closed", "Open an optimizer catalog first.")
        return self.catalog

    def open(self, body: dict) -> dict:
        if set(body) - {"state_dir"}:
            raise ValueError
        path = self.workspace / "optimizer-v3"
        if "state_dir" in body:
            raw = body["state_dir"]
            if not isinstance(raw, str) or not raw or len(raw) > 1024 or "\0" in raw:
                raise ValueError
            path = self.workspace / raw
            if (path == self.workspace or not path.is_relative_to(self.workspace)
                    or path.resolve() != path or not path.is_dir()):
                raise ValueError
        catalog = InputCampaignCatalog(path)
        status = public_inputs(catalog.status())
        self.catalog_dir, self.catalog, self.status = path, catalog, status
        self.preview_inputs = None
        self.observed = None
        self.observe()
        return dict(opened=True, capable=self.capability(), catalog_dir=str(path), status=status)

    def preview(self, body: dict) -> dict:
        catalog = self.require_catalog()
        ident = body.get("map_id")
        if set(body) != {"map_id"} or not isinstance(ident, str) or not ID.fullmatch(ident):
            raise ValueError
        item, pgm, yaml = self.maps.optimizer_input(ident)
        try:
            routes = public_route_preview(catalog.preview_for_create(pgm, yaml))
        except ValueError as error:
            raise ApiError(400, "optimizer_input", f"The optimizer cannot use this map: {error}") from error
        if not routes["routes"]:
            raise ValueError
        self.preview_inputs = (pgm, yaml, {route["id"] for route in routes["routes"]})
        return dict(routes, map=item)

    def revision(self, body: dict) -> str | None:
        revision = body.get("expected_revision")
        if ("expected_revision" not in body or
                (revision is not None and (not isinstance(revision, str) or not HEX_ID.fullmatch(revision)))):
            raise ApiError(400, "invalid_revision", "Refresh the selected run before making changes.")
        return revision

    def seeds(self) -> dict:
        paths = deque([self.workspace / "racelines"])
        rows = []
        budget = 1024
        while paths and budget:
            folder = paths.popleft()
            if folder.is_symlink() or not folder.is_dir():
                continue
            for file in islice(folder.iterdir(), budget):
                budget -= 1
                if file.is_symlink() or file.name.startswith("."):
                    continue
                if file.is_dir():
                    paths.append(file)
                elif file.suffix.lower() == ".npz":
                    rel = file.relative_to(self.workspace).as_posix()
                    try:
                        with open_file(self.workspace, rel) as (_, info):
                            if 0 < info.st_size <= MAX_INPUT_SEED:
                                rows.append(dict(id=hashlib.sha256(rel.encode()).hexdigest()[:32], path=rel))
                    except ApiError:
                        continue
        return dict(seeds=sorted(rows, key=lambda row: row["path"]))

    def prepare(self, body: dict) -> dict:
        catalog = self.require_catalog()
        revision = self.revision(body)
        route, direction = body.get("route_id"), body.get("direction")
        if (set(body) - {"route_id", "direction", "seed_id", "expected_revision"}
                or not isinstance(route, str) or not ROUTE_ID.fullmatch(route) or direction not in INPUT_DIRECTIONS):
            raise ApiError(400, "invalid_route", "Select a previewed closed route and its racing direction first.")
        if self.preview_inputs is None or route not in self.preview_inputs[2]:
            raise ValueError
        seed = None
        ident = body.get("seed_id")
        if ident is not None:
            if not isinstance(ident, str) or not HEX_ID.fullmatch(ident):
                raise ValueError
            match = next((row for row in self.seeds()["seeds"] if row["id"] == ident), None)
            if match is None:
                raise ValueError
            seed = read_bounded(self.workspace, match["path"], MAX_INPUT_SEED)
        result = public_inputs(catalog.create(*self.preview_inputs[:2], seed, expected_revision=revision,
                                              route_id=route, direction=direction))
        self.status, self.observed = result, None
        self.observe()
        return result

    def action(self, body: dict) -> dict:
        catalog = self.require_catalog()
        revision = self.revision(body)
        name = body.get("name")
        if set(body) != {"name", "expected_revision"} or name not in SESSION_ACTIONS:
            raise ApiError(400, "invalid_action", "Expected a single permitted action.")
        if name in ("start", "resume"):
            capability = self.capability()
            if not capability["casadi"] or not capability["native_kernel"]:
                raise ApiError(503, "optimizer_capability", "Start Studio with raceline_optimizer/.venv and make g++ available.")
        result = public_inputs(catalog.action(name, expected_revision=revision))
        self.status, self.observed = result, None
        self.observe()
        return result

    def track(self, ident: str | None) -> dict:
        observed = self.observation()
        if ident is None:
            return observed.track if observed and observed.track else {"map": None, "layers": []}
        if observed is None or observed.view is None or not any(row["id"] == ident for row in observed.exports):
            raise ApiError(404, "export_not_found", "Verified export is unavailable.")
        try:
            return observed.view.track(ident, observed.checkpoint or {}, observed.status)
        except (ApiError, OSError, ValueError, TypeError, KeyError) as error:
            raise ApiError(404, "export_not_found", "Verified export is unavailable.") from error

    def export_bytes(self, ident: str) -> tuple[dict, bytes]:
        observed = self.observed
        if (not EXPORT_ID.fullmatch(ident) or observed is None or observed.view is None
                or not any(row["id"] == ident for row in observed.exports)):
            raise ApiError(404, "export_not_found", "Verified export is unavailable.")
        view = observed.view
        try:
            row, _, path = view.export(ident, observed.checkpoint or {})
            data = read_bounded(self.workspace, path.relative_to(self.workspace).as_posix(), MAX_CSV)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError
        except (ApiError, OSError, ValueError, TypeError, KeyError) as error:
            raise ApiError(404, "export_not_found", "Verified export is unavailable.") from error
        return row, data

    @staticmethod
    def candidate_path(row: dict) -> Path:
        return Path("racelines/candidates") / f"optimizer-{row['id']}-{row['sha256'][:16]}.csv"

    def promote(self, ident: str, body: dict) -> dict:
        if body != {"as": "candidate"}:
            raise ApiError(400, "invalid_destination", "Copy only to workspace candidates.")
        self.observe()
        row, data = self.export_bytes(ident)
        path = self.candidate_path(row)
        folder, filename, rel = path.parent.as_posix(), path.name, path.as_posix()
        with open_directory(self.workspace, folder) as (parent, resolved):
            if resolved != self.workspace / folder:
                raise ApiError(403, "invalid_destination", "Choose the workspace candidates directory.")
            temporary = f".optimizer-{uuid.uuid4().hex}.tmp"
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                try:
                    os.link(temporary, filename, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                except FileExistsError:
                    if not stat.S_ISREG(os.stat(filename, dir_fd=parent, follow_symlinks=False).st_mode):
                        raise ApiError(409, "candidate_exists", "A different file occupies this candidate name.")
                    existing = os.open(filename, os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                    with os.fdopen(existing, "rb") as stream:
                        info = os.fstat(stream.fileno())
                        if not stat.S_ISREG(info.st_mode) or info.st_size != len(data) or stream.read(len(data) + 1) != data:
                            raise ApiError(409, "candidate_exists", "A different file occupies this candidate name.")
                os.fsync(parent)
            finally:
                os.unlink(temporary, dir_fd=parent)
        return dict(id=raceline_id("workspace", rel), path=rel, sha256=row["sha256"])


def _change(app: StudioServer, req: Request, name: str) -> Response:
    control = app.optimizer
    operation = control.begin(name, lambda: getattr(control, name)(req.body))
    return Response.json(dict(operation=operation), 202)


def _snapshot(app: StudioServer, _: Request) -> dict:
    observation = app.optimizer.observation()
    return observation.snapshot if observation and observation.snapshot else {}


def _exports(app: StudioServer, _: Request) -> dict:
    observation = app.optimizer.observation()
    return dict(revision=observation.status["id"] if observation else None,
                exports=list(observation.exports) if observation else [])


def _map(app: StudioServer, req: Request) -> Response:
    observation = app.optimizer.observation()
    theme = req.query.get("theme", "dark")
    if theme not in PALETTES:
        raise ApiError(400, "invalid_theme", "Choose dark or light.")
    if not observation or not observation.view or observation.status["id"] != req.params["revision"]:
        raise ApiError(404, "map_not_found", "Prepared map is unavailable.")
    try:
        _, data = observation.view.map_payload(theme)
    except (ApiError, OSError, ValueError) as error:
        raise ApiError(404, "map_not_found", "Prepared map is unavailable.") from error
    return Response(data, "image/png")


def _download(app: StudioServer, req: Request) -> Response:
    ident = req.params["id"]
    _, data = app.optimizer.export_bytes(ident)
    return Response(data, "text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="optimizer-{ident}.csv"'})


def _promote(app: StudioServer, req: Request) -> Response:
    control = app.optimizer
    operation = control.begin("promote", lambda: control.promote(req.params["id"], req.body))
    return Response.json(dict(operation=operation), 202)


def register(router: Router) -> None:
    router.add("GET", BASE + "/state", lambda app, _: app.optimizer.state())
    router.add("GET", BASE + "/operations/<id>", lambda app, req: app.optimizer.operation(req.params["id"]))
    for name in ("open", "preview", "prepare", "action"):
        router.add("POST", BASE + "/" + name, lambda app, req, name=name: _change(app, req, name))
    router.add("GET", BASE + "/seeds", lambda app, _: app.optimizer.seeds())
    router.add("GET", BASE + "/snapshot", _snapshot)
    router.add("GET", BASE + "/track", lambda app, req: app.optimizer.track(req.query.get("export")))
    router.add("GET", BASE + "/map/<revision>/image", _map)
    router.add("GET", BASE + "/exports", _exports)
    router.add("GET", BASE + "/exports/<id>/download", _download)
    router.add("POST", BASE + "/exports/<id>/promote", _promote)
