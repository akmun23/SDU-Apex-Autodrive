"""Mapping runs: pre-flight, launch, live state and import of the map they build."""

from __future__ import annotations

import base64
from collections.abc import Iterable
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from apex_studio.maps.catalog import IMPORT_NAME
from apex_studio.core.paths import ApiError, TEXT_LIMIT, open_file, read_bounded
from apex_studio.core.server import Request, Response, Router, StudioServer
from apex_studio.core.system import check
from apex_studio.sim.trials import FINISHED, MIN_FREE_BYTES, RUN_ID, elapsed_seconds, tail_text, trial_lock_free, simulator_state

TRACKS = {
    "iros": {"label": "IROS 2026", "image": "simulator_iros"},
    "icra": {"label": "ICRA 2026", "image": "simulator_icra"},
}
SCRIPT = "simulation/mapping/run_unity_mapping.sh"
TIDY = "f1tenth_planning/map_tools/clean_ros_occupancy_map.py"
FIELDS = {"track", "run_id"}
MAP_PREFIX = "/mapping/map"
TIDY_TIMEOUT_S = 60
RESULTS = {"completed_laps": "The lap is complete.", "collision": "The car collided with a wall.",
           "timeout": "The run exceeded its time limit.", "stalled": "The car stopped moving.",
           "simulator_exited": "Unity exited before mapping finished. See the simulator log.",
           "interrupted": "The run was interrupted."}


def _json(directory: Path, name: str) -> dict[str, Any]:
    try:
        with open_file(directory, name) as (stream, info):
            value = json.loads(stream.read(min(info.st_size, TEXT_LIMIT)))
    except (ApiError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


class Mapping:
    """One simulator mapping run at a time, driven by simulation/mapping/run_unity_mapping.sh as a Studio job."""

    def __init__(self, app: Any):
        self.app = app
        self.root: Path = app.repository.root
        self.directory: Path = app.workspace / "mapping"

    def options(self) -> dict[str, Any]:
        preflight = self._preflights(TRACKS)
        return {"tracks": [{"id": ident, "label": meta["label"], "preflight": preflight[ident]}
                           for ident, meta in TRACKS.items()]}

    def preflight(self, track: str) -> dict[str, Any]:
        if track not in TRACKS:
            raise ApiError(400, "invalid_track", "Choose a listed track.")
        return self._preflights((track,))[track]

    def _preflights(self, tracks: Iterable[str]) -> dict[str, dict[str, Any]]:
        inherited, running, active = simulator_state(self.app)
        busy = active & {"trial", "analysis-docker", "mapping", "optimizer"}
        idle = trial_lock_free() and not busy
        free = shutil.disk_usage(self.directory).free
        shared = [
            check("trial_lock", "Simulator is free", idle,
                   "The simulator is free" if idle else "A trial, mapping run or optimizer job is running",
                   "Wait for the running job to finish or stop it from Jobs.", fail=True),
            check("containers", "No leftover containers", not running,
                   ", ".join(running[:3]) if running else "None found",
                   "Stop the listed containers with `docker rm -f` before mapping.", fail=True),
            check("disk", "Free disk space", free >= MIN_FREE_BYTES, f"{free / (1 << 30):.1f} GiB free",
                   "Free at least 5 GiB before recording a mapping run.", fail=True),
        ]

        results = {}
        for track in tracks:
            checks = [inherited("docker"), inherited(TRACKS[track]["image"]), *shared]
            results[track] = {"ok": all(item["status"] == "ok" for item in checks), "checks": checks}
        return results

    def start(self, body: dict[str, Any]) -> dict[str, Any]:
        if unknown := set(body) - FIELDS:
            raise ApiError(400, "unknown_field", f"Unknown field: {sorted(unknown)[0]}.")
        track = body.get("track")
        if not isinstance(track, str) or track not in TRACKS:
            raise ApiError(400, "invalid_track", "Choose a listed track.")
        run_id = body.get("run_id") or f"{track}-{datetime.now():%Y%m%d-%H%M%S}"
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ApiError(400, "invalid_run_id", "Run name must be 1-64 letters, digits, hyphens or underscores.")
        output = self.directory / run_id
        if output.exists() or output.is_symlink():
            raise ApiError(409, "run_exists", "A mapping run with this name already exists.")
        failed = next((c for c in self.preflight(track)["checks"] if c["status"] != "ok"), None)
        if failed:
            raise ApiError(409, "preflight_failed", f"{failed['label']}: {failed['detail']}")
        # The grid always lands in the run folder; adding it to Maps & lines is a separate, explicit step.
        env = {"SDU_APEX_MAPPING_OUTPUT": str(output), "SDU_APEX_MAPPING_MAP_PREFIX": MAP_PREFIX}
        job = self.app.jobs.start("mapping", f"Mapping {run_id}", [str(self.root / SCRIPT), track], self.root, env=env,
                                  links={"run_id": run_id, "track": track}, summary=f"{SCRIPT} {track}")
        return {"job": job, "run_id": run_id}

    def live(self) -> dict[str, Any]:
        job = next((item for item in self.app.jobs.list() if item["kind"] == "mapping"), None)
        run_id = (job or {}).get("links", {}).get("run_id", "")
        if job is None or not RUN_ID.fullmatch(run_id):
            return {"active": False, "job_id": None}
        run_dir = self.directory / run_id
        status, report = _json(run_dir, "status.json"), _json(run_dir, "report.json")
        finished = job["state"] in FINISHED
        result = report.get("result") or ("failed" if finished else "running")
        progress = {key: (report or status).get(key) for key in
                    ("elapsed_s", "distance_m", "speed_mps", "collisions", "lap_count", "map_size")}
        has_map = report.get("result") == "completed_laps" and all((run_dir / name).is_file() for name in ("map.pgm", "map.yaml"))
        if not finished:
            stage = "mapping" if status else "starting"
        else:
            stage = "done" if has_map else "failed"
        text = RESULTS.get(result, "")
        if finished and not report:
            text = "The run ended before it reported a result. See the log."
        return {
            "active": not finished, "job_id": job["id"], "run_id": run_id, "track": job["links"].get("track"),
            "stage": stage, "result": result, "text": text, "progress": progress, "map_ready": has_map,
            "elapsed_s": elapsed_seconds(job["started"], job["ended"]), "exit_code": job["exit_code"],
            "imported": self._imported(run_dir),
            "tails": {name: tail_text(run_dir, f"{name}.log") for name in ("runtime", "simulator")}
            | {"runner": tail_text(self.app.jobs.directory, f"{job['id']}.log")},
        }

    @staticmethod
    def _imported(run_dir: Path) -> str | None:
        name = _json(run_dir, "imported.json").get("name")
        return name if isinstance(name, str) else None

    def import_map(self, body: dict[str, Any]) -> dict[str, Any]:
        """Tidy a finished run's grid and add it to Maps & lines under the chosen name."""
        if unknown := set(body) - {"run_id", "name", "official_direction"}:
            raise ApiError(400, "unknown_field", f"Unknown field: {sorted(unknown)[0]}.")
        run_id, name = body.get("run_id"), body.get("name")
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ApiError(400, "invalid_run_id", "Choose a finished mapping run.")
        if not isinstance(name, str) or not IMPORT_NAME.fullmatch(name):
            raise ApiError(400, "invalid_name", "Use 1 to 48 letters, digits, dashes or underscores, starting with a letter or digit.")
        run_dir = self.directory / run_id
        if _json(run_dir, "report.json").get("result") != "completed_laps" or not (run_dir / "map.yaml").is_file():
            raise ApiError(409, "map_unavailable", "This run did not finish a lap, so it has no map to add.")
        # A failed cleaner must not leave output that a retry could mistake for a complete map.
        with TemporaryDirectory(prefix="apex-map-import-") as work:
            tidy = Path(work) / "tidy"
            try:
                result = subprocess.run([sys.executable, str(self.root / TIDY), "--map", str(run_dir / "map.yaml"),
                                         "--output-dir", str(tidy)], capture_output=True, text=True,
                                        timeout=TIDY_TIMEOUT_S, check=False)
            except subprocess.TimeoutExpired as exc:
                raise ApiError(504, "tidy_timeout", "Map cleanup timed out. Try importing the map again.") from exc
            if result.returncode:
                raise ApiError(400, "tidy_failed", (result.stderr.strip().splitlines() or ["The map could not be tidied."])[-1])
            image = read_bounded(tidy, "map.pgm", 4 << 20)
            metadata = read_bounded(tidy, "map.yaml", 4096).decode()
            report = _json(tidy, "report.json")
        imported = {"name": name, "image": base64.b64encode(image).decode(), "yaml": metadata}
        if "official_direction" in body:
            imported["official_direction"] = body["official_direction"]
        added = self.app.maps.import_map(imported)
        (run_dir / "imported.json").write_text(json.dumps({"name": name}) + "\n")
        return {**added, "report": report}


def _options(app: StudioServer, req: Request) -> dict:
    if req.query.get("refresh") == "1":
        app.system.refresh()
    return app.mapping.options()


def register(router: Router) -> None:
    router.add("GET", "/api/mapping/options", _options)
    router.add("GET", "/api/mapping/live", lambda app, _: app.mapping.live())
    router.add("POST", "/api/mapping/start", lambda app, req: Response.json(app.mapping.start(req.body), 202))
    router.add("POST", "/api/mapping/import", lambda app, req: app.mapping.import_map(req.body))
