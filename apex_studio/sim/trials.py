"""Unity batchmode trials: options, pre-flight, launch planning and live state."""

from __future__ import annotations

import fcntl
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apex_studio.runs.report import start_analysis
from apex_studio.maps.catalog import MAX_CSV
from apex_studio.sim.params import list_overlays
from apex_studio.core.paths import ApiError, open_file, safe_join
from apex_studio.core.server import Request, Response, Router, StudioServer
from apex_studio.core.system import check
from apex_studio.runs.catalog import MANIFEST, REPORT, json_object, recorded_reference_sha, watcher_summary

TRACKS = {
    "practice": {"label": "Practice", "image": "simulator_practice"},
    "competition": {"label": "Competition", "image": "simulator_iros"},
    "icra": {"label": "ICRA 2026", "image": "simulator_icra"},
}
LAPS = {"min": 2, "default": 6, "scored_run": 11, "max": 50}
WALL_TIMEOUT_S = {"min": 60, "default": 240, "max": 3600}
HORIZON = {"min": 10, "default": 30, "max": 80}
DELAY_MS_MAX = 75
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
FIELDS = {"track", "total_laps", "run_id", "raceline_id", "overlay_id", "wall_timeout_s", "advanced", "auto_analyze"}
ADVANCED = {"native_tuning", "lto", "horizon", "cpu_isolation", "sensor_delay_ms", "sensor_min_age_ms", "actuator_delay_ms"}
MIN_FREE_BYTES = 5 << 30
SCRIPT = "simulation/trials/run_closed_loop_trial.sh"
INPUTS = "live_runs/_inputs"

STAGES = (("preparing", "Preparing"), ("building", "Building"), ("controller", "Controller"),
          ("recorder", "Recorder"), ("simulator", "Simulator"), ("driving", "Driving"), ("finishing", "Finishing"))
# Log markers written by run_closed_loop_trial.sh and the scripts it starts: stage index reached once the marker appears.
MARKERS = (("controller.log", b"Building the mounted runtime", 1), ("controller.log", b"Loaded MPC trajectory", 2),
           ("recorder.log", b"Recording", 3), ("simulator.log", b"simulator image in", 4))
DRIVING, FINISHING = 5, 6
STATE_AT = ("preparing", "building", "starting", "starting", "starting", "driving", "finishing")
MARKER_READ = 8 << 20
TAIL_SCAN, TAIL_BYTES, TAIL_LINE = 32 << 10, 4096, 300
SHUTDOWN_WINDOW_S = 300
ACTIVE = {"queued", "running"}
FINISHED = {"succeeded", "failed", "stopped"}
RUNNER_EXIT = {73: "Another trial already owns the simulator.", 2: "The trial runner rejected its inputs."}


def select_docker_host() -> None:
    """Use the daemon the trial scripts select (docker/host/select_host_docker_daemon.sh) unless one is chosen explicitly."""
    if os.environ.get("DOCKER_HOST") or os.environ.get("DOCKER_CONTEXT"):
        return
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    for socket in (Path(runtime) / "docker.sock", Path("/tmp/apex-rootless/docker.sock")):
        if socket.is_socket():
            os.environ["DOCKER_HOST"] = f"unix://{socket}"
            return


def simulator_state(app: Any):
    snapshot = app.system.snapshot()
    known = {item["id"]: item for item in snapshot["checks"]}

    def inherited(id_: str, hint: str | None = None) -> dict[str, str]:
        found = known.get(id_) or check(id_, id_, False, "Unavailable", fail=True)
        return check(id_, found["label"], found["status"] == "ok", found["detail"], hint or found["hint"], fail=True)

    running = [c["name"] for c in snapshot["docker"]["containers"] if c["status"].startswith("Up")
               and re.search(r"_controller$|_sim$|^rec_|^sdu_apex_", c["name"])]
    active = {job["kind"] for job in app.jobs.list() if job["state"] in ACTIVE}
    return inherited, running, active


def trial_lock_free() -> bool:
    """Probe the runner's lock without taking it."""
    path = Path(os.environ.get("TMPDIR") or "/tmp") / "sdu_apex_trial.lock"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


def _topic_policy(root: Path) -> tuple[bool, str]:
    try:
        result = subprocess.run([sys.executable, str(root / "sdu_apex_autodrive/verify_runtime_topic_policy.py")],
                                capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Verifier did not run: {exc}"
    lines = (result.stdout or result.stderr).strip().splitlines()
    return result.returncode == 0, lines[-1] if lines else "Verifier produced no output"


def _number(body: dict, key: str, label: str, low: float, high: float, default: float, *, whole: bool) -> float:
    value = body.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, int if whole else (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        kind = "a whole number" if whole else "a number"
        raise ApiError(400, f"invalid_{key}", f"{label} must be {kind} from {low:g} to {high:g}.")
    return value


def _flag(body: dict, key: str, label: str, default: bool) -> bool:
    value = body.get(key, default)
    if not isinstance(value, bool):
        raise ApiError(400, f"invalid_{key}", f"{label} must be true or false.")
    return value


def _contains(directory: Path, name: str, marker: bytes) -> bool:
    try:
        with open_file(directory, name) as (stream, _):
            return marker in stream.read(MARKER_READ)
    except ApiError:
        return False


def tail_text(directory: Path, name: str) -> str:
    try:
        with open_file(directory, name) as (stream, info):
            start = max(0, info.st_size - TAIL_SCAN)
            stream.seek(start)
            raw = stream.read(TAIL_SCAN)
    except ApiError:
        return ""
    lines = raw.decode(errors="replace").splitlines()[bool(start):]
    return "\n".join(line[:TAIL_LINE] + ("…" if len(line) > TAIL_LINE else "") for line in lines)[-TAIL_BYTES:]


def elapsed_seconds(start: str | None, end: str | None) -> float:
    if not start:
        return 0.0
    first = datetime.fromisoformat(start)
    last = datetime.fromisoformat(end) if end else datetime.now(timezone.utc)
    return max(0.0, round((last - first).total_seconds(), 1))


@dataclass
class Plan:
    track: str
    run_id: str
    argv: list[str]
    env: dict[str, str]
    links: dict[str, str]
    inputs: list[tuple[Path, str]]
    warnings: list[str]

    @property
    def summary(self) -> str:
        return shlex.join([SCRIPT, self.track, self.run_id])

    def describe(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "track": self.track, "argv_summary": self.summary, "env_summary": self.env,
                "inputs": [{"from": source.name, "to": target} for source, target in self.inputs],
                "warnings": self.warnings}


class Sim:
    """Trial planning and observation on top of the job manager; trials themselves are run_closed_loop_trial.sh jobs."""

    def __init__(self, app: Any):
        self.app = app
        self.root: Path = app.repository.root
        self._floor: dict[str, int] = {}
        self._analysis = threading.Lock()

    # ------------------------------------------------------------------ options and pre-flight
    def options(self, track: str) -> dict[str, Any]:
        lines = self.app.maps.racelines()
        references = {item["id"]: item for item in lines}
        return {
            "tracks": [{"id": ident, "label": meta["label"], "map_id": ident, "reference_id": ident,
                        "reference_lap_s": (references.get(ident) or {}).get("lap_time_s"),
                        "default_laps": LAPS["default"]} for ident, meta in TRACKS.items()],
            "laps": LAPS,
            "racelines": [{key: item.get(key) for key in ("id", "name", "source", "group", "lap_time_s", "map_id")}
                          for item in lines],
            "overlays": [{key: item[key] for key in ("id", "name", "path", "keys")} for item in self.app.params.overlays()],
            "defaults": {"wall_timeout_s": WALL_TIMEOUT_S["default"], "horizon": HORIZON["default"],
                         "wall_timeout_range_s": [WALL_TIMEOUT_S["min"], WALL_TIMEOUT_S["max"]],
                         "horizon_range": [HORIZON["min"], HORIZON["max"]], "delay_max_ms": DELAY_MS_MAX},
            "preflight": self.preflight(track),
        }

    def preflight(self, track: str) -> dict[str, Any]:
        if track not in TRACKS:
            raise ApiError(400, "invalid_track", "Choose a listed track.")
        inherited, running, active = simulator_state(self.app)
        busy = active & {"trial", "analysis-docker", "mapping"}
        runs = (self.root / "live_runs").resolve()
        writable = os.access(runs if runs.is_dir() else runs.parent, os.W_OK)
        free = shutil.disk_usage(runs if runs.is_dir() else runs.parent).free
        policy_ok, policy = _topic_policy(self.root)
        idle = trial_lock_free() and not busy
        recorded = runs == self.app.runs.directory.resolve()
        checks = [
            inherited("docker"), inherited("dev"), inherited(TRACKS[track]["image"]),
            inherited("power", "Run `powerprofilesctl set performance` in a terminal, then re-check."),
            check("optimizer", "Optimizer idle", "optimizer" not in active,
                   "An optimizer job is running" if "optimizer" in active else "No optimizer job running",
                   "Wait for the optimizer job to finish or stop it from Jobs.", fail=True),
            check("trial_lock", "No other trial running", idle,
                   "The simulator is free" if idle else "A trial or analysis is using the simulator",
                   "Wait for the running trial or analysis to finish, or stop it from Jobs.", fail=True),
            check("containers", "No leftover trial containers", not running,
                   ", ".join(running[:3]) if running else "None found",
                   "Stop the listed containers with `docker rm -f` before starting a trial.", fail=True),
            check("topic_policy", "Runtime topic policy", policy_ok, policy,
                   "Fix the reported runtime input policy violation before running a trial.", fail=True),
            check("runs_dir", "Recordings folder", writable and recorded,
                   "live_runs is writable and shown in Recordings" if writable and recorded
                   else "Studio is not reading the folder that trials write to" if not recorded
                   else "live_runs is not writable",
                   "Open Studio with ./apex (without --runs-dir) to show these trial recordings.", fail=True),
            check("disk", "Free disk space", free >= MIN_FREE_BYTES, f"{free / (1 << 30):.1f} GiB free",
                   "Free at least 5 GiB before recording a trial.", fail=True),
        ]
        return {"ok": all(item["status"] == "ok" for item in checks), "checks": checks}

    # ------------------------------------------------------------------ planning and starting
    def plan(self, body: dict[str, Any]) -> Plan:
        if unknown := set(body) - FIELDS:
            raise ApiError(400, "unknown_field", f"Unknown field: {sorted(unknown)[0]}.")
        track = body.get("track")
        if not isinstance(track, str) or track not in TRACKS:
            raise ApiError(400, "invalid_track", "Choose a listed track.")
        laps = int(_number(body, "total_laps", "Laps", LAPS["min"], LAPS["max"], LAPS["default"], whole=True))
        timeout = int(_number(body, "wall_timeout_s", "Wall timeout", WALL_TIMEOUT_S["min"], WALL_TIMEOUT_S["max"],
                              WALL_TIMEOUT_S["default"], whole=True))
        advanced = body.get("advanced", {})
        if not isinstance(advanced, dict) or (unknown := set(advanced) - ADVANCED):
            raise ApiError(400, "invalid_advanced", "Advanced settings must be a listed set of options.")
        horizon = int(_number(advanced, "horizon", "Horizon", HORIZON["min"], HORIZON["max"], HORIZON["default"], whole=True))
        delays = {key: _number(advanced, key, label, 0, DELAY_MS_MAX, 0, whole=False) for key, label in (
            ("sensor_delay_ms", "Sensor delay"), ("sensor_min_age_ms", "Sensor minimum age"),
            ("actuator_delay_ms", "Actuator delay"))}
        if delays["sensor_delay_ms"] > 0 and delays["sensor_min_age_ms"] > 0:
            raise ApiError(400, "invalid_sensor_delay", "Choose a sensor minimum age or an additional sensor delay, not both.")
        run_id = body.get("run_id") or f"{track}-{datetime.now():%Y%m%d-%H%M%S}"
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ApiError(400, "invalid_run_id", "Run name must be 1-64 letters, digits, hyphens or underscores.")
        if (self.root / "live_runs" / run_id).exists() or (self.root / "live_runs" / run_id).is_symlink():
            raise ApiError(409, "run_exists", "A run with this name already exists.")
        env = {
            "SDU_APEX_TRIAL_TOTAL_LAPS": str(laps), "SDU_APEX_TRIAL_WALL_TIMEOUT_S": str(timeout),
            "SDU_APEX_MPC_NATIVE_TUNING": str(_flag(advanced, "native_tuning", "Native tuning", False)).lower(),
            "SDU_APEX_MPC_LTO": str(_flag(advanced, "lto", "Link-time optimization", False)).lower(),
            "SDU_APEX_MPC_HORIZON": str(horizon),
            "SDU_APEX_TRIAL_CPU_ISOLATION": str(_flag(advanced, "cpu_isolation", "CPU isolation", True)).lower(),
            "SDU_APEX_DEV_SENSOR_DELAY_MS": f"{delays['sensor_delay_ms']:g}",
            "SDU_APEX_DEV_SENSOR_MIN_AGE_MS": f"{delays['sensor_min_age_ms']:g}",
            "SDU_APEX_DEV_ACTUATOR_DELAY_MS": f"{delays['actuator_delay_ms']:g}",
            "SDU_APEX_TRIAL_TRAJECTORY_FILE": "", "SDU_APEX_MPC_PARAMETER_OVERLAY": "",
        }
        inputs: list[tuple[Path, str]] = []
        if (raceline_id := body.get("raceline_id")) is not None:
            record = next((item for item in self.app.maps.racelines() if item["id"] == raceline_id), None) \
                if isinstance(raceline_id, str) else None
            if record is None:
                raise ApiError(400, "unknown_raceline", "Choose a listed raceline.")
            if record.get("map_id") not in (None, track):
                raise ApiError(400, "raceline_track_mismatch", "This raceline belongs to the other track.")
            if record["source"] == "repo":
                env["SDU_APEX_TRIAL_TRAJECTORY_FILE"] = record["path"]
            else:
                source = safe_join(self.app.workspace, record["path"])
                if source.stat().st_size > MAX_CSV:
                    raise ApiError(400, "raceline_too_large", "The raceline file is too large.")
                env["SDU_APEX_TRIAL_TRAJECTORY_FILE"] = f"{INPUTS}/{run_id}/raceline.csv"
                inputs.append((source, env["SDU_APEX_TRIAL_TRAJECTORY_FILE"]))
        if (overlay_id := body.get("overlay_id")) is not None:
            found = next((item.file for item in list_overlays(self.app.workspace) if item.id == overlay_id), None)
            if found is None:
                raise ApiError(400, "unknown_overlay", "Choose a valid MPC overlay.")
            env["SDU_APEX_MPC_PARAMETER_OVERLAY"] = f"{INPUTS}/{run_id}/mpc_overlay.yaml"
            inputs.append((found, env["SDU_APEX_MPC_PARAMETER_OVERLAY"]))
        warnings = ["Injected delays make this run incomparable with standard runs."] if any(delays.values()) else []
        auto = _flag(body, "auto_analyze", "Automatic analysis", True)
        return Plan(track, run_id, [str(self.root / SCRIPT), track, run_id], env,
                    {"run_id": run_id, "track": track, "laps": str(laps), "auto_analyze": str(int(auto))},
                    inputs, warnings)

    def start(self, body: dict[str, Any]) -> dict[str, Any]:
        plan = self.plan(body)
        failed = next((c for c in self.preflight(plan.track)["checks"] if c["status"] != "ok"), None)
        if failed:
            raise ApiError(409, "preflight_failed", f"{failed['label']}: {failed['detail']}")
        staged = self.root / INPUTS / plan.run_id if plan.inputs else None
        if staged is not None:
            try:
                # Reserve the input directory before writing, independently of job admission.
                staged.mkdir(parents=True)
            except FileExistsError as exc:
                raise ApiError(409, "trial_inputs_exist",
                               "Inputs are already staged for this run name. Choose another name.") from exc
        try:
            for source, target in plan.inputs:
                shutil.copyfile(source, self.root / target)
            job = self.app.jobs.start("trial", f"Trial {plan.run_id}", plan.argv, self.root, env=plan.env,
                                      links=plan.links, summary=plan.summary)
        except BaseException:
            if staged is not None:
                shutil.rmtree(staged, ignore_errors=True)
            raise
        # A failed spawn is returned as a job, but no runner ever used its inputs.
        if staged is not None and job["state"] == "failed" and job["started"] is None:
            shutil.rmtree(staged, ignore_errors=True)
        return {"job": job, "run_id": plan.run_id}

    # ------------------------------------------------------------------ live state
    def _containers_alive(self, run_id: str) -> bool:
        try:
            names = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True,
                                   timeout=2, check=True).stdout.split()
        except (OSError, subprocess.SubprocessError):
            return False
        return bool({f"{run_id}_controller", f"{run_id}_sim", f"rec_{run_id}"} & set(names))

    def _stage(self, run_id: str, run_dir: Path, watcher: dict[str, Any]) -> int:
        """Furthest stage whose log marker has appeared; markers never un-happen, so the stage only moves forward."""
        index = self._floor.get(run_id, 0)
        for name, marker, position in MARKERS:
            if position > index and _contains(run_dir, name, marker):
                index = position
        if watcher["lap_count"] is not None:
            index = max(index, DRIVING)
        self._floor[run_id] = index
        return index

    def live(self) -> dict[str, Any]:
        jobs = self.app.jobs.list()
        job = next((item for item in jobs if item["kind"] == "trial"), None)
        links = (job or {}).get("links", {})
        run_id = links.get("run_id", "")
        if job is None or not RUN_ID.fullmatch(run_id):
            return {"active": False, "job_id": None}
        run_dir = self.root / "live_runs" / run_id
        watcher = watcher_summary(run_dir)
        outcome = watcher["outcome"]
        finished = job["state"] in FINISHED
        shutting_down = finished and elapsed_seconds(job["ended"], None) < SHUTDOWN_WINDOW_S and self._containers_alive(run_id)
        index = self._stage(run_id, run_dir, watcher)
        if not finished:
            state = "finishing" if outcome["kind"] != "incomplete" else STATE_AT[index]
        elif shutting_down:
            state = "finishing"
        elif job["state"] == "stopped":
            state = "stopped"
        else:
            state = "done" if outcome["kind"] == "complete" else "failed"
        if state == "finishing" or outcome["kind"] == "complete":
            index = FINISHING
        reason = outcome["text"] or (RUNNER_EXIT.get(job["exit_code"], "") if state == "failed" else "")
        reference = None
        manifest = json_object(run_dir, MANIFEST)
        if manifest.get("sealed_before_launch") is True and (sha := recorded_reference_sha(manifest)):
            candidate, path = self.app.runs.reference(manifest, known=[])
            if path is not None and candidate["sha256"] == sha:
                reference = {"name": candidate["name"], "lap_time_s": candidate["lap_time_s"]}
        analysis = next((j for j in jobs if j["kind"] == "analysis-docker" and j.get("links", {}).get("run_id") == run_id), None)
        run_available = recording_available = False
        if finished and not shutting_down:
            try:
                run = self.app.runs.find(run_id)
                # A custom --runs-dir may contain a different run with the
                # same ID as an older job. Match the directory, not just its ID.
                run_available = run.source == "trial" and run.directory == run_dir.parent.resolve() / run_id
                recording_available = run_available and bool(self.app.runs.checked_bag_parts(run))
            except (ApiError, OSError, RuntimeError):
                pass  # An early failure may have produced neither a run nor a recording.

        def stage_state(position: int) -> str:
            if state == "done" or position < index:
                return "done"
            if position > index:
                return "pending"
            return "failed" if state in {"failed", "stopped"} else "active"

        return {
            "active": not finished or shutting_down, "job_id": job["id"], "run_id": run_id,
            "track": links.get("track"), "state": state, "stage_index": index, "reference": reference,
            "run_available": run_available, "recording_available": recording_available,
            "stages": [{"id": ident, "label": label, "state": stage_state(position)}
                       for position, (ident, label) in enumerate(STAGES)],
            "elapsed_s": elapsed_seconds(job["started"], job["ended"]),
            "target_laps": int(links.get("laps") or 0), "lap_count": watcher["lap_count"],
            "laps": [{"lap": lap, "time_s": seconds, "warmup": lap == 1} for lap, seconds in sorted(watcher["times"].items())],
            "outcome": {"kind": outcome["kind"], "text": reason} if finished else None,
            "exit_code": job["exit_code"], "collisions": watcher["collisions"],
            "analysis": {"job_id": analysis["id"], "state": analysis["state"]} if analysis else None,
            "tails": {**{name: tail_text(run_dir, f"{name}.log") for name in ("watcher", "controller", "simulator", "recorder")},
                      "runner": tail_text(self.app.jobs.directory, f"{job['id']}.log")},
        }

    # ------------------------------------------------------------------ automatic analysis
    def analyze_finished(self, job: dict[str, Any]) -> None:
        """Analyze a finished trial once, when its recording is complete and the trial asked for it."""
        links = job.get("links", {})
        if job["kind"] != "trial" or job["state"] not in FINISHED or links.get("auto_analyze") != "1":
            return
        run_id = links.get("run_id", "")
        run_dir = self.root / "live_runs" / run_id
        with self._analysis:
            if (not RUN_ID.fullmatch(run_id) or not (run_dir / "run/metadata.yaml").is_file()
                    or (run_dir / REPORT).exists()
                    or any(j["kind"] == "analysis-docker" and j.get("links", {}).get("run_id") == run_id
                           for j in self.app.jobs.list())):
                return
            for _ in range(20):
                try:
                    start_analysis(self.app, self.app.runs.find(run_id))
                    return
                except ApiError as exc:
                    if exc.code != "resource_busy":
                        logging.warning("Automatic analysis of %s skipped: %s", run_id, exc.message)
                        return
                time.sleep(3)

    def watch(self) -> threading.Thread:
        """Follow job events so every trial that asked for it is analyzed, including ones finished while Studio was closed."""
        events = self.app.jobs.subscribe()

        def follow() -> None:
            for job in self.app.jobs.list():
                self.analyze_finished(job)
            while True:
                try:
                    self.analyze_finished(events.get())
                except Exception:
                    logging.exception("Automatic analysis failed")

        thread = threading.Thread(target=follow, name="sim-analysis", daemon=True)
        thread.start()
        return thread


def _options(app: StudioServer, req: Request) -> dict:
    if req.query.get("refresh") == "1":
        app.system.refresh()
    return app.sim.options(req.query.get("track", "practice"))


def register(router: Router) -> None:
    router.add("GET", "/api/sim/options", _options)
    router.add("GET", "/api/sim/live", lambda app, _: app.sim.live())
    router.add("POST", "/api/sim/plan", lambda app, req: app.sim.plan(req.body).describe())
    router.add("POST", "/api/sim/start", lambda app, req: Response.json(app.sim.start(req.body), 202))
