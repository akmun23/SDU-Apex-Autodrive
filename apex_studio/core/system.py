"""Host readiness probes and the job control endpoints."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from apex_studio.core.paths import ApiError, REPO, WORKSPACE_DIRS
from apex_studio.core.server import Request, Router, StudioServer, job_events
from apex_studio.repo.browser import git_status

SIMULATOR_IMAGES = {
    f"simulator_{track}": reference
    for track, reference in map(str.split, (REPO / "simulation/unity_images.tsv").read_text().splitlines())
}
IMAGES = {
    "dev": "sdu-apex-autodrive:dev",
    "competition": "sdu-apex-autodrive:competition",
    **SIMULATOR_IMAGES,
}
REQUIRED_CHECKS = {"python", "packages", "casadi", "docker", "dev", "power", *SIMULATOR_IMAGES}


def _command(argv: list[str], timeout: float = 2) -> str:
    return subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout, check=True).stdout.strip()


def probe_git(root: Path) -> dict[str, Any]:
    status = git_status(root, timeout=2)
    return {key: status[key] for key in ("branch", "commit", "dirty", "ahead")}


def probe_docker() -> dict[str, Any]:
    deadline = time.monotonic() + 2
    version = _command(["docker", "version", "--format", "{{.Server.Version}}"])
    containers = _command(["docker", "ps", "-a", "--format", "{{json .}}"], max(0.01, deadline - time.monotonic()))
    images = _command(["docker", "image", "ls", "--digests", "--format", "{{.Repository}} {{.Tag}} {{.Digest}}"],
                      max(0.01, deadline - time.monotonic()))
    refs = set()
    for line in images.splitlines():
        repository, tag, digest = line.split()
        refs.update((f"{repository}:{tag}", f"{repository}@{digest}"))
    present = {name: ref in refs for name, ref in IMAGES.items()}
    if override := os.environ.get("SDU_APEX_SIM_IMAGE_OVERRIDE"):
        # Trial and mapping launchers both use this reference instead of the track default.
        try:
            _command(["docker", "image", "inspect", "--format", "{{.Id}}", "--", override],
                     max(0.01, deadline - time.monotonic()))
            available = True
        except subprocess.SubprocessError:
            available = False
        present.update(dict.fromkeys(SIMULATOR_IMAGES, available))
    return {
        "available": True, "version": version,
        "containers": [{"name": row["Names"], "image": row["Image"], "status": row["Status"]}
                       for row in map(json.loads, containers.splitlines())],
        "images": present,
    }


def probe_gpu() -> dict[str, Any] | None:
    result = _command(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if not result:
        return None
    name, memory = result.splitlines()[0].rsplit(",", 1)
    return {"name": name.strip(), "memory_mb": int(memory.strip())}


def probe_power() -> str:
    return _command(["powerprofilesctl", "get"])


def probe_host() -> dict[str, Any]:
    memory = None
    try:
        with Path("/proc/meminfo").open() as stream:
            for line in stream:
                if line.startswith("MemTotal:"):
                    memory = round(int(line.split()[1]) / 1024**2, 1)
                    break
    except OSError:
        pass
    return {"cpus": os.cpu_count(), "mem_gb": memory, "load": os.getloadavg()}


def probe_python() -> dict[str, Any]:
    return {"executable": sys.executable, "version": platform.python_version(),
            "venv": sys.prefix != sys.base_prefix,
            "modules": {name: importlib.util.find_spec(name) is not None
                        for name in ("numpy", "yaml", "PIL", "casadi")}}


def check(id_: str, label: str, ok: bool, detail: str, hint: str = "", *, fail: bool = False) -> dict[str, str]:
    return {"id": id_, "label": label, "status": "ok" if ok else "fail" if fail else "warn",
            "detail": detail, "hint": "" if ok else hint}


def _probe_error(exc: Exception) -> str:
    if isinstance(exc, subprocess.CalledProcessError) and (exc.stderr or exc.stdout):
        return (exc.stderr or exc.stdout).strip()
    if isinstance(exc, subprocess.TimeoutExpired):
        return "Probe timed out after 2 seconds."
    return str(exc)


class System:
    def __init__(self, root: Path, workspace: Path):
        self.root = root
        self.workspace = workspace
        self.started = time.monotonic()
        self._lock = threading.Lock()
        self._cache: tuple[float, dict[str, Any]] | None = None

    def refresh(self) -> None:
        with self._lock:
            self._cache = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if not self._cache or self._cache[0] <= time.monotonic():
                result = self._probe()
                self._cache = (time.monotonic() + 5, result)
            return {**self._cache[1], "uptime_s": int(time.monotonic() - self.started)}

    def _probe(self) -> dict[str, Any]:
        host = probe_host()
        python = probe_python()
        defaults = {
            "git": {"branch": None, "commit": None, "dirty": False, "ahead": 0},
            "docker": {"available": False, "version": None, "containers": [],
                       "images": dict.fromkeys(IMAGES, False)},
            "gpu": None,
            "power": None,
        }
        errors = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            probes = {"git": pool.submit(probe_git, self.root), "docker": pool.submit(probe_docker),
                      "gpu": pool.submit(probe_gpu), "power": pool.submit(probe_power)}
            for key, future in probes.items():
                try:
                    defaults[key] = future.result()
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    errors[key] = _probe_error(exc)
        git, docker, gpu, power = (defaults[key] for key in ("git", "docker", "gpu", "power"))
        version_ok = tuple(map(int, python["version"].split(".")[:2])) >= (3, 10)
        packages = [name for name in ("numpy", "yaml", "PIL") if not python["modules"][name]]
        casadi = python["modules"]["casadi"]
        checks = [
            check("python", "Python", version_ok, python["version"], "Use Python 3.10 or later.", fail=True),
            check("packages", "Studio packages", not packages, "NumPy, PyYAML and Pillow available" if not packages
                   else "Missing " + ", ".join(packages), "Select a Python environment with the Studio packages.", fail=True),
            check("casadi", "Optimizer environment", casadi, "CasADi available" if casadi else "CasADi unavailable",
                   "Select the raceline optimizer environment to run optimization."),
            check("docker", "Docker daemon", docker["available"], docker["version"] or errors.get("docker", "Unavailable"),
                   "Start Docker and check access to the daemon."),
            check("power", "Power profile", power == "performance", power or errors.get("power", "Unavailable"),
                   "Select the Performance power profile before launching trials."),
            check("gpu", "NVIDIA GPU", gpu is not None, gpu["name"] if gpu else errors.get("gpu", "No NVIDIA GPU detected."),
                   "Check the NVIDIA driver for GPU-backed workloads."),
            check("git", "Git repository", "git" not in errors, git["branch"] or errors.get("git", "Branch unavailable"),
                   "Check Git access to the Studio checkout."),
        ]
        for id_, label, hint in (
            ("dev", "Development image", "Build the development Docker image."),
            ("competition", "Competition image", "Build the competition Docker image."),
            ("simulator_practice", "Practice simulator image", "Load the practice simulator Docker image."),
            ("simulator_iros", "IROS simulator image", "Load the IROS simulator Docker image."),
            ("simulator_icra", "ICRA simulator image", "Load the ICRA simulator Docker image."),
        ):
            present = docker["images"][id_]
            if not docker["available"]:
                checks.append(check(id_, label, False, "Inventory unavailable", "Check Docker daemon access."))
            else:
                reference = os.environ.get("SDU_APEX_SIM_IMAGE_OVERRIDE") if id_ in SIMULATOR_IMAGES else None
                detail = "Available locally" if present else "Image unavailable locally"
                if reference:
                    detail = f"{reference}: {detail}"
                    hint = "Load the configured Unity image or unset SDU_APEX_SIM_IMAGE_OVERRIDE."
                checks.append(check(id_, label, present, detail, hint))
        return {"repo": {"root": str(self.root), **git}, "host": {**host, "power_profile": power}, "gpu": gpu,
                "docker": docker, "python": python,
                "workspace": {"root": str(self.workspace), "dirs": list(WORKSPACE_DIRS)}, "checks": checks}


def _log(app: StudioServer, req: Request) -> dict[str, Any]:
    try:
        offset = int(req.query.get("offset", "0"))
        limit = int(req.query.get("limit", "65536"))
    except ValueError as exc:
        raise ApiError(400, "invalid_log_range", "Offset and limit must be integers.") from exc
    return app.jobs.read_log(req.params["id"], offset, limit)


def _refresh(app: StudioServer, req: Request) -> dict[str, bool]:
    app.repository.refresh()
    app.system.refresh()
    app.maps.refresh()
    app.runs.refresh()
    return {"ok": True}


def register(router: Router) -> None:
    router.add("GET", "/api/system", lambda app, req: app.system.snapshot())
    router.add("GET", "/api/jobs", lambda app, req: {"jobs": app.jobs.list()})
    router.add("GET", "/api/jobs/<id>", lambda app, req: app.jobs.get(req.params["id"]))
    router.add("GET", "/api/jobs/<id>/log", _log)
    router.add("POST", "/api/jobs/<id>/stop", lambda app, req: app.jobs.stop(req.params["id"]))
    router.add("GET", "/api/events", lambda app, req: job_events(app.jobs))
    router.add("POST", "/api/refresh", _refresh)
