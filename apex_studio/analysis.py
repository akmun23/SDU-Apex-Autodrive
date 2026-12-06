"""Containerized analysis of a recorded trial."""

from __future__ import annotations

import subprocess
from typing import Any

from tools.analysis.docker_report import report_command

from .paths import ApiError
from .runs import MANIFEST, Run, json_object


def analysis_command(app: Any, run: Run) -> list[str]:
    parts = app.runs.checked_bag_parts(run)
    if run.source != "trial" or not run.bag.is_dir() or not (run.bag / "metadata.yaml").is_file():
        raise ApiError(400, "missing_bag_metadata", "Analysis requires a run bag with ROS 2 metadata.yaml.")
    if any(not part.stat().st_size for part in parts):
        raise ApiError(400, "missing_bag", "Run bag has an empty recording part.")
    manifest = json_object(run.directory, MANIFEST)
    runtime = manifest.get("runtime")
    image = runtime.get("controller_image") if isinstance(runtime, dict) else None
    if not isinstance(image, dict) or not image.get("local_image_id"):
        raise ApiError(400, "missing_image", "The controller image is missing from the run manifest.")
    _, reference = app.runs.reference(manifest)
    if reference is None:
        raise ApiError(400, "missing_reference", "The recorded reference raceline is unavailable.")
    try:
        return report_command(run.directory, reference, app.repository.root)
    except (OSError, ValueError, RecursionError) as exc:
        raise ApiError(400, "analysis_unavailable", str(exc)) from exc


def image_available(image: str) -> bool:
    try:
        return subprocess.run(["docker", "image", "inspect", image], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=2).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def start_analysis(app: Any, run: Run) -> dict[str, Any]:
    """Start the report job unless a trial or another analysis holds the simulator resource."""
    if any(job["kind"] in {"trial", "analysis-docker"} and job["state"] in {"running", "queued"} for job in app.jobs.list()):
        raise ApiError(409, "resource_busy", "The simulator resource is in use.")
    argv = analysis_command(app, run)
    image = argv[argv.index("-lc") - 1]
    if not image_available(image):
        raise ApiError(400, "missing_image", f"The recorded controller image is unavailable locally ({image}).")
    return app.jobs.start("analysis-docker", f"Analyze {run.id}", argv, app.repository.root, links={"run_id": run.id})
