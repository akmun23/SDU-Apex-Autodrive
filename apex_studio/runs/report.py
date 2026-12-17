"""Containerized analysis of a recorded trial."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from apex_studio.core.paths import ApiError
from apex_studio.runs.catalog import MANIFEST, Run, json_object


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


def report_command(run_dir: Path, reference: Path, repo: Path, *, diagnostics_jsonl: bool = True) -> list[str]:
    """Bind the required inputs and place report artifacts beside the bag."""
    repo, run_dir, reference = repo.resolve(), run_dir.resolve(), reference.resolve()

    def mount(path: Path, target: str, mode: str) -> list[str]:
        if ':' in str(path):
            raise ValueError('Analysis paths must not contain colons.')
        return ['-v', f'{path}:{target}:{mode}']

    manifest_path = run_dir / 'run_manifest.json'
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError('Run manifest is missing.')
    if manifest_path.stat().st_size > 1 << 20:
        raise ValueError("Run manifest exceeds 1 MiB.")
    with manifest_path.open('rb') as stream:
        manifest = json.loads(stream.read((1 << 20) + 1))
    if not isinstance(manifest, dict) or manifest.get('schema') != 'sdu-apex-mpc-run-manifest/v1':
        raise ValueError('Invalid run manifest schema.')
    try:
        image = manifest['runtime']['controller_image']['local_image_id']
    except (KeyError, TypeError) as exc:
        raise ValueError('Recorded controller image ID missing from run manifest.') from exc
    if not isinstance(image, str) or not re.fullmatch(r'sha256:[a-f0-9]{64}', image):
        raise ValueError('Invalid recorded controller image ID.')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', run_dir.name):
        raise ValueError('Invalid analysis run name.')
    output_names = ['mpc_run_report.json', 'mpc_cycle_detail.csv', 'mpc_cycle_detail_diagnostics.jsonl']
    for name in output_names:
        path = run_dir / name
        if path.is_symlink() or path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError(f'Provide a regular, unlinked output path for {name}.')

    run_target = '/workspace/src/' + run_dir.relative_to(repo).as_posix() if run_dir.is_relative_to(repo) else '/apex-run'
    mounts = mount(repo, '/workspace/src', 'ro') + mount(run_dir, run_target, 'rw')
    if reference.is_relative_to(repo):
        reference_target = '/workspace/src/' + reference.relative_to(repo).as_posix()
    elif reference.is_relative_to(run_dir):
        reference_target = run_target + '/' + reference.relative_to(run_dir).as_posix()
    else:
        reference_target = '/apex-reference.csv'
        mounts += mount(reference, reference_target, 'ro')
    argv = ['docker', 'run', '--rm', '--pull=never', '--network=none', '--name', 'report_' + run_dir.name,
            *mounts, '--entrypoint', '/bin/bash', image,
            '-lc', 'set -e; source /opt/ros/humble/setup.bash; '
            'source /home/autodrive_devkit/install/setup.bash; '
            'source /workspace/install/setup.bash; cd /workspace/src; '
            'cmake --build /workspace/build/f1tenth_mpc --target unity_source_plant_eval --parallel 2; '
            'exec python3 apex_studio/analysis/export_trial_performance_report.py "$@"', 'mpc-report',
            run_target + '/run', '--root', '/workspace/src', '--trajectory', reference_target,
            '--experiment-regime', 'live_closed_loop',
            '--output-json', run_target + '/' + output_names[0],
            '--output-csv', run_target + '/' + output_names[1],
            '--source-plant-library', '/workspace/build/f1tenth_mpc/libunity_source_plant_eval.so']
    if diagnostics_jsonl:
        argv += ['--output-diagnostics-jsonl', run_target + '/' + output_names[2]]
    else:
        argv.append('--no-diagnostics-jsonl')
    return argv
