"""Build the report command with the controller image recorded in the run."""

from __future__ import annotations

import json
from pathlib import Path
import re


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
            'exec python3 tools/trial_analysis/export_trial_performance_report.py "$@"', 'mpc-report',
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
