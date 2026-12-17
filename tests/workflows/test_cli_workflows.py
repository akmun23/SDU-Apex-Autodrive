"""Smoke tests for the map CLI, ROS command bridge and maintained user guides."""
import json
import math
from pathlib import Path
import re
import runpy
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def cli(script, *args):
    return subprocess.run([sys.executable, script, *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=30)


def test_tidy_map_preserves_boundaries_and_repairs_speck(tmp_path):
    pixels = np.full((60, 60), 254, dtype=np.uint8)
    pixels[0, :] = pixels[-1, :] = pixels[:, 0] = pixels[:, -1] = 0
    pixels[30, 30] = 0
    pixels[10:30, 20:23] = 0
    pixels[15, 21] = 254
    pixels[40:50, 40:50] = 205
    pixels[44, 44] = 0
    (tmp_path / 'map.pgm').write_bytes(b'P5\n60 60\n255\n' + pixels.tobytes())
    metadata = tmp_path / 'map.yaml'
    metadata.write_text('image: map.pgm\nmode: trinary\nresolution: 0.05\norigin: [0, 0, 0]\n'
                        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
    out = tmp_path / 'out'
    result = cli('f1tenth_planning/map_tools/clean_ros_occupancy_map.py', '--map', metadata, '--output-dir', out)
    assert result.returncode == 0, result.stderr
    assert json.loads((out / 'report.json').read_text())['pixels_changed'] == 3
    pixels[30, 30], pixels[15, 21], pixels[44, 44] = 254, 0, 205
    assert (out / 'map.pgm').read_bytes().endswith(pixels.tobytes())
    assert 'image: map.pgm' in (out / 'map.yaml').read_text()


def test_mapped_raceline_only_writes_a_feasible_baseline(tmp_path):
    def build(track):
        return cli('f1tenth_planning/map_tools/generate_geometric_raceline.py', '--map',
                   f'f1tenth_planning/maps/{track}.yaml', '--output-dir', tmp_path / track)

    result = build('practice')
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / 'practice/report.json').read_text())
    assert report['steering_check']['within_source_steering_limit']
    assert report['minimum_signed_footprint_clearance_m'] >= 0
    assert all((tmp_path / 'practice' / f).is_file() for f in ('initial_raceline.csv', 'map.png'))
    result = build('competition')
    assert result.returncode == 2 and 'rad steering' in result.stderr
    assert not list((tmp_path / 'competition').glob('*'))


def test_bridge_keeps_usable_plan_through_missed_cycle_and_brakes_at_expiry():
    ns = runpy.run_path(str(ROOT / 'sdu_apex_autodrive/sdu_apex_autodrive/request_commands.py'))
    schedule, step = ns['RequestCommands'](), ns['REQUEST_PERIOD_NS']
    start, brake = 1_000_000_000, (*ns['BRAKE'], None)

    def plan(issued, epoch, steer, throttle):
        sec, nanosec = divmod(issued, 10**9)
        return NS(header=NS(stamp=NS(sec=sec, nanosec=nanosec)), plan_start_ns=epoch,
                  steering_angle_rad=steer * math.pi / 6, throttle_normalized=throttle,
                  steering_tail_rad=[.3 * math.pi / 6], throttle_tail_normalized=[.5])

    schedule.update(plan(start - 2*step, start, .1, .6), 100)
    schedule.update(plan(start - step, start + step, -.2, .4), 101)
    assert schedule.select(start - step) == brake
    assert schedule.select(start - 1_000_000) == ('0.1', '0.6', 100)
    schedule.update(plan(start, start + step, .8, float('nan')), 102)
    schedule.update(plan(start, start, .9, .8), 103)
    assert schedule.select(start + step) == ('-0.2', '0.4', 101)
    assert schedule.select(start + 2*step + 2_000_000) == ('0.3', '0.5', 101)
    assert schedule.select(start + 3*step) == brake


def test_documented_repository_paths_exist():
    files = subprocess.check_output(['git', 'ls-files', '-z', '*.md'], cwd=ROOT, text=True)
    missing = []
    code = r'`((?:tools|simulation|analysis|tests|docs|f1tenth_[a-z]+|sdu_apex_[a-z]+|raceline_optimizer|third_party|docker|config)/[A-Za-z0-9_./-]+)`'
    for name in filter(None, files.split('\0')):
        doc = ROOT / name
        if name.startswith('third_party/') or not doc.is_file():
            continue
        text = doc.read_text()
        targets = {doc.parent / ref.split('#')[0] for ref in re.findall(r'\]\(([^)\s]+)\)', text)
                   if not (re.match(r'[a-z]+:', ref) or ref.startswith('#'))}
        targets.update(ROOT / ref for ref in re.findall(code, text)
                       if '.venv' not in ref and not re.fullmatch(r'sdu_apex_msgs/[A-Z]\w+', ref))
        missing.extend((name, str(path.relative_to(ROOT))) for path in targets if not path.exists())
    assert not missing, sorted(missing)
