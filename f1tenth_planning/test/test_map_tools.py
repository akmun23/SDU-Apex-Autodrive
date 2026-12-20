"""Command-line checks for the map cleaning and geometric raceline tools."""
import json
from pathlib import Path
import subprocess
import sys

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
    def build(track, output=None, direction="auto"):
        return cli('f1tenth_planning/map_tools/generate_geometric_raceline.py', '--map',
                   f'f1tenth_planning/maps/{track}.yaml', '--output-dir', tmp_path / (output or track), '--direction', direction)

    result = build('practice')
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / 'practice/report.json').read_text())
    assert report['steering_check']['within_source_steering_limit']
    assert report['minimum_signed_footprint_clearance_m'] >= 0
    assert all((tmp_path / 'practice' / f).is_file() for f in ('initial_raceline.csv', 'map.png'))
    opposite = {"clockwise": "counterclockwise", "counterclockwise": "clockwise"}
    reversed_run = build("practice", "reverse", opposite[report["direction"]])
    assert reversed_run.returncode == 0, reversed_run.stderr
    forward = np.loadtxt(tmp_path / "practice/initial_raceline.csv", delimiter=",")
    backward = np.loadtxt(tmp_path / "reverse/initial_raceline.csv", delimiter=",")
    indices = np.r_[0, np.arange(len(forward)-1, 0, -1)]
    np.testing.assert_array_equal(backward[:, 1:3], forward[indices, 1:3])
    np.testing.assert_array_equal(backward[:, 4], -forward[indices, 4])
    result = build('competition')
    assert result.returncode == 2 and 'rad steering' in result.stderr
    assert not list((tmp_path / 'competition').glob('*'))
