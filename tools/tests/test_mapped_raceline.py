import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def build_baseline(track, output):
    return subprocess.run(
        [sys.executable, "tools/raceline/build_mapped_raceline.py",
         "--map", f"f1tenth_planning/maps/{track}.yaml", "--output-dir", str(output)],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )


def test_practice_baseline_passes_steering_and_footprint_checks(tmp_path):
    result = build_baseline("practice", tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["steering_check"]["within_source_steering_limit"]
    assert report["minimum_signed_footprint_clearance_m"] >= 0
    assert (tmp_path / "initial_raceline.csv").is_file()
    assert (tmp_path / "map.png").is_file()


def test_oversteering_loop_is_rejected_before_output(tmp_path):
    result = build_baseline("competition", tmp_path)
    assert result.returncode == 2
    assert "rad steering" in result.stderr
    assert not list(tmp_path.iterdir())
