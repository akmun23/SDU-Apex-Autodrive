import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/mapping"))
from tidy_map import tidy  # noqa: E402


def test_specks_are_absorbed_and_real_regions_are_kept():
    pixels = np.full((40, 40), 254, dtype=np.uint8)
    pixels[:, :3] = 0
    pixels[10:30, 20:23] = 0          # a wall three cells wide
    pixels[5, 10] = 0                 # a wall speck in open floor
    pixels[15, 21] = 254              # a free speck inside the wall
    pixels[35:40, 30:40] = 205        # unknown outfield
    pixels[37, 35] = 0                # a wall speck in the outfield
    tidied, removed = tidy(pixels, resolution=0.05, max_area_m2=0.01)
    assert removed == {"wall": 2, "unknown": 0, "free": 1}
    assert tidied[5, 10] == 254 and tidied[15, 21] == 0 and tidied[37, 35] == 205
    assert (tidied[10:30, 20:23] == 0).all() and (tidied[:, :3] == 0).all()
    assert np.count_nonzero(tidied != pixels) == 3


def test_command_line_writes_a_map_pair_and_a_report(tmp_path):
    pixels = np.full((60, 60), 254, dtype=np.uint8)
    pixels[0, :] = pixels[-1, :] = pixels[:, 0] = pixels[:, -1] = 0
    pixels[30, 30] = 0
    (tmp_path / "in.pgm").write_bytes(b"P5\n60 60\n255\n" + pixels.tobytes())
    (tmp_path / "in.yaml").write_text("image: in.pgm\nmode: trinary\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\n"
                                      "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    out = tmp_path / "out"
    result = subprocess.run([sys.executable, str(ROOT / "tools/mapping/tidy_map.py"), "--map", str(tmp_path / "in.yaml"),
                             "--output-dir", str(out)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads((out / "report.json").read_text())["pixels_changed"] == 1
    assert (out / "in.pgm").read_bytes()[-3600:][30 * 60 + 30] == 254
    assert "image: in.pgm" in (out / "in.yaml").read_text()
