#!/usr/bin/env python3
"""Make a mapped trinary ROS map ready for the optimizer.

Ray-carved and SLAM maps carry single wall pixels in open floor and single free
or unknown pixels inside walls. The optimizer reads every enclosed wall region as
a track island and refuses a map with more than eight, so one stray pixel can
hide the real track. Tidying absorbs such specks: a speck is a connected region
of one cell class (wall, unknown or free) whose area is below a limit in square
metres, and it takes the class most common among its neighbours. Larger regions,
and so every real wall, corridor and island, are never changed.

The mapper saves free_thresh 0.25, which counts the unknown outfield (pixel 205,
probability 0.196) as free space and buries the track in one large free region.
The tidy map sets free_thresh just under the unknown probability, which keeps
unknown cells out of free space.

Example (optimizer environment):
    python f1tenth_planning/map_tools/clean_ros_occupancy_map.py --map live_runs/mapping_x/map.yaml --output-dir /tmp/map_tidy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raceline_optimizer.track.ros_map_io import MAX_YAML, decode_pgm, read_ros_yaml  # noqa: E402

CLASSES = {"wall": 0, "unknown": 205, "free": 254}
# Highest three-decimal threshold under the probability of an unknown pixel, (255 - 205) / 255.
FREE_THRESH = math.floor((255 - CLASSES["unknown"]) / 255 * 1000) / 1000
CONNECTIVITY = np.ones((3, 3), dtype=bool)


def tidy(pixels: np.ndarray, resolution: float, max_area_m2: float) -> tuple[np.ndarray, dict[str, int]]:
    """The map with its specks absorbed, and how many regions each class lost."""
    if set(np.unique(pixels).tolist()) - set(CLASSES.values()):
        raise ValueError("The map must use only the pixel values 0 (wall), 205 (unknown) and 254 (free).")
    limit = max_area_m2 / resolution**2
    tidy_pixels = pixels.copy()
    removed = dict.fromkeys(CLASSES, 0)
    for name, value in CLASSES.items():
        labels, count = ndimage.label(tidy_pixels == value, structure=CONNECTIVITY)
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        boxes = ndimage.find_objects(labels, count)
        for index in np.flatnonzero(areas[1:] < limit) + 1:
            # One pixel of padding contains the whole 8-connected ring.
            window = tuple(slice(max(0, axis.start - 1), min(size, axis.stop + 1))
                           for axis, size in zip(boxes[index - 1], labels.shape))
            region = labels[window] == index
            ring = ndimage.binary_dilation(region, structure=CONNECTIVITY) & ~region
            view = tidy_pixels[window]
            around = view[ring]
            if around.size:
                view[region] = np.bincount(around, minlength=256).argmax()
                removed[name] += 1
    return tidy_pixels, removed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--map", type=Path, required=True, help="ROS map YAML")
    parser.add_argument("--output-dir", type=Path, required=True, help="unused output directory")
    parser.add_argument("--max-area-m2", type=float, default=0.01,
                        help="regions smaller than this are specks (default 0.01, a 10 cm square)")
    args = parser.parse_args()
    if not 0 < args.max_area_m2 < 0.14:
        parser.error("--max-area-m2 must be above 0 and below the 0.14 m² car footprint")
    raw_yaml = args.map.read_bytes()
    if len(raw_yaml) > MAX_YAML:
        parser.error("the map YAML is too large")
    config = read_ros_yaml(raw_yaml)
    source = args.map.parent / config["image"]
    pixels, _ = decode_pgm(source.read_bytes())
    tidy_pixels, removed = tidy(pixels, config["resolution"], args.max_area_m2)
    args.output_dir.mkdir(parents=True)
    height, width = tidy_pixels.shape
    image = f"P5\n{width} {height}\n255\n".encode() + tidy_pixels.tobytes()
    name = args.map.stem
    (args.output_dir / f"{name}.pgm").write_bytes(image)
    config["image"] = f"{name}.pgm"
    config["free_thresh"] = FREE_THRESH
    (args.output_dir / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None))
    report = dict(free_thresh=FREE_THRESH, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  tidy_sha256=hashlib.sha256(image).hexdigest(), max_area_m2=args.max_area_m2,
                  regions_absorbed=removed, pixels_changed=int(np.count_nonzero(pixels != tidy_pixels)))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
