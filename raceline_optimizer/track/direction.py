"""Known racing directions keyed by canonical raster and metric metadata."""
from __future__ import annotations

import hashlib
import json

COMPETITION_MAP_DIGEST = "74e0df00e96f7b0331b3afc769abd2b189d0f1784b3a7753d2c84ea1a8248faf"
OFFICIAL_DIRECTIONS = {
    # Practice and ICRA reference drives, and the Competition sensor-odometry route report.
    "bd809c67469261d97df3a3b0337ff26a33655dcde7567d07cc51a39c4163c448": "clockwise",
    "993ae3ba28aeeb9e28d06488574f57f53f5256cbe2a2c6e357f7ee85da23559d": "clockwise",
    COMPETITION_MAP_DIGEST: "counterclockwise",
}


def canonical_raster(pixels):
    height, width = pixels.shape
    return f"P5\n{width} {height}\n255\n".encode() + pixels.tobytes()


def map_identity(image, config):
    canonical = (json.dumps(dict(config, image="map.pgm"), sort_keys=True, separators=(",", ":"), allow_nan=False)
                 + "\n").encode()
    return hashlib.sha256(image + b"\0" + canonical).hexdigest()


def require_racing_direction(map_digest, direction):
    known = OFFICIAL_DIRECTIONS.get(map_digest)
    if known is not None and direction != known:
        raise ValueError(f"The approved driving direction for this map is {known}.")
