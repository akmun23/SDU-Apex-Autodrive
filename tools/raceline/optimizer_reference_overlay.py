"""Bounded, local and read-only geometry comparison. No time alignment or ROS."""
from dataclasses import dataclass
import csv
import math
import os
from pathlib import Path

from apex_studio.bags import BagError, local_file

MAX_BYTES = 4 << 20
MAX_POINTS = 16_384
MAX_COORD_M = 100_000
MAX_SAMPLES = 256


class ReferenceError(ValueError):
    """No usable overlay or summary."""


def bounded_xy(xy):
    return xy is not None and all(math.isfinite(v) and abs(v) <= MAX_COORD_M for v in xy)


class Raceline:
    """Full-resolution closed piecewise-linear reference in meters."""
    def __init__(self, name, xy):
        import numpy as np
        self.name = name
        points = np.array(xy, dtype=float)
        delta = np.roll(points, -1, axis=0) - points
        length = np.hypot(*delta.T)
        keep = length > 1e-10
        if np.count_nonzero(keep) < 3 or len(set(xy)) < 3:
            raise ReferenceError('The CSV must describe a closed circuit with at least three distinct points.')
        self.start = points[keep]
        self.length = length[keep]
        self.unit = delta[keep] / self.length[:, None]
        for arr in (self.start, self.length, self.unit):
            arr.setflags(write=False)
        self.bounds = (min(p[0] for p in xy), max(p[0] for p in xy),
                       min(p[1] for p in xy), max(p[1] for p in xy))
        self.plot_xy = tuple(xy[::max(1, math.ceil(len(xy) / 650))]) + (xy[0],)

    def closest(self, xy):
        if not bounded_xy(xy):
            return None
        import numpy as np
        diff = xy - self.start
        a = np.clip(np.sum(diff * self.unit, axis=1), 0., self.length)
        off = diff - a[:, None] * self.unit
        sq = np.sum(off * off, axis=1)
        ix = int(np.argmin(sq))
        point = self.start[ix] + a[ix] * self.unit[ix]
        return math.sqrt(float(sq[ix])), (float(point[0]), float(point[1]))


def read_raceline(path, cancelled=lambda:False):
    path = Path(os.path.abspath(path))
    if path.suffix.lower() != '.csv':
        raise ReferenceError('Choose a local raceline CSV with s_m,x_m,y_m columns.')
    try:
        with local_file(path, MAX_BYTES) as (f, start):
            raw = f.read(MAX_BYTES + 1)
            if len(raw) != start.st_size:
                raise ReferenceError('Raceline changed during import.')
    except BagError as exc:
        raise ReferenceError('Select a non-symlinked local CSV no larger than 4 MiB; do not edit it during import.') from exc

    try:
        points = []
        columns = None
        last_s = -math.inf
        for line in raw.decode('utf-8-sig').splitlines():
            if cancelled():
                raise ReferenceError('Raceline import cancelled.')
            line = line.strip()
            if not line:
                continue
            if len(line) > 4096:
                raise ReferenceError('Oversized CSV row.')
            if line.startswith('#'):
                if not line[1:].lstrip().startswith('s_m,'):
                    continue
                line = line[1:].strip()
            row = [part.strip() for part in next(csv.reader([line], strict=True))]
            if columns is None:
                if row[:3] != ['s_m', 'x_m', 'y_m'] or len(row) > 32:
                    raise ReferenceError('Expected the repo raceline CSV columns s_m,x_m,y_m at the start of the header.')
                columns = len(row)
                continue
            if len(row) != columns or len(points) >= MAX_POINTS:
                raise ReferenceError('Raceline row width changed or point limit exceeded (16,384).')
            s, x, y = map(float, row[:3])
            if not math.isfinite(s) or s < 0 or s <= last_s or not bounded_xy((x, y)):
                raise ReferenceError('Raceline needs increasing nonnegative s_m and bounded finite x_m/y_m in meters.')
            last_s = s
            points.append((x, y))
    except (UnicodeError, csv.Error, ValueError) as exc:
        if isinstance(exc, ReferenceError):
            raise
        raise ReferenceError('Invalid UTF-8 raceline CSV or numeric coordinates.') from exc
    if len(points) < 3:
        raise ReferenceError('Raceline CSV contains fewer than three points.')
    return Raceline(path.name, points)


@dataclass(frozen=True)
class Comparison:
    used: int
    in_frame: int
    outside_bound: int
    hidden_at_same_time: int
    rms_m: float | None = None
    p95_m: float | None = None
    max_m: float | None = None
    worst_ns: int | None = None


def compare_samples(reference, topic, frame, cancelled=lambda:False):
    # Recorded samples only, uniformly strided by index in this frame, including both ends.
    in_frame = [(i, s) for i, s in enumerate(topic.entries) if s.xy is not None and s.frame == frame]
    valid, outside, hidden = [], 0, 0
    for i, s in in_frame:
        if i+1 < len(topic.entries) and topic.entries[i+1].ns == s.ns:
            # Topic.before resolves duplicate recorder timestamps to the last sample.
            hidden += 1
        elif not bounded_xy(s.xy):
            outside += 1
        else:
            valid.append(s)
    n = min(MAX_SAMPLES, len(valid))
    if not n:
        return Comparison(0, len(in_frame), outside, hidden)
    indices = [i * (len(valid) - 1) // (n - 1) for i in range(n)] if n > 1 else [0]
    measured = []
    for i in indices:
        if cancelled():
            raise ReferenceError('Comparison cancelled.')
        s = valid[i]
        measured.append((reference.closest(s.xy)[0], s.ns))
    ranked = sorted(m for m, _ in measured)
    maximum, ns = max(measured, key=lambda pair: pair[0])
    return Comparison(n, len(in_frame), outside, hidden,
                      math.sqrt(math.fsum(m * m for m in ranked) / n),
                      ranked[math.ceil(0.95 * n) - 1], maximum, ns)
