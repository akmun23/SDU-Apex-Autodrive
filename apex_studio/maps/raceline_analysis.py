"""Corner, straight and sector analysis of one raceline, and the lap-wise difference of two."""

from __future__ import annotations

from typing import Any

import numpy as np

from apex_studio.core.paths import ApiError
from apex_studio.core.telemetry import columns, number

GRID = 500
SECTORS = 4
THRESHOLDS = {
    "corner_curvature_fraction": 0.35,  # a corner is where |kappa| exceeds this fraction of the peak ...
    "corner_curvature_floor_radpm": 0.1,  # ... but never less than this
    "merge_gap_m": 1.0,
    "hairpin_radius_m": 1.2,
    "kink_length_m": 0.3,
    "brake_acceleration_mps2": -0.5,
}


class Line:
    """Closed raceline arrays at full resolution with the per-segment quantities every analysis needs."""

    def __init__(self, data: dict[str, np.ndarray]):
        self.x, self.y, self.s = data["x"], data["y"], data["s"]
        self.v = data["v"]
        if not np.isfinite(self.v).all() or (self.v <= 0).any():
            raise ApiError(400, "raceline_incomplete", "This raceline has no usable speed profile.")
        closing = float(np.hypot(self.x[0] - self.x[-1], self.y[0] - self.y[-1]))
        self.ds = np.r_[np.diff(self.s), closing]
        self.length = float(self.ds.sum())
        self.dt = self.ds / self.v
        self.lap_time = float(self.dt.sum())
        self.start = np.cumsum(self.ds) - self.ds  # arc length at the start of each segment
        self.kappa = data["kappa"] if np.isfinite(data["kappa"]).all() else self._curvature()
        following = np.r_[self.v[1:], self.v[0]]
        derived = (following**2 - self.v**2) / (2 * np.maximum(self.ds, 1e-9))
        ax = data.get("ax")
        self.long = ax if ax is not None and np.isfinite(ax).all() else derived
        self.lat = self.v**2 * self.kappa

    def _curvature(self) -> np.ndarray:
        heading = np.arctan2(np.r_[np.diff(self.y), self.y[0] - self.y[-1]], np.r_[np.diff(self.x), self.x[0] - self.x[-1]])
        turn = np.angle(np.exp(1j * (np.r_[heading[1:], heading[0]] - heading)))
        return turn / np.maximum(self.ds, 1e-9)

    def at(self, grid: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Periodic linear interpolation of per-point values at arc positions `grid`."""
        return np.interp(grid, np.r_[self.start, self.length], np.r_[values, values[0]])


def corner_runs(magnitude: np.ndarray, ds: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Index runs (inclusive) above the threshold, merged across gaps shorter than merge_gap_m.

    The array is read from its flattest point so a corner is never cut by the start of the list.
    """
    size = len(magnitude)
    shift = int(np.argmin(magnitude))
    above = np.roll(magnitude, -shift) > threshold
    edges = np.flatnonzero(np.diff(np.r_[False, above, False].astype(int)))
    runs = [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]
    rolled = np.roll(ds, -shift)
    merged: list[tuple[int, int]] = []
    for first, last in runs:
        if merged and rolled[merged[-1][1] + 1:first].sum() < THRESHOLDS["merge_gap_m"]:
            merged[-1] = (merged[-1][0], last)
        else:
            merged.append((first, last))
    if len(merged) > 1 and rolled[merged[-1][1] + 1:].sum() + rolled[:merged[0][0]].sum() < THRESHOLDS["merge_gap_m"]:
        merged = [(merged[-1][0], merged[0][1] + size), *merged[1:-1]]  # the cut fell inside a gap between two close runs
    return [((first + shift) % size, (last + shift) % size) for first, last in merged]


def _span(first: int, last: int, size: int) -> np.ndarray:
    return np.arange(first, last + 1) if first <= last else np.r_[np.arange(first, size), np.arange(0, last + 1)]


def analyze(record: dict[str, Any], data: dict[str, np.ndarray]) -> dict[str, Any]:
    line = Line(data)
    size = len(line.s)
    magnitude = np.abs(line.kappa)
    peak = float(magnitude.max())
    threshold = max(THRESHOLDS["corner_curvature_fraction"] * peak, THRESHOLDS["corner_curvature_floor_radpm"])
    runs = corner_runs(magnitude, line.ds, threshold) if peak > threshold else []
    corners = []
    for first, last in runs:
        span = _span(first, last, size)
        top = int(span[np.argmax(magnitude[span])])
        length = float(line.ds[span].sum())
        radius = 1 / magnitude[top]
        corners.append({
            "s_m": number(line.s[top]), "x": number(line.x[top]), "y": number(line.y[top]),
            "start_s_m": number(line.s[first]), "end_s_m": number(line.s[last]), "length_m": number(length),
            "peak_abs_curvature": number(magnitude[top]), "radius_m": number(radius), "side": "left" if line.kappa[top] > 0 else "right",
            "min_speed_mps": number(line.v[span].min()), "entry_speed_mps": number(line.v[first]), "exit_speed_mps": number(line.v[last]),
            "kind": "hairpin" if radius < THRESHOLDS["hairpin_radius_m"] else "kink" if length < THRESHOLDS["kink_length_m"] else "corner",
            "_span": (first, last),
        })
    corners.sort(key=lambda item: item["s_m"])
    straights = []
    for index, corner in enumerate(corners):
        end, following = corner["_span"][1], corners[(index + 1) % len(corners)]["_span"][0]
        if gap := (following - end - 1) % size:
            span = (end + 1 + np.arange(gap)) % size
            straights.append({"s_start_m": number(line.s[span[0]]), "s_end_m": number(line.s[span[-1]]), "length_m": number(line.ds[span].sum()),
                              "max_speed_mps": number(line.v[span].max()), "wraps": bool(span[0] > span[-1])})
    for index, corner in enumerate(corners, 1):
        corner["index"] = index
        del corner["_span"]
    boundaries = line.length * np.arange(SECTORS + 1) / SECTORS
    which = np.minimum(np.searchsorted(boundaries, line.start, side="right") - 1, SECTORS - 1)
    times = np.bincount(which, weights=line.dt, minlength=SECTORS)
    sectors = [{"index": k + 1, "start_m": number(boundaries[k]), "end_m": number(boundaries[k + 1]), "time_s": number(times[k]),
                "mean_speed_mps": number(boundaries[1] / times[k]) if times[k] else None} for k in range(SECTORS)]
    picks = np.linspace(0, size - 1, min(2000, size), dtype=int)
    return {
        "id": record["id"], "name": record["name"], "points": size, "length_m": number(line.length), "lap_time_s": number(line.lap_time),
        "thresholds": {**THRESHOLDS, "corner_curvature_radpm": number(threshold)},
        "corners": corners, "straights": straights, "sectors": sectors,
        "acceleration": {"max_long": number(line.long.max()), "min_long": number(line.long.min()),
                         "max_lat_est": number(np.abs(line.lat).max())},
        "profile": {"lat_acc": columns(line.lat[picks]), "long_acc": columns(line.long[picks]),
                    "brake": [bool(flag) for flag in line.long[picks] < THRESHOLDS["brake_acceleration_mps2"]]},
    }


def _summary(record: dict[str, Any], line: Line) -> dict[str, Any]:
    return {"id": record["id"], "name": record["name"], "length_m": number(line.length), "lap_time_s": number(line.lap_time)}


def compare(first: tuple[dict, dict[str, np.ndarray]], second: tuple[dict, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Both lines on one 500-point arc grid of the first; the second is started at the point nearest the first's start."""
    (record_a, data_a), (record_b, data_b) = first, second
    a = Line(data_a)
    shift = -int(np.argmin(np.hypot(data_b["x"] - a.x[0], data_b["y"] - a.y[0])))
    shifted = {key: np.roll(value, shift) for key, value in data_b.items() if key != "s"}
    ds = np.hypot(np.diff(shifted["x"], append=shifted["x"][0]), np.diff(shifted["y"], append=shifted["y"][0]))
    b = Line({**shifted, "s": np.cumsum(ds) - ds})
    grid = np.linspace(0, a.length, GRID, endpoint=False)
    other = grid * (b.length / a.length)
    start_a, start_b = np.cumsum(a.dt) - a.dt, np.cumsum(b.dt) - b.dt
    time_a = np.interp(grid, np.r_[a.start, a.length], np.r_[start_a, a.lap_time])
    time_b = np.interp(other, np.r_[b.start, b.length], np.r_[start_b, b.lap_time])
    position_a = np.stack([a.at(grid, a.x), a.at(grid, a.y)], axis=1)
    position_b = np.stack([b.at(other, b.x), b.at(other, b.y)], axis=1)
    tangent = np.roll(position_a, -1, axis=0) - np.roll(position_a, 1, axis=0)
    left = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1) / np.maximum(np.hypot(*tangent.T), 1e-12)[:, None]
    offset = np.einsum("ij,ij->i", position_b - position_a, left)
    speed_a, speed_b = a.at(grid, a.v), b.at(other, b.v)
    return {"a": _summary(record_a, a), "b": _summary(record_b, b), "s": columns(grid), "v_a": columns(speed_a), "v_b": columns(speed_b),
            "dv": columns(speed_b - speed_a), "lateral_offset_m": columns(offset), "time_delta_s": columns(time_b - time_a),
            "lap_time_delta_s": number(b.lap_time - a.lap_time), "max_abs_offset_m": number(np.abs(offset).max())}
