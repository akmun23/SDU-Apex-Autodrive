"""Finite numeric columns, bounded sampling and recorder-time joins."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError, OverflowError):
        return None


def columns(values: np.ndarray) -> list:
    if values.dtype.kind in "OUS":
        return values.tolist()
    return [float(f"{v:.6g}") if math.isfinite(v) else None for v in values]


def minmax(size: int, limit: int, *signals: np.ndarray) -> np.ndarray:
    """Keep endpoints and bucket extrema across visible numeric signals."""
    if size <= limit:
        return np.arange(size)
    numeric = [signal for signal in signals if signal.dtype.kind in "fiu"]
    if not numeric or limit < 2 + 2 * len(numeric):
        return np.linspace(0, size - 1, limit, dtype=int)
    picks = {0, size - 1}
    edges = np.linspace(1, size - 1, 1 + (limit - 2) // (2 * len(numeric)), dtype=int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        for signal in numeric:
            part = signal[lo:hi]
            valid = np.flatnonzero(np.isfinite(part))
            if len(valid):
                segment = part[valid]
                picks.update((lo + valid[segment.argmin()], lo + valid[segment.argmax()]))
        if not any(np.isfinite(v[lo:hi]).any() for v in numeric):
            picks.add(lo)
    return np.array(sorted(picks), dtype=int)


def nearest(times: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Select the nearest sorted timestamp, preferring the earlier sample at a tie."""
    right = np.minimum(np.searchsorted(times, target), len(times) - 1)
    left = np.maximum(0, right - 1)
    return np.where(target - times[left] <= times[right] - target, left, right)


def sampled_speed(target: np.ndarray, times: np.ndarray, speed: np.ndarray, tolerance: float) -> np.ndarray:
    """Align the magnitude of nearby valid speed samples on the recorder clock."""
    valid = np.isfinite(speed)
    if not valid.any():
        return np.full(len(target), np.nan)
    times, speed = times[valid], speed[valid]
    chosen = nearest(times, target)
    return np.where(np.abs(target - times[chosen]) <= tolerance, np.abs(speed[chosen]), np.nan)


def smoothed_pose_speed(times: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Estimate speed with a centered 250 ms secant over the recorded positions."""
    elapsed = (times - times[0]) / 1e9
    lo, hi = np.maximum(0, elapsed - 0.125), np.minimum(elapsed[-1], elapsed + 0.125)
    dx = np.interp(hi, elapsed, x) - np.interp(lo, elapsed, x)
    dy = np.interp(hi, elapsed, y) - np.interp(lo, elapsed, y)
    return np.divide(np.hypot(dx, dy), hi - lo, out=np.full(len(times), np.nan), where=hi > lo)
