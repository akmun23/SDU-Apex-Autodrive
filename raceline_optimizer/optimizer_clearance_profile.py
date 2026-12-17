"""Distance-weighted clearance reporting on an independently verified trace."""

import numpy as np


def _distance_quantile(clearance, lengths, fraction):
    """Quantile of the piecewise-linear interpolant, weighted by arc length."""
    start = clearance[:-1]
    end = clearance[1:]
    low = np.minimum(start, end)
    high = np.maximum(start, end)
    width = high - low
    nonconstant = width > 0.
    lo, hi = float(np.min(clearance)), float(np.max(clearance))
    target = float(lengths.sum()) * fraction
    for _ in range(40):
        level = (lo + hi) * .5
        portions = (level >= low).astype(float)
        portions[nonconstant] = np.clip(
            (level - low[nonconstant]) / width[nonconstant], 0., 1.)
        if float(lengths @ portions) < target:
            lo = level
        else:
            hi = level
    return hi


def clearance_profile(xy, extra_mm, gate_events):
    """Return canonical 0→1…3→0 sector statistics from verified replay data.

    The full 1 ms trace retains both endpoints. Interpolated gate boundaries
    partition its polyline exactly, including the sector that straddles the
    replay seam. Distance weighting does not reward dwelling on a roomy spot.
    Interpolated clearance is used only for statistics, never for proof.
    """
    xy = np.asarray(xy, dtype=float)
    extra = np.asarray(extra_mm, dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or extra.shape != (len(xy),) or len(xy) < 3
            or not np.isfinite(xy).all() or not np.isfinite(extra).all()):
        raise ValueError('invalid clearance trace')
    n = len(xy) - 1
    samples = np.arange(n+1)
    if len(gate_events) != 4 or {idx for _, idx in gate_events} != set(range(4)):
        raise ValueError('invalid clearance profile gates')
    ticks = [float(tick) for tick, _ in gate_events]
    if (not np.isfinite(ticks).all() or not 0 <= ticks[0] < ticks[-1] < n
            or any(t1 >= t2 for t1, t2 in zip(ticks, ticks[1:]))
            or any(j != (i+1) % 4 for (_, i), (_, j) in zip(gate_events, gate_events[1:]))):
        raise ValueError('invalid signed clearance profile order')
    start = dict((idx, tick) for tick, idx in gate_events)
    sectors = []
    for idx in range(4):
        begin = start[idx]
        end = start[(idx+1) % 4]
        if end <= begin:
            end += n
        # Treat both physical seam endpoints as samples, not an interpolated
        # spatial shortcut (unreset proof permits a small closure tolerance).
        pieces = [(begin, min(end, n))]
        if end > n:
            pieces.append((0., end-n))
        distances = []
        values = []
        for left, right in pieces:
            at = np.r_[left, np.arange(np.floor(left)+1, right), right]
            points = np.column_stack([np.interp(at, samples, col) for col in xy.T])
            dist = np.linalg.norm(np.diff(points, axis=0), axis=1)
            margin = np.interp(at, samples, extra)
            distances.extend(dist)
            values.append(margin)
        length = float(np.sum(distances))
        if length <= 0. or not np.isfinite(length):
            raise ValueError('stationary clearance profile sector')
        def quantile(fraction):
            if len(values) == 1:
                return _distance_quantile(values[0], np.asarray(distances), fraction)
            # Zero-length bridge keeps the two seam samples without adding a
            # fictitious distance or changing their quantile weights.
            union = np.concatenate(values)
            split = np.insert(distances, len(values[0])-1, 0.)
            return _distance_quantile(union, split, fraction)
        sectors.append(dict(sector=idx, length_m=length,
                            min_mm=float(min(np.min(v) for v in values)),
                            p10_mm=quantile(.10), p25_mm=quantile(.25),
                            median_mm=quantile(.50)))
    return dict(sectors=sectors,
                mean_sector_p10_mm=float(np.mean([s['p10_mm'] for s in sectors])))
