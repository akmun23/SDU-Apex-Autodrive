"""Distinct start lines for the same-time spatial stage (source-only, no promotion).

A line is a vector of lateral offsets from the certified parent on a common mesh
of track stations (arc length of the parent). Every comparison here is made at the
same station, never at the same packet index: a line with another speed profile
reaches a given station at another time, and the 25 ms command grid only appears
later, in the unchanged playback and independent validation.

The lines come from the existing generator (`spatial_producer_geometry.scout`).
Its coordinate descent minimizes a proxy lap time, so different starts relax to
the same optimum. `apex_line` keeps one corner's apex at a requested station with
a nonnegative penalty; `select_distinct` keeps the lines that differ most.
"""
from __future__ import annotations

import itertools

import numpy as np

from spatial_producer_geometry import Source, Spatial, scout

KNOTS = 18          # lateral-offset knots, as in the existing generator
APEX_HALF_WIDTH_M = 1.6
APEX_POWER = 6      # |curvature|**power weights the apex centroid
APEX_WEIGHT = 20.   # s/m^2 on the squared apex-position error inside the descent


def ring_delta(model, station_m):
    """Signed station difference from `station_m`, wrapped to the lap."""
    length = model.src.length
    return (model.q-station_m+.5*length) % length-.5*length


def curvature(model, coefficients):
    """Signed curvature of the line at the model's stations (same formula as `Spatial.eval`)."""
    h = (model.B@coefficients)[:, None]
    dh = (model.DB@coefficients)[:, None]
    ddh = (model.DDB@coefficients)[:, None]
    d = model.db+model.dnz*h+model.nz*dh
    dd = model.ddb+model.ddnz*h+2*model.dnz*dh+model.nz*ddh
    return (d[:, 0]*dd[:, 1]-d[:, 1]*dd[:, 0])/np.linalg.norm(d, axis=1)**3


def apex_offset(model, k, corner_m, half_width_m=APEX_HALF_WIDTH_M, power=APEX_POWER):
    """Curvature-weighted apex of one corner, in metres from `corner_m` along the track."""
    delta = ring_delta(model, corner_m)
    weight = np.abs(k)**power*(np.abs(delta) <= half_width_m)
    total = weight.sum()
    if not total > 0.:
        raise ValueError('no curvature inside the corner window')
    return float((delta*weight).sum()/total)


def sharpest_corner(model, k, *, seam_clearance_m=3.):
    """Station of the largest |curvature| that keeps the corner window clear of the seam."""
    seam = np.abs(ring_delta(model, 0.)) > seam_clearance_m+APEX_HALF_WIDTH_M
    if not seam.any():
        raise ValueError('lap too short for a seam-free corner window')
    return float(model.q[np.argmax(np.abs(k)*seam)])


def apex_lines(trace, map_path, margin, reserve, shifts_m, *, corner_m=None, seed=3261,
               poll=lambda: None, weight=APEX_WEIGHT):
    """Generator lines whose apex sits `shift_m` along the track from the unpinned optimum.

    Returns (corner_m, unpinned apex offset from corner_m, {shift_m: coefficients}).
    The unpinned line and every pinned line come from the existing `scout`; a
    pinned run adds `weight*(apex-target)^2` to its proxy cost. A shift of 0 is
    the unpinned line itself. `corner_m` defaults to the parent's sharpest corner
    away from the seam.
    """
    src = Source(trace, map_path, margin, reserve)
    model = Spatial(src, src.knots(True, KNOTS), 768)     # the mesh `scout` descends on
    if corner_m is None:
        corner_m = sharpest_corner(model, curvature(model, np.zeros(KNOTS)))
    _, _, free, _ = scout(trace, map_path, margin, reserve, seed, 0, poll)
    free_apex = apex_offset(model, curvature(model, free), corner_m)
    lines = {}
    for shift in shifts_m:
        if shift == 0.:
            lines[shift] = free
            continue
        target = free_apex+shift
        pin = lambda c, target=target: weight*(apex_offset(model, curvature(model, c), corner_m)-target)**2
        lines[shift] = scout(trace, map_path, margin, reserve, seed, 0, poll, extra_cost=pin)[2]
    return corner_m, free_apex, lines


def profile(model, coefficients):
    """Line on the model's stations: lateral offset from the parent, speed, curvature, proxy time, slack."""
    g = model.eval(coefficients, True)
    return dict(offset_m=model.B@coefficients, speed_mps=g['v'], curvature_pm=g['k'],
                proxy_s=float(g['proxy_s']), min_slack_m=float(g['min_slack_m']))


def separation_m(a, b):
    """Largest lateral gap between two offset profiles at the same station."""
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


def select_distinct(offsets, count, anchor=0):
    """Greedy max-min choice of `count` profiles, starting at `anchor`.

    Each step adds the profile whose smallest station-wise separation from the
    chosen ones is largest; ties go to the lower index.
    """
    offsets = [np.asarray(o) for o in offsets]
    if not 1 <= count <= len(offsets) or not 0 <= anchor < len(offsets):
        raise ValueError('count and anchor must index the candidate offsets')
    chosen = [anchor]
    gap = np.array([separation_m(o, offsets[anchor]) for o in offsets])
    while len(chosen) < count:
        gap[chosen] = -1.
        best = int(np.argmax(gap))
        chosen.append(best)
        gap = np.minimum(gap, [separation_m(o, offsets[best]) for o in offsets])
    return chosen


def distinct_count(items, tolerance_m, distance=separation_m):
    """Largest set of items that are all at least `tolerance_m` apart (exact; for a handful of lines)."""
    far = [[distance(items[i], items[j]) >= tolerance_m for j in range(len(items))] for i in range(len(items))]
    for size in range(len(items), 0, -1):
        if any(all(far[i][j] for i, j in itertools.combinations(group, 2))
               for group in itertools.combinations(range(len(items)), size)):
            return size
    return 0


def corner_row(model, line, corner_m, *, probe_m=2., half_width_m=APEX_HALF_WIDTH_M):
    """Apex, offset and speeds of one line at stations shared by all lines.

    Stations are metres from `corner_m` along the parent's track; `speed_mps` is
    the line's own speed profile, `speed_samples_mps` that profile at -3..3 m.
    """
    delta = ring_delta(model, corner_m)
    at = lambda station: int(np.argmin(np.abs(delta-station)))
    inside = np.abs(delta) <= half_width_m
    k = line['curvature_pm']
    peak = int(np.argmax(np.abs(k)*inside))
    apex = apex_offset(model, k, corner_m, half_width_m)
    return dict(apex_centroid_m=apex, peak_curvature_station_m=float(delta[peak]),
                peak_curvature_pm=float(k[peak]),
                offset_at_apex_mm=1e3*float(line['offset_m'][at(apex)]),
                entry_speed_mps=float(line['speed_mps'][at(-probe_m)]),
                apex_speed_mps=float(line['speed_mps'][inside].min()),
                exit_speed_mps=float(line['speed_mps'][at(probe_m)]),
                speed_samples_mps=[float(line['speed_mps'][at(x)]) for x in range(-3, 4)],
                proxy_s=line['proxy_s'], min_slack_mm=1e3*line['min_slack_m'])
