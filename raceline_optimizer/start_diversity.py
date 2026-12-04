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
import math
import time

import numpy as np

from spatial_producer_geometry import MapGrid, Source, Spatial, fmt, scout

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


def _scout_with_apex_cost(trace, map_path, margin, reserve, seed, basin, poll, *, extra_cost):
    """Research-only fork of the stock bounded scout; only apex lines use it."""
    src=Source(trace,map_path,margin,reserve);m=18;rng=np.random.default_rng(seed);kn=src.knots(True,m)
    model=Spatial(src,kn,768)
    # This scout owns its freshly loaded grid. Inspect it once per search, not
    # per directional evaluation; arbitrary evaluators may produce hidden NaNs,
    # for which the original ordered minimum is not equivalent to pruning.
    grid=src.grid
    can_bound=(type(grid) is MapGrid and np.isfinite(grid.clearance).all()
               and np.isfinite(grid.origin).all() and np.isfinite(src.yaw).all()
               and np.isfinite([grid.yaw,grid.resolution,margin,reserve]).all()
               and grid.resolution>0)
    checks=[Spatial(src,kn,n,off) for n,off in [(1024,0),(2048,0.5),(4096,0.25)]]
    zero=np.zeros(m); phase=2*np.pi*kn[:-1]/src.length
    first=zero if basin==0 else .024*np.sin(2*phase+basin*1.6)+.02*np.sin(3*phase-basin)
    a=first.copy()
    # Hard fix the reference position at s=0; heading is free for this first-stage design.
    a[0]=0
    base=model.eval(zero,True)
    base_dense=[fmt(t.eval(zero,True)) for t in checks]
    def penalty(coeff):
        value = extra_cost(coeff)
        if not math.isfinite(value) or value < 0.:
            raise ValueError('apex cost must be finite and nonnegative')
        return value
    def objective(coeff,cutoff=np.inf):
        return model._eval(coeff,False,cutoff if can_bound else np.inf) + penalty(coeff)
    # Saved wall-clock progress can differ if a budget expires earlier/later;
    # every completed sweep with a fixed seed has the same selection.
    cost=objective(a);start=time.monotonic(); survivors=[]
    def checkpoint(stage):
        b=model.eval(a,True); dense=[fmt(t.eval(a,True)) for t in checks]
        diag=dict(stage=stage,score=fmt(b),dense=dense,elapsed_s=time.monotonic()-start,evaluations=model.calls)
        if all(x['min_slack_m']>0 for x in dense):
            survivors.append((dense[-1]['proxy_s'] + penalty(a),
                              a.copy(),stage))
        return diag
    diags=[checkpoint('initial')]
    # Multi-point shifts operate on continuous displacement amplitudes, never packet deletion.
    dirs=np.r_[np.eye(m),[(np.roll(np.eye(m)[i],-1)+2*np.eye(m)[i]+np.roll(np.eye(m)[i],1))/2 for i in range(m)],[(np.eye(m)[i]-np.roll(np.eye(m)[i],1)) for i in range(m)]]
    dirs[:,0]=0;dirs=dirs[np.max(np.abs(dirs),axis=1)>0]
    for j,step in enumerate([.025,.018,.012,.008,.005,.003,.0015,.00075]):
        for i in rng.permutation(len(dirs)):
            poll()
            direction=dirs[i]; cand=[]
            cutoff=cost
            for sign in (-1,1):
                u=np.clip(a+sign*step*direction,-.24,.24);c=objective(u,cutoff)
                cand.append((c,u));cutoff=min(cutoff,c)
            best=min(cand,key=lambda z:z[0])
            if best[0]<cost-1e-10:cost,a=best
        diags.append(checkpoint('sweep_'+str(j)))
    if not survivors: survivors=[(base_dense[-1]['proxy_s'],zero,'reference_only')]
    _,selected,stage=min(survivors,key=lambda x:x[0])
    final=checks[-1].eval(selected,True)
    return src, kn, selected, dict(
        reference_dense=base_dense, reference=fmt(base),
        selected_stage=stage, selected_dense=fmt(final), sweeps=diags,
        proven_losers_before_footprint=model.proven_losers,
        interpretation='Surrogate only; not a model lap, certificate or Unity result.',
    )


def apex_lines(trace, map_path, margin, reserve, shifts_m, *, corner_m=None, seed=3261,
               poll=lambda: None, weight=APEX_WEIGHT):
    """Generator lines whose apex sits `shift_m` along the track from the unpinned optimum.

    Returns (corner_m, unpinned apex offset from corner_m, {shift_m: coefficients}).
    The unpinned line uses stock `scout`. The separate research fork adds `weight*(apex-target)^2` to its proxy cost. A shift of 0 is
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
        lines[shift] = _scout_with_apex_cost(trace, map_path, margin, reserve, seed, 0, poll, extra_cost=pin)[2]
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
