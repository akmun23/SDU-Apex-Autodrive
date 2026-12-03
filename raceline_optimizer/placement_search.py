"""Bounded same-duration placement, backed by fresh independent source checks."""
from __future__ import annotations

import hashlib
import math
import shutil
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from command_ocp import (certify_witness, save_command_checkpoint, save_json_checkpoint,
                         validate_margin, validate_rear_slip_limit)
from map_track import MapGrid, _FOOTPRINT_UNSAMPLED_CORRECTION
from rigid_pose_polish import footprint_points, transform_pose

MIN_GAIN_M = 1.e-6


def best_placement(grid, trace, margin, *, cancelled=None):
    """Propose a new start-normal offset and yaw; not a certificate."""
    center = trace[:2, 0].copy()
    tangent = np.array([np.cos(trace[2, 0]), np.sin(trace[2, 0])])
    normal = np.array([-tangent[1], tangent[0]])
    current = np.zeros(2)
    limits = np.array([.02, .003])
    step_limits = np.array([.008, .0008])

    def evaluate(q):
        pts = footprint_points(transform_pose(trace, q[0] * normal, q[1], center))
        slack = grid.distance(pts) - _FOOTPRINT_UNSAMPLED_CORRECTION - margin
        return pts, slack

    _, start_slack = evaluate(current)
    initial = float(start_slack.min())
    best = initial
    for _ in range(12):
        if cancelled is not None and cancelled():
            raise KeyboardInterrupt
        pts, slack = evaluate(current)
        active = slack < best + .018
        ref = pts[active]
        step = 1.e-5
        gx = (grid.distance(ref + [step, 0.]) - grid.distance(ref - [step, 0.])) / (2 * step)
        gy = (grid.distance(ref + [0., step]) - grid.distance(ref - [0., step])) / (2 * step)
        rel = ref - (center + current[0] * normal)
        grad = np.column_stack((gx * normal[0] + gy * normal[1],
                                -gx * rel[:, 1] + gy * rel[:, 0]))
        lo = np.maximum(-step_limits, -limits - current)
        hi = np.minimum(step_limits, limits - current)
        fit = linprog([0., 0., -1.], A_ub=np.c_[-grad, np.ones(len(ref))],
                      b_ub=slack[active], bounds=[*zip(lo, hi), (None, None)], method='highs')
        if not fit.success:
            break
        candidate = None
        for alpha in (1., .5, .25, .125):
            q = current + alpha * fit.x[:2]
            _, sample = evaluate(q)
            score = float(sample.min())
            if score > best + 1.e-8 and (candidate is None or score > candidate[0]):
                candidate = score, q
        if candidate is None:
            break
        best, current = candidate
    if best <= initial + MIN_GAIN_M:
        return None
    return current[0] * normal, float(current[1]), center, best


def _extra_clearance(report):
    value = report.get('rollout', {}).get('minimum_1ms_footprint_slack_m')
    return float(value) if value is not None and math.isfinite(float(value)) else -math.inf


def search_certified_placement(*, repo, witness, map_path, output, margin=.05,
                               rear_slip_limit=None, cancel_requested=None,
                               certify=certify_witness):
    """Return a better independently verified same-count witness, or None.

    Only map-frame XY/yaw changes; all held commands and body states carry
    over byte-for-byte. The start cross-section is relative to this parent,
    not a claim about an earlier track or controller frame.
    """
    repo, witness, map_path, output = map(Path, (repo, witness, map_path, output))
    margin = validate_margin(margin)
    rear_slip_limit = validate_rear_slip_limit(rear_slip_limit)
    output.mkdir(parents=True, exist_ok=False)
    # Both replays must see the same map bytes and metric metadata, even if a
    # caller updates its working map while placement is running.
    snapshot = output / 'map' / map_path.name
    snapshot.parent.mkdir()
    shutil.copyfile(map_path, snapshot)
    metadata = map_path.with_suffix('.yaml')
    if metadata.is_file():
        shutil.copyfile(metadata, snapshot.with_suffix('.yaml'))
    map_digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    baseline = certify(repo, witness, snapshot, output / 'baseline',
                       margin=margin, rear_slip_limit=rear_slip_limit)
    if (baseline.get('status') != 'source_witness_passed'
            or baseline.get('map_sha256') != map_digest):
        raise ValueError('placement requires a freshly certified witness on the snapshotted map')
    with np.load(output / 'baseline/witness.npz', allow_pickle=False) as data:
        state, controls = data['state'], data['controls']
        digest = str(data['source_sha256'].item())
        if float(data['dt_s']) != .025 or str(data['schema'].item()) != 'production-command-ocp/v1':
            raise ValueError('unexpected command schema or timestep')
    with np.load(output / 'baseline/source_trace.npz', allow_pickle=False) as data:
        trace = data['state']
        if (float(data['dt_s']) != .001 or trace.shape != (21, controls.shape[1] * 25 + 1)
                or not np.array_equal(data['commands'], controls)
                or not np.allclose(trace[:, 0], state[:, 0], rtol=0., atol=1.e-12)
                or not np.isfinite(trace).all() or digest != baseline.get('source_plant_sha256')):
            raise ValueError('fresh source trace or digest does not match the witness')
    shift = best_placement(MapGrid.load(snapshot), trace, margin, cancelled=cancel_requested)
    if shift is None:
        save_json_checkpoint(output / 'placement.json', dict(status='no_placement_improvement'))
        return None
    translation, theta, center, sampled = shift
    moved = transform_pose(state, translation, theta, center)
    proposal = output / 'proposal.npz'
    save_command_checkpoint(proposal, moved, controls, digest, math.inf, -1)
    if cancel_requested is not None and cancel_requested():
        raise KeyboardInterrupt
    certified = output / 'certified'
    report = certify(repo, proposal, snapshot, certified, margin=margin,
                     rear_slip_limit=rear_slip_limit)
    before, after = _extra_clearance(baseline), _extra_clearance(report)
    accepted = (report.get('status') == 'source_witness_passed'
                and report.get('source_plant_sha256') == digest
                and report.get('map_sha256') == map_digest
                and report.get('trial_lap_s') == baseline.get('trial_lap_s')
                and math.isfinite(before) and after > before + MIN_GAIN_M)
    save_json_checkpoint(output / 'placement.json', dict(status='accepted' if accepted else 'rejected',
        before_slack_m=before if math.isfinite(before) else None,
        after_slack_m=after if math.isfinite(after) else None,
        proposed_slack_m=sampled, translation_xy_m=translation.tolist(), rotation_rad=theta,
        unity_validated=False, runtime_promoted=False))
    return certified / 'witness.npz' if accepted else None
