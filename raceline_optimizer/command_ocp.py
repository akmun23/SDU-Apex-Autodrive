"""Optimize periodic states and held commands with the production transition map.

The trial lap duration is fixed to an integer number of 25 ms periods.
The resulting witness requires independent replay; it does not score
closed-loop controller performance.
"""
from __future__ import annotations

import hashlib
import argparse
import ctypes as C
from contextlib import contextmanager
from contextvars import ContextVar
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
import warnings

import casadi as ca
import numpy as np

from scout_dedup import native_backend_identity, prepared_fingerprint
from command_realizability import periodic, time_grid
from map_track import (MapGrid, _FOOTPRINT_LOCAL, _FOOTPRINT_UNSAMPLED_CORRECTION,
                       CLEARANCE_NUMERICAL_TOLERANCE_M, clearance_passes)
from path_frame import path_frame_numpy
from plant_library import SourcePlant
from optimizer_solver import solve_with_controlled_stop


STATE_SCALES = np.array([1., 1., 1., 2., 1., 2., *([150.]*4),
                          .02, 1., .12, 2., .1, 2., .35, *([.04]*4)])
CONTROL_SCALES = np.array([.35, .1])


def periodic_sector_weights(count: int, sectors: int) -> np.ndarray:
    """Smoothly interpolate S cyclic timing knobs across N command intervals."""
    if not isinstance(count, int) or not isinstance(sectors, int) or count < 2 or not 1 <= sectors <= count:
        raise ValueError('bad number of commands or sectors')
    coordinate = np.arange(count, dtype=float)*sectors/count
    base = np.floor(coordinate).astype(int)
    residual = coordinate-base
    weights = np.zeros((count, sectors))
    rows = np.arange(count)
    weights[rows, base % sectors] += 1.-residual
    weights[rows, (base+1) % sectors] += residual
    return weights


def predictor_timing(count: int, fractions, sectors: int = 1):
    """Return time edges in seconds; one sector gives uniform interval durations."""
    values = np.asarray(fractions, dtype=float).reshape(-1)
    if (values.size != sectors or not np.isfinite(values).all()
            or np.any(values < 0.) or np.any(values > 1.)):
        raise ValueError('invalid sector timing decision')
    weights = periodic_sector_weights(count, sectors)
    dt = .024 + .001*(weights @ values)
    edges = np.r_[0., np.cumsum(dt)]
    return dt, edges


def resample_source_time_initialization(states, controls, fractions, sectors=1):
    """Produce an *uncertified* command-grid seed from a variable-time guess.

    Resampling follows the actual cumulative commanded time, not a uniform
    phase approximation. Held controls are selected at the new interval start.
    No source feasibility or periodicity is assumed of the resulting seed.
    """
    states=np.asarray(states,dtype=float)
    controls=np.asarray(controls,dtype=float)
    if (states.ndim!=2 or controls.ndim!=2 or
            controls.shape[0]!=2 or states.shape!=(21, controls.shape[1]+1)
            or not np.isfinite(states).all() or not np.isfinite(controls).all()):
        raise ValueError('invalid source predictor primal')
    count=controls.shape[1]
    _, edges=predictor_timing(count,fractions,sectors)
    lap=float(edges[-1])
    target=int(math.ceil(lap/.025-1.e-9))
    if not 30 <= target < count:
        return None
    query=np.linspace(0.,lap,target+1)
    resampled=np.array([np.interp(query,edges,row) for row in states])
    indices=np.clip(np.searchsorted(edges,query[:-1],side='right')-1,0,count-1)
    held=controls[:,indices].copy()
    # This is a proposed primal, not a physics rollout or certificate.
    return resampled, held, lap


def validate_margin(margin):
    """Require a finite, nonnegative footprint clearance margin in metres."""
    try:
        value = float(margin)
    except (TypeError, ValueError):
        raise ValueError('margin must be finite and nonnegative') from None
    if not math.isfinite(value) or value < 0.:
        raise ValueError('margin must be finite and nonnegative')
    return value


def validate_rear_slip_limit(limit):
    """Absolute, dimensionless WheelHit lateral slip; None disables the bound."""
    if limit is None:
        return None
    try:
        value = float(limit)
    except (TypeError, ValueError):
        raise ValueError('rear slip limit must be finite and positive') from None
    if not math.isfinite(value) or value <= 0.:
        raise ValueError('rear slip limit must be finite and positive')
    return value


def rear_slip_passes(rollout, limit):
    return limit is None or rollout.get('source_tick_rear_slip_validated') is True


def witness_quality(path, report):
    """Comparable quality at a fixed duration, including the periodic input seam.

    Clearance is extra space beyond the verifier's requested footprint margin.
    These metrics rank source witnesses; online MPC trials establish tracking.
    """
    with np.load(path, allow_pickle=False) as data:
        controls = np.asarray(data['controls'], dtype=float)
    changes = controls-np.roll(controls, 1, axis=1)
    margin = (report.get('rollout') or {}).get('minimum_1ms_footprint_slack_m')
    return dict(clearance_slack_m=(float(margin) if margin is not None else None),
        steering_step_rms_rad=float(np.sqrt(np.mean(changes[0]**2))),
        steering_step_max_rad=float(np.max(np.abs(changes[0]))),
        throttle_step_rms=float(np.sqrt(np.mean(changes[1]**2))))


def quality_key(quality):
    """Prefer more clearance, then smoother controls for equal-time witnesses."""
    slack = quality.get('clearance_slack_m')
    # Sub-0.1 mm numerical changes must not outrank a smoother alternative.
    return (round(float(slack)/1.e-4) if slack is not None else -math.inf,
            -quality.get('steering_step_rms_rad', math.inf),
            -quality.get('throttle_step_rms', math.inf))


def iterate_rank(residual, objective):
    """First restore source feasibility, then retain the best feasible objective."""
    if not math.isfinite(residual) or not math.isfinite(objective):
        return (2, math.inf, math.inf)
    return (0, objective, residual) if residual <= 1.e-5 else (1, residual, objective)


def quality_proposal_merit(residual, objective, baseline_objective):
    """Rank bounded exploratory points separately from feasible checkpoints."""
    if (not math.isfinite(residual) or residual > .01 or
            not math.isfinite(objective) or not math.isfinite(baseline_objective)):
        return None
    materiality = 1.e-5*max(1., abs(baseline_objective))
    if objective >= baseline_objective-materiality:
        return None
    return objective+10.*residual


_COMMAND_AUGMENTATION_CHOICES = ('sherman-morrison', 'extended')


def _command_augmentation_option(mode):
    # Omit the stock option rather than changing the effective policy/options
    # or the saved format when trusted callers do not request the experiment.
    if type(mode) is not str or mode not in _COMMAND_AUGMENTATION_CHOICES:
        raise ValueError('unsupported command limited-memory augmentation')
    # Pin CasADi's linear solver and stop IPOPT from reading a local options
    # file, including one created after Python prepared the problem.
    return dict(limited_memory_aug_solver=mode, linear_solver='mumps',
                option_file_name='') if mode == 'extended' else {}


def save_command_checkpoint(path, state, controls, digest, residual, iteration, *,
                            limited_memory_aug_solver='sherman-morrison'):
    """Power-loss-safe primal checkpoint; feasibility must still be checked."""
    save_npz_checkpoint(path, schema='production-command-ocp/v1',
        state=state, controls=controls, dt_s=.025,
        lap_time_s=controls.shape[1]*.025, source_sha256=digest,
        max_constraint_violation=residual, iteration=iteration,
        **_command_augmentation_option(limited_memory_aug_solver))


def save_npz_checkpoint(path, **values):
    temporary = path.with_suffix('.tmp.npz')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(directory)
    finally: os.close(directory)


def save_json_checkpoint(path, value):
    temporary = path.with_suffix('.tmp.json')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(directory)
    finally: os.close(directory)


def production_command_map(repo: Path, build: Path):
    repo, build = Path(repo).resolve(), Path(build).resolve()
    files = [repo/'f1tenth_mpc/src/unity_source_plant.cpp',
             repo/'f1tenth_mpc/src/unity_source_plant_c.cpp',
             repo/'f1tenth_mpc/include/unity_source_plant.hpp',
             repo/'f1tenth_mpc/include/unity_source_plant_c.h',
             Path(__file__).with_name('command_ocp_kernel.cpp')]
    compiler = subprocess.check_output(['g++', '--version'])
    digest = hashlib.sha256(compiler+b'-O3 -ffp-contract=off')
    for path in files: digest.update(path.read_bytes())
    build.mkdir(parents=True, exist_ok=True)
    library = build/f'command_ocp_{digest.hexdigest()[:20]}.so'
    if not library.exists():
        temporary = library.with_suffix(f'.{os.getpid()}.tmp.so')
        subprocess.run(['g++', '-std=c++17', '-O3', '-DNDEBUG',
            '-ffp-contract=off', '-shared', '-fPIC',
            '-I'+str(repo/'f1tenth_mpc/include'),
            str(files[0]), str(files[1]), str(files[4]), '-o', str(temporary)], check=True)
        os.replace(temporary, library)
    return ca.external('sdu_command_step', str(library)), digest.hexdigest()


def load_seed(checkpoint, mesh, audit, count, repo):
    with np.load(checkpoint, allow_pickle=False) as source:
        old = np.asarray(source['state_x'])
        station = np.asarray(source['sample_s'])
        length = float(np.sum(source['phase_lengths_m']))
        lap = float(source['predicted_lap_time_s'])
        throttle = np.asarray(source['throttle_norm']).reshape(-1)
        decisions = np.asarray(source['decision_x'])
    table = np.loadtxt(mesh, delimiter=',')
    if table.shape != (len(station), 7) or not np.allclose(station, table[:, 0], atol=1.e-7):
        raise ValueError('source mesh differs from checkpoint')
    track = SimpleNamespace(count=len(station), s=station, length=length,
                            x=table[:, 1], y=table[:, 2], psi=table[:, 3])
    with np.load(audit, allow_pickle=False) as graph:
        if not np.array_equal(graph['decision_x'], decisions):
            raise ValueError('NLP audit belongs to a different primal')
        clock = time_grid(track, old, lap,
            density=graph['node_time_density_s_per_m'], steps=graph['spatial_steps_m'])
    query = np.arange(count)*lap/count
    fields = np.array([periodic(clock, row, query) for row in old])
    cx, cy, heading = path_frame_numpy(track, station)
    yaw = np.unwrap(heading+old[1])
    winding = round((yaw[-1]-yaw[0])/(2*math.pi))
    if abs(winding) != 1: raise ValueError('initializer does not describe a complete track circuit')
    poses = np.array([periodic(clock, cx-np.sin(heading)*old[0], query),
                      periodic(clock, cy+np.cos(heading)*old[0], query),
                      np.interp(query, clock, np.r_[yaw, yaw[0]+2*math.pi*winding])])
    physical = np.vstack([fields[2:5], fields[5:9], fields[10:16], fields[9], np.zeros((4, count))])
    # Reconcile jounce only for the INITIAL GUESS, not during an NLP rollout.
    # All four histories remain independent physical shooting states.
    plant = SourcePlant(repo, repo/'build_task/source_witness')
    reconcile = plant.lib.unity_source_plant_reconcile_suspension_jounce_c
    reconcile.argtypes = [C.POINTER(C.c_double), C.POINTER(C.c_int)]
    reconcile.restype = C.c_int
    for k in range(count):
        raw = (C.c_double*26)(*physical[:, k], *([0.]*8))
        initialized = C.c_int(0)
        if not reconcile(raw, C.byref(initialized)): raise ValueError('invalid seed jounce')
        physical[14:18, k] = list(raw)[14:18]
    x = np.column_stack([np.vstack([poses, physical]), np.r_[poses[:, 0], physical[:, 0]]])
    x[2, -1] += 2*math.pi*winding
    u = np.vstack([periodic(clock, old[9], query+.5*lap/count),
                   periodic(clock, throttle, query)])
    return x, u, winding, lap


def clearance_interpolant(grid):
    x = (np.arange(grid.image.shape[1])+.5)*grid.resolution
    y = (np.arange(grid.image.shape[0])+.5)*grid.resolution
    return ca.interpolant('command_wall_distance', 'linear', [x, y],
                          grid.clearance[::-1, :].T.ravel(order='F'))


def production_fixed_prefix(repo, build, digest, packed, tick, *, workers=1):
    """Only bind literal integer ticks. A variable-duration derivative is NOT supplied."""
    if not isinstance(tick, int) or not 1 <= tick <= 25:
        raise ValueError('source prefix must be a literal tick in [1,25]')
    library = Path(build).resolve()/f'command_ocp_{digest[:20]}.so'
    prefix = ca.external('sdu_command_prefix', str(library))
    columns = packed.size2()
    inputs = ca.vertcat(packed, ca.DM.ones(1, columns)*(tick*.001))
    return mapped_transition(prefix, columns, workers)(inputs)


def production_rear_slip(build, digest):
    """50 signed slips: RL, RR at each of a packet's 25 literal source ticks."""
    library = Path(build).resolve()/f'command_ocp_{digest[:20]}.so'
    return ca.external('sdu_command_rear_slip', str(library))


def mapped_transition(function, columns, workers):
    if not isinstance(workers, int) or not 1 <= workers <= (os.cpu_count() or 1):
        raise ValueError('workers exceed available CPUs or are invalid')
    return (function.map(columns, 'serial') if workers == 1 else
            function.map(columns, 'thread', workers))


def load_command_seed(path, count):
    with np.load(path, allow_pickle=False) as archive:
        if str(archive['schema'].item()) != 'production-command-ocp/v1':
            raise ValueError('not a production command initializer')
        x, u = np.asarray(archive['state']), np.asarray(archive['controls'])
        if (x.shape != (21, u.shape[1]+1) or u.shape[0] != 2 or
                not np.isfinite(x).all() or not np.isfinite(u).all()
                or float(archive['dt_s']) != .025):
            raise ValueError('malformed command initializer')
    winding = round((x[2, -1]-x[2, 0])/(2*math.pi))
    if abs(winding) != 1: raise ValueError('initializer is not one track circuit')
    if count == u.shape[1]:
        # A clearance-cut restart must preserve shooting states and held commands
        # bit for bit. Resampling loses the saved primal, and floating-point
        # indexing can select the preceding packet at an exact boundary.
        return x.copy(), u.copy(), winding, count*.025
    old_grid = np.linspace(0., 1., x.shape[1])
    query = np.linspace(0., 1., count+1)
    dense_path = path.with_name('source_trace.npz')
    if dense_path.exists():
        with np.load(dense_path, allow_pickle=False) as trace:
            dense = np.asarray(trace['state'])
            if (not np.array_equal(trace['commands'], u) or
                    not np.allclose(dense[:, 0], x[:, 0], atol=1.e-12, rtol=0.) or
                    float(trace['dt_s']) != .001 or dense.shape != (21, u.shape[1]*25+1)):
                raise ValueError('dense initializer trace does not match its command witness')
        # Fast suspension motion between 25 ms nodes is not linear. Sample the
        # already computed 1 ms source history instead of inventing that state.
        old_grid = np.linspace(0., 1., dense.shape[1])
        states = np.array([np.interp(query, old_grid, row) for row in dense])
    else:
        states = np.array([np.interp(query, old_grid, row) for row in x])
    # Held commands stay held in the initializer. The new trial must solve all
    # its dynamics again; changing duration never transfers certification.
    # Integer division gives exact left-closed packet ownership, including
    # shared boundaries when the old and new sample counts have common factors.
    control_index = np.arange(count, dtype=np.int64)*u.shape[1]//count
    controls = u[:, control_index].copy()
    if count != u.shape[1] and dense_path.exists():
        # Use the end rack as the initial held target because a continuously
        # interpolated rack is not a realizable held command. This changes only
        # initialization; the resulting commands still need a solve and replay.
        controls[0] = states[16, 1:]
    return states, controls, winding, u.shape[1]*.025


def shorten_seed_by_packet(path, count, function, workers):
    """Alternative one-packet continuation; no resampling of hidden history.

    Delete one interior shooting node and its preceding held input. All other
    25 ms transitions remain the saved primal; only the bridge across the gap
    needs repair. Select the gap by measured source-map defect, not by a
    guessed speed/steering regime. This is INITIALIZATION, not feasibility.
    """
    with np.load(path, allow_pickle=False) as archive:
        old_count = archive['controls'].shape[1]
    if count != old_count-1:
        raise ValueError('packet shortening requires exactly one fewer interval')
    state, control, winding, lap = load_command_seed(path, old_count)
    predicted = np.asarray(mapped_transition(function, count, workers)(
        np.vstack([state[:, :count], control[:, 1:]])))
    defects = np.max(np.abs((predicted-state[:, 2:])/STATE_SCALES[:, None]), axis=0)
    packet = int(np.argmin(defects))
    print(json.dumps(dict(seed_strategy='drop-one-packet', removed_packet=packet,
        gap_scaled_dynamic_defect=float(defects[packet]),
        source_lap_s=lap, trial_lap_s=count*.025)), flush=True)
    return (np.delete(state, packet+1, axis=1), np.delete(control, packet, axis=1),
            winding, lap)


def seed_dynamic_defect(function, state, controls, workers):
    predicted = np.asarray(mapped_transition(function, controls.shape[1], workers)(
        np.vstack([state[:, :-1], controls])))
    dynamic = float(np.max(np.abs((predicted-state[:, 1:])/STATE_SCALES[:, None])))
    periodic = state[:, -1]-state[:, 0]
    periodic[2] -= round(periodic[2]/(2*math.pi))*2*math.pi
    return max(dynamic, float(np.max(np.abs(periodic/STATE_SCALES))))


def recondition_command_seed(function, state, controls, workers, *, max_laps=12):
    """Initialize fast internal histories with source propagation, not time warping.

    Prescribe ONLY the guessed pose and u/v/r at each node. Propagate wheels,
    rack, heave, attitude and jounce through the new held commands to settle
    their periodic history. This is an initializer with prescribed body motion,
    NOT a recursive motion prediction or feasibility certificate. The NLP still
    optimizes all 21 coordinates and the final replay has no state resets.
    """
    before = seed_dynamic_defect(function, state, controls, workers)
    best, score, carry = state.copy(), before, state[6:, 0].copy()
    laps = 0
    for laps in range(1, max_laps+1):
        trial = state.copy()
        start = carry.copy()
        try:
            for k in range(controls.shape[1]):
                trial[6:, k] = carry
                propagated = np.asarray(function(np.r_[trial[:, k], controls[:, k]])).reshape(-1)
                carry = propagated[6:]
            trial[6:, -1] = carry
            measured = seed_dynamic_defect(function, trial, controls, workers)
        except RuntimeError:
            break  # retain the better finite initializer; no certificate exists
        if math.isfinite(measured) and measured < score:
            best, score = trial, measured
        if np.max(np.abs((carry-start)/STATE_SCALES[6:])) <= 1.e-7:
            break
    return best, dict(source_settling_laps=laps, scaled_defect_before=before,
        scaled_defect_after=score, prescribed_body_initializer=True, source_certified=False)


# Gate the bulk path to the exact stock raster operations. Custom grids and
# functions (including instrumentation) keep their original scalar calls.
_SCALAR_REPLAY_RASTER = (MapGrid.footprint_clearance, MapGrid.distance, MapGrid.world_to_pixel)
_REPLAY_RASTER_BOUND = 1.e100
_REPLAY_RASTER_FOOTPRINT = _FOOTPRINT_LOCAL
_REPLAY_RASTER_PROBES = _FOOTPRINT_LOCAL.copy()
_REPLAY_RASTER_PROBES.flags.writeable = False
_REPLAY_RASTER_PROBE_BYTES = _REPLAY_RASTER_PROBES.tobytes()
_REPLAY_RASTER_CORRECTION = _FOOTPRINT_UNSAMPLED_CORRECTION
_REPLAY_RASTER_NDIMAGE = _SCALAR_REPLAY_RASTER[1].__globals__['ndimage']
_REPLAY_RASTER_INTERPOLATE = _REPLAY_RASTER_NDIMAGE.map_coordinates
_REPLAY_RASTER_TRIG = math.cos, math.sin
_REPLAY_RASTER_SCALAR_ARRAY = np.column_stack, np.min



def _can_batch_replay_wall(grid, margin):
    methods = ('footprint_clearance', 'distance', 'world_to_pixel')
    # A stock bound method still reads module globals at call time. Identity
    # alone is insufficient if an instrumented caller edits probes in place.
    scope = _SCALAR_REPLAY_RASTER[0].__globals__
    probes = scope.get('_FOOTPRINT_LOCAL')
    correction = scope.get('_FOOTPRINT_UNSAMPLED_CORRECTION')
    return (type(grid) is MapGrid
            and scope.get('np') is np and scope.get('math') is math
            and scope.get('ndimage') is _REPLAY_RASTER_NDIMAGE
            and _REPLAY_RASTER_NDIMAGE.map_coordinates is _REPLAY_RASTER_INTERPOLATE
            and math.cos is _REPLAY_RASTER_TRIG[0] and math.sin is _REPLAY_RASTER_TRIG[1]
            and np.column_stack is _REPLAY_RASTER_SCALAR_ARRAY[0]
            and np.min is _REPLAY_RASTER_SCALAR_ARRAY[1]
            and probes is _REPLAY_RASTER_FOOTPRINT
            and probes.shape == _REPLAY_RASTER_PROBES.shape
            and probes.dtype == _REPLAY_RASTER_PROBES.dtype
            and probes.tobytes() == _REPLAY_RASTER_PROBE_BYTES
            and correction is _REPLAY_RASTER_CORRECTION
            and all(getattr(getattr(grid, name), '__func__', None) is stock
                    for name, stock in zip(methods, _SCALAR_REPLAY_RASTER))
            and type(grid.clearance) is np.ndarray and grid.clearance.ndim == 2
            and grid.clearance.dtype == np.dtype(float)
            and type(grid.image) is np.ndarray and grid.image.shape == grid.clearance.shape
            and min(grid.clearance.shape) >= 2
            and type(grid.origin) is np.ndarray and grid.origin.shape == (2,)
            and grid.origin.dtype == np.dtype(float)
            and (np.abs(grid.origin) < _REPLAY_RASTER_BOUND).all()
            and type(grid.resolution) is float and 1.e-100 < grid.resolution < _REPLAY_RASTER_BOUND
            and type(grid.yaw) is float and math.isfinite(grid.yaw)
            and type(margin) is float and abs(margin) < _REPLAY_RASTER_BOUND
            and np.geterr()['under'] == 'ignore'
            and -_REPLAY_RASTER_BOUND < grid.clearance.min()
            and grid.clearance.max() < _REPLAY_RASTER_BOUND)


def _replay_wall_chunk(grid, poses, margin):
    """Same scalar trig and arithmetic order; batch only independent probes."""
    x, y, yaw = np.asarray(poses, dtype=float).T
    c = np.fromiter(map(math.cos, yaw), dtype=float)[:, None]
    s = np.fromiter(map(math.sin, yaw), dtype=float)[:, None]
    pts = _REPLAY_RASTER_PROBES
    wx = x[:, None] + c*pts[:,0] - s*pts[:,1]
    wy = y[:, None] + s*pts[:,0] + c*pts[:,1]
    return grid.distance(np.stack((wx, wy), axis=-1)).min(axis=1)-_REPLAY_RASTER_CORRECTION-margin


def check_full_witness(function, state, controls, grid, margin, *, repo=None, trace_path=None,
                       rear_slip_limit=None):
    rear_slip_limit = validate_rear_slip_limit(rear_slip_limit)
    if rear_slip_limit is not None and repo is None:
        raise ValueError('rear slip certification requires independent source-tick replay')
    predicted = state[:, 0].copy()
    errors, clearance, state_errors = [], [], []
    for k in range(controls.shape[1]):
        predicted = np.asarray(function(np.r_[predicted, controls[:, k]])).reshape(-1)
        errors.append(np.linalg.norm(predicted[:2]-state[:2, k+1]))
        state_errors.append(predicted-state[:, k+1])
        clearance.append(grid.footprint_clearance(*predicted[:3], margin=margin))
    result = dict(full_lap_xy_max_m=float(max(errors)),
        full_lap_xy_endpoint_m=float(errors[-1]),
        minimum_sampled_footprint_slack_m=float(min(clearance)),
        recursive_start_only=True, reset_count=0,
        collision_swept_continuous_certificate=False)
    errors_by_state = np.asarray(state_errors)
    result['recursive_motion_errors'] = {name: dict(
        rmse=float(np.sqrt(np.mean(errors_by_state[:, index]**2))),
        max_abs=float(np.max(np.abs(errors_by_state[:, index]))))
        for name, index in (('yaw_rad', 2), ('u_mps', 3), ('v_com_mps', 4),
            ('yaw_rate_radps', 5), ('wheel_fl_radps', 6), ('wheel_fr_radps', 7),
            ('wheel_rl_radps', 8), ('wheel_rr_radps', 9), ('rack_rad', 16))}
    if repo is not None:
        # Independent 1 ms replay of the SAME fixed controls; inspect the full
        # perimeter at every source tick, not just the 40 Hz shooting nodes.
        plant = SourcePlant(repo, repo/'build_task/source_witness')
        plant.reset(*state[:3, 0], state[3, 0])
        plant.input.state[:18] = state[3:, 0]
        plant.input.suspension_history_initialized = 1
        smallest = float('inf')
        maximum_rear_slip = 0.
        rear_slip_valid = True
        violations, samples = [], []
        worst_sample = None
        # A callback without an output archive still replays and checks every tick.
        trace = [state[:, 0].copy()] if trace_path is not None else None
        batch_wall = _can_batch_replay_wall(grid, margin)

        def record_wall(tick, pose, slack):
            nonlocal smallest, worst_sample, interval_minimum, worst_tick
            x_m, y_m, yaw_rad = pose
            if worst_sample is None or slack < smallest:
                worst_sample = dict(interval=k, tick=tick, slack_m=float(slack),
                    lap_time_s=(k*25+tick)*.001,
                    x_m=float(x_m), y_m=float(y_m), yaw_rad=float(yaw_rad))
            smallest = min(smallest, slack)
            if not clearance_passes(slack):
                samples.append(dict(interval=k, tick=tick, slack_m=float(slack)))
            if slack < interval_minimum: interval_minimum, worst_tick = slack, tick

        def record_chunk(first_tick, poses):
            for tick, (pose, slack) in enumerate(zip(poses, _replay_wall_chunk(grid, poses, margin)),
                                                   start=first_tick):
                record_wall(tick, pose, float(slack))

        for k in range(controls.shape[1]):
            interval_minimum, worst_tick = float('inf'), None
            pending = []
            for tick in range(1, 26):
                current = plant.step(*controls[:, k], duration_s=.001)
                if rear_slip_limit is not None:
                    # Exactly the same tick diagnostic as the optional kernel
                    # trace, independently collected through one-ms calls.
                    rear = np.asarray(current.lateral_slip[2:4], dtype=float)
                    valid = rear.shape == (2,) and np.isfinite(rear).all()
                    rear_slip_valid = bool(rear_slip_valid and valid and
                                           np.all(np.abs(rear) <= rear_slip_limit))
                    if valid:
                        maximum_rear_slip = max(maximum_rear_slip, float(np.max(np.abs(rear))))
                if trace is not None:
                    trace.append(np.r_[current.x, current.y, current.yaw, plant.input.state[:18]])
                pose = current.x, current.y, current.yaw
                if batch_wall and all(type(value) is float
                                      and -_REPLAY_RASTER_BOUND < value < _REPLAY_RASTER_BOUND
                                      for value in pose):
                    pending.append(pose)
                else:
                    # Flush prior ordinary finite samples before the first
                    # unusual pose, then keep legacy per-step calls thereafter.
                    if pending:
                        record_chunk(1, pending)
                        pending.clear()
                    batch_wall = False
                    record_wall(tick, pose, grid.footprint_clearance(*pose, margin=margin))
            if pending:
                record_chunk(1, pending)
            if not clearance_passes(interval_minimum):
                violations.append(dict(interval=k, tick=worst_tick, slack_m=interval_minimum))
        result['minimum_1ms_footprint_slack_m'] = smallest
        if rear_slip_limit is not None:
            result['maximum_1ms_rear_lateral_slip'] = maximum_rear_slip
            result['source_tick_rear_slip_validated'] = rear_slip_valid
        result['independent_1ms_vs_25ms_xy_endpoint_m'] = float(np.hypot(
            plant.state.x-predicted[0], plant.state.y-predicted[1]))
        result['source_tick_perimeter_validated'] = clearance_passes(smallest)
        result['clearance_numerical_tolerance_m'] = CLEARANCE_NUMERICAL_TOLERANCE_M
        result['violating_source_ticks'] = violations
        result['violating_source_samples'] = samples
        result['worst_source_sample'] = worst_sample
        result['clearance_measurement'] = dict(map_resolution_m=float(grid.resolution),
            perimeter_probe_correction_m=float(_FOOTPRINT_UNSAMPLED_CORRECTION),
            source_tick_s=.001, source_model_only=True,
            numerical_tolerance_m=CLEARANCE_NUMERICAL_TOLERANCE_M,
            continuous_intertick_certificate=False)
        if trace_path is not None:
            if trace_path.exists(): raise FileExistsError('source trace already exists')
            np.savez_compressed(trace_path, state=np.asarray(trace).T, dt_s=.001,
                                commands=controls, command_dt_s=.025)
            result['source_trace'] = str(trace_path)
    return result


def source_clearance_refinement(rollout, existing_cuts, count):
    """Worst newly violated literal source tick per interval; never relax margins.

    Already constrained prefixes do not make useful new cuts. If only those
    fail, more identical constraints cannot repair recursive state drift.
    """
    if not math.isfinite(rollout.get('full_lap_xy_max_m', math.inf)) or \
            rollout['full_lap_xy_max_m'] > .05:
        return []
    covered = {tuple(c) for c in existing_cuts}
    base_ticks = {6, 12, 18, 24, 25}
    worst = {}
    for sample in rollout.get('violating_source_samples', rollout.get('violating_source_ticks', [])):
        interval, tick = sample['interval'], sample['tick']
        slack = sample.get('slack_m', -math.inf)
        if (not isinstance(interval, int) or not isinstance(tick, int)
                or not 0 <= interval < count or not 1 <= tick <= 25):
            raise ValueError('invalid source replay clearance cut')
        if (tick in base_ticks or (interval, tick) in covered or clearance_passes(slack)):
            continue
        if interval not in worst or slack < worst[interval]['slack_m']:
            worst[interval] = dict(interval=interval, tick=tick, slack_m=slack)
    return [(i, worst[i]['tick']) for i in sorted(worst)]


def reported_clearance_cuts(report):
    """Prefer explicit missing-tick requests over already constrained worst ticks."""
    requested = report.get('requested_source_clearance_cuts')
    if requested:
        return {tuple(c) for c in requested}
    return {(int(c['interval']), int(c['tick'])) for c in
            (report.get('rollout') or {}).get('violating_source_ticks', [])}


# A freshly authorized repeat may encode the same deterministic CSV payload
# again. Keep only immutable output bytes in a single trusted portfolio scope;
# never reuse verifier state, certificate, receipt, timestamps or output files.
_REFERENCE_EXPORT_BYTES = 16*1024*1024
_REFERENCE_EXPORT_MEMO = ContextVar('source_reference_export_memo',default=None)
_REFERENCE_SIDE_CLEARANCE = MapGrid.side_clearances
_REFERENCE_SAVETXT = np.savetxt
_REFERENCE_SHOWWARNING = warnings.showwarning
_REFERENCE_GETERR = dict(divide='warn',over='warn',under='ignore',invalid='warn')
_REFERENCE_NONFINITE = tuple(sep+token for sep in (b',',b'\n')
                              for token in (b'nan',b'inf',b'-inf'))


@contextmanager
def _portfolio_reference_export_scope():
    token=_REFERENCE_EXPORT_MEMO.set(({},[0],tuple(warnings.filters)))
    try:
        yield
    finally:
        _REFERENCE_EXPORT_MEMO.reset(token)


def _reference_export_key(archive,grid):
    # Raw archive bytes include every member, dtype, shape, memory order and
    # source timing metadata. The raster key describes the effective grid,
    # including YAML-derived origin, resolution, orientation and dimensions.
    raster=grid.clearance
    geometry=np.asarray([grid.resolution,grid.yaw,*grid.origin],dtype='<f8')
    return (hashlib.sha256(archive).digest(),raster.shape,raster.dtype.str,
            hashlib.sha256(raster.tobytes(order='C')).digest(),geometry.tobytes())


def _checked_reference_payload(path,remaining,digest):
    # Bound actual bytes, not a separate stat that can race the read; never
    # admit bytes that don't match what the fresh independent encoder hashed.
    if remaining<=0:return None
    with path.open('rb') as f:raw=f.read(remaining+1)
    if len(raw)>remaining or hashlib.sha256(raw).hexdigest()!=digest:return None
    return raw


def _write_reference_payload(path,payload,digest):
    with path.open('xb') as f:f.write(payload)
    if _checked_reference_payload(path,len(payload),digest) is None:
        raise ValueError(f'fresh reference export changed during write: {path.name}')


def export_reference(trace_path,grid,output):
    memo=_REFERENCE_EXPORT_MEMO.get()
    if (memo is None or np.savetxt is not _REFERENCE_SAVETXT
            or warnings.showwarning is not _REFERENCE_SHOWWARNING
            or tuple(warnings.filters)!=memo[2]
            or np.geterr()!=_REFERENCE_GETERR or np.geterrcall() is not None
            or not _can_batch_replay_wall(grid,.05)
            or getattr(grid.side_clearances,'__func__',None) is not _REFERENCE_SIDE_CLEARANCE):
        return _encode_source_reference(trace_path,grid,output)
    # Bind the encoder and the key to the same exact input archive snapshot.
    archive=trace_path.read_bytes()
    key=_reference_export_key(archive,grid)
    files,charged,_=memo
    entry=files.get(key)
    if entry is not None:
        metadata,csv,witness=entry
        result=json.loads(metadata)
        target=output/'source_command_raceline.csv'
        _write_reference_payload(target,csv,result['sha256'])
        result.update(path=str(target),source_trace=str(trace_path))
        if witness is not None:
            extra=output/'source_command_raceline_with_witness.csv'
            _write_reference_payload(extra,witness,result['source_witness_sha256'])
            result['source_witness_csv']=str(extra)
        return result

    result=_encode_source_reference(trace_path,grid,output,archive=archive)
    # Preserve this encoder's key order in freshly serialized reports,
    # without keeping another attempt's output paths in the payload.
    path_fields={'path','source_trace','source_witness_csv'}
    try:metadata=json.dumps({k:None if k in path_fields else v for k,v in result.items()},
                            allow_nan=False).encode()
    except (TypeError,ValueError):return result
    paths=[(Path(result['path']),result['sha256'])]
    if 'source_witness_csv' in result:
        paths.append((Path(result['source_witness_csv']),result['source_witness_sha256']))
    remaining=_REFERENCE_EXPORT_BYTES-charged[0]-len(metadata)
    encoded=[]
    for path,digest in paths:
        try:raw=_checked_reference_payload(path,remaining,digest)
        except OSError:return result  # no cache admission if exported file is inaccessible
        if raw is None or any(token in raw for token in _REFERENCE_NONFINITE):
            return result
        remaining-=len(raw);encoded.append(raw)
    files[key]=(metadata,encoded[0],encoded[1] if len(encoded)==2 else None)
    charged[0]+=len(metadata)+sum(map(len,encoded))
    return result


def _source_reference_widths(grid, point, heading):
    """Stop each stock reference-width ray after its first occupied sample.

    This is only the lateral-width export. Source-tick footprint/slip replay
    and certification are separate and do not use this function.
    """
    if (len(point) < 128 or type(point) is not np.ndarray or point.dtype != np.float64
            or type(heading) is not np.ndarray or heading.dtype != np.float64
            or point.shape != (len(heading), 2) or heading.ndim != 1
            or np.geterr() != _REFERENCE_GETERR or np.geterrcall() is not None
            or not _can_batch_replay_wall(grid, .05)
            or getattr(grid.side_clearances, '__func__', None) is not _REFERENCE_SIDE_CLEARANCE
            or not np.isfinite(heading).all()
            or not (np.abs(point) < _REPLAY_RASTER_BOUND).all()):
        return grid.side_clearances(point, heading)
    # Identical samples, trig, threshold and arithmetic order to the stock
    # MapGrid.side_clearances default. No binary search: occupancy need not
    # be monotonic. A clear ray still scans all samples, including the last.
    distances = np.arange(0., 3.0+.01, max(.0125, .5*grid.resolution))
    if len(distances) <= 16:
        return grid.side_clearances(point, heading)
    normal = np.column_stack((-np.sin(heading), np.cos(heading)))
    widths = np.full((len(point), 2), distances[-1], dtype=float)
    for start in range(0, len(point), 2048):
        stop = min(start+2048, len(point))
        for column, sign in enumerate((1, -1)):
            rows = np.arange(start, stop)
            for i in range(0, len(distances), 16):
                ds = distances[i:i+16]
                probes = (point[rows, None, :]
                          + sign*ds[None, :, None]*normal[rows, None, :])
                occupied = grid.distance(probes) < .55*grid.resolution
                hit = occupied.any(axis=1)
                if hit.any():
                    widths[rows[hit], column] = ds[np.argmax(occupied[hit], axis=1)]
                    rows = rows[~hit]
                    if not rows.size:
                        break
    return widths


def _encode_source_reference(trace_path, grid, output, *, archive=None):
    """Sample the actual fixed-control source trajectory; no path smoothing.

    The 9-column runtime reference stays separate from the control witness.
    Body-forward speed integral and actual witness duration are distinct.
    """
    with np.load(BytesIO(archive) if archive is not None else trace_path, allow_pickle=False) as trace:
        x = np.asarray(trace['state'])
        dt = float(trace['dt_s'])
        commands = np.asarray(trace['commands']) if 'commands' in trace else None
    xy = x[:2, :-1].T
    ds = np.linalg.norm(np.roll(xy, -1, axis=0)-xy, axis=1)
    if np.any(ds <= 0.) or not np.isfinite(x).all():
        raise ValueError('source reference has nonforward/degenerate geometry')
    station = np.r_[0., np.cumsum(ds)]
    length = station[-1]
    # Keep source-tick positions exactly: no geometric shortening or smoothing
    # after the tight footprint gate has passed.
    query = station[:-1]
    point = xy
    backward = point-np.roll(point, 1, axis=0)
    forward = np.roll(point, -1, axis=0)-point
    chord = backward+forward
    heading = np.unwrap(np.arctan2(chord[:, 1], chord[:, 0]))
    curvature = 2.*(backward[:, 0]*forward[:, 1]-backward[:, 1]*forward[:, 0]) / (
        np.linalg.norm(backward, axis=1)*np.linalg.norm(forward, axis=1)*np.linalg.norm(chord, axis=1))
    speed = np.interp(query, station, np.r_[x[3, :-1], x[3, 0]])
    acceleration = np.interp(query, station, np.r_[np.gradient(x[3, :-1], dt),
                                                   (x[3, 1]-x[3, 0])/dt])
    widths = _source_reference_widths(grid, point, heading)
    # Use actual output chord distances in the runtime's arc coordinate too.
    actual_ds = np.linalg.norm(np.roll(point, -1, axis=0)-point, axis=1)
    actual_s = np.r_[0., np.cumsum(actual_ds)[:-1]]
    path = output/'source_command_raceline.csv'
    np.savetxt(path, np.column_stack([actual_s, point, heading, curvature, speed,
                                    acceleration, widths]), delimiter=',', fmt='%.12g',
        header='s_m,x_m,y_m,psi_rad,kappa_radpm,body_forward_speed_mps,acceleration_mps2,d_left_m,d_right_m')
    result = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        points=len(point), spacing_max_m=float(max(actual_ds)),
        exact_command_lap_s=(x.shape[1]-1)*dt,
        body_forward_reference_integral_s=float(np.sum(2.*actual_ds/(speed+np.roll(speed, -1)))),
        source_trace=str(trace_path), post_export_geometry_smoothing=False,
        speed_mps_range=[float(min(speed)), float(max(speed))],
        unity_validated=False, mpc_validated=False)
    if commands is not None:
        if commands.shape != (2, len(point)//25) or len(point) % 25:
            raise ValueError('source command/reference epochs differ')
        applied = np.repeat(commands, 25, axis=1)
        heading_error = np.arctan2(np.sin(x[2, :-1]-heading), np.cos(x[2, :-1]-heading))
        source_values = np.column_stack([heading_error,
            x[4, :-1]-.15532*x[5, :-1], x[5, :-1], x[16, :-1], applied.T])
        witness_path = output/'source_command_raceline_with_witness.csv'
        np.savetxt(witness_path, np.column_stack([actual_s, point, heading, curvature,
            speed, acceleration, widths, source_values]), delimiter=',', fmt='%.12g',
            header='sdu_apex_source_witness/v1\ns_m,x_m,y_m,psi_rad,kappa_radpm,body_forward_speed_mps,acceleration_mps2,d_left_m,d_right_m,source_heading_error_rad,source_v_rear_mps,source_yaw_rate_radps,source_physical_steering_rad,source_steering_target_rad,source_throttle')
        result['source_witness_csv'] = str(witness_path)
        result['source_witness_sha256'] = hashlib.sha256(witness_path.read_bytes()).hexdigest()
    return result


def inherited_clearance_cuts(seed, map_path, digest, count):
    """Reuse known literal-tick constraints, never transfer a certificate.

    A changed command count/phase must not inherit interval indices blindly.
    Independent reports may retain a hash-linked original-witness reference;
    follow that provenance to recover same-map/source/count cuts. All retained
    cuts are additional exact physical checks; every new witness is replayed.
    """
    if seed is None:
        return []
    expected_map = hashlib.sha256(Path(map_path).read_bytes()).hexdigest()
    current, visited, cuts = Path(seed), set(), set()
    for _ in range(8):
        if current.resolve() in visited or current.name not in ('witness.npz', 'best_iterate.npz'):
            break
        visited.add(current.resolve())
        report_path = current.with_name('report.json')
        if not report_path.exists():
            break
        report = json.loads(report_path.read_text())
        if (report.get('source_plant_sha256') != digest or
                abs(float(report.get('trial_lap_s', 0.))-count*.025) > 1.e-9):
            break
        if report.get('map_sha256') == expected_map:
            for cut in report.get('source_clearance_cuts', []):
                if (isinstance(cut, list) and len(cut) == 2 and
                        all(type(v) is int for v in cut) and 0 <= cut[0] < count and
                        1 <= cut[1] <= 25 and cut[1] not in (6, 12, 18, 24, 25)):
                    cuts.add(tuple(cut))
        original = report.get('original_witness')
        if not original:
            break
        original = Path(original)
        if (not original.is_file() or report.get('original_witness_sha256') !=
                hashlib.sha256(original.read_bytes()).hexdigest()):
            break
        current = original
    return sorted(cuts)


def certify_witness(repo, path, map_path, output, margin=.05, rear_slip_limit=None):
    """Recheck a stored witness using this build; no solve or certificate transfer."""
    margin = validate_margin(margin)
    rear_slip_limit = validate_rear_slip_limit(rear_slip_limit)
    if output.exists(): raise FileExistsError('refusing to overwrite certification')
    with np.load(path, allow_pickle=False) as archive:
        if str(archive['schema'].item()) != 'production-command-ocp/v1':
            raise ValueError('unknown command schema')
        states, controls = np.asarray(archive['state']), np.asarray(archive['controls'])
        if states.shape != (21, controls.shape[1]+1) or controls.shape[0] != 2:
            raise ValueError('invalid command witness dimensions')
        if float(archive['dt_s']) != .025: raise ValueError('unsupported command epoch')
    function, digest = production_command_map(repo, repo/'build_task/command_ocp')
    local = np.asarray(function.map(controls.shape[1], 'serial')(
        np.vstack([states[:, :-1], controls])))
    defect = float(np.max(np.abs((local-states[:, 1:])/STATE_SCALES[:, None])))
    periodic_error = states[:, -1]-states[:, 0]
    winding = round(periodic_error[2]/(2*math.pi))
    periodic_error[2] -= winding*2*math.pi
    periodic_max = float(np.max(np.abs(periodic_error/STATE_SCALES)))
    output.mkdir(parents=True)
    grid = MapGrid.load(map_path)
    rollout = check_full_witness(function, states, controls, grid, margin, repo=repo,
                                trace_path=output/'source_trace.npz', rear_slip_limit=rear_slip_limit)
    if rear_slip_limit is not None:
        # Check the shooting states too: a small permitted dynamics defect
        # must not hide a slip violation in an individual command packet.
        slip = np.asarray(production_rear_slip(repo/'build_task/command_ocp', digest).map(
            controls.shape[1], 'serial')(np.vstack([states[:, :-1], controls])))
        rollout['maximum_shooting_rear_lateral_slip'] = (
            float(np.max(np.abs(slip))) if np.isfinite(slip).all() else None)
        rollout['source_tick_rear_slip_validated'] = bool(
            rear_slip_passes(rollout, rear_slip_limit) and np.isfinite(slip).all()
            and np.all(np.abs(slip) <= rear_slip_limit))
    passed = (abs(winding) == 1 and max(defect, periodic_max) <= 1.e-5
        and rollout['full_lap_xy_max_m'] <= .05 and clearance_passes(rollout['minimum_1ms_footprint_slack_m'])
        and rear_slip_passes(rollout, rear_slip_limit))
    report = dict(schema=1, status='source_witness_passed' if passed else 'no_validated_witness',
        source_plant_sha256=digest, original_witness=str(path),
        map_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
        source_clearance_cuts=[list(c) for c in inherited_clearance_cuts(
            path, map_path, digest, controls.shape[1])],
        original_witness_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        trial_lap_s=controls.shape[1]*.025, max_local_dynamic_defect=defect,
        max_periodicity_defect=periodic_max, rollout=rollout,
        required_margin_m=margin,
        rear_slip_limit=rear_slip_limit,
        clearance_numerical_tolerance_m=CLEARANCE_NUMERICAL_TOLERANCE_M,
        unity_validated=False, mpc_validated=False, runtime_promoted=False)
    np.savez_compressed(output/'witness.npz', schema='production-command-ocp/v1',
        state=states, controls=controls, dt_s=.025, lap_time_s=controls.shape[1]*.025,
        max_constraint_violation=max(defect, periodic_max), source_sha256=digest)
    report['quality'] = witness_quality(output/'witness.npz', report)
    if passed: report['reference_export'] = export_reference(output/'source_trace.npz', grid, output)
    save_json_checkpoint(output/'report.json', report)
    print(json.dumps({key:report[key] for key in ('status', 'trial_lap_s',
        'max_local_dynamic_defect', 'max_periodicity_defect')}), flush=True)
    return report


def command_problem(repo, function, digest, initial_x, initial_u, winding, grid,
                    margin, workers, clearance_cuts=(), *, time_predictor=False,
                    objective_mode='repair', time_sectors=1, rear_slip_limit=None):
    """Shared physical bounds, winding, geometry and wall constraints.

    The optional 24/25 ms chord is a time-search INITIALIZER, never a runtime
    dynamics replacement or a source certificate. Literal-tick map derivatives
    remain valid; no false duration derivative is taken through the C ABI.
    """
    rear_slip_limit = validate_rear_slip_limit(rear_slip_limit)
    if objective_mode not in ('repair', 'clearance', 'smooth'):
        raise ValueError('unknown command objective mode')
    if time_predictor and objective_mode != 'repair':
        raise ValueError('time predictor requires its own time objective')
    count = initial_u.shape[1]
    if not isinstance(time_sectors,int) or not 1 <= time_sectors <= count:
        raise ValueError('invalid sector timing dimension')
    if not time_predictor and time_sectors != 1:
        raise ValueError('sector timing only applies to time prediction')
    wall_distance = clearance_interpolant(grid)
    opti = ca.Opti()
    x, u = opti.variable(21, count+1), opti.variable(2, count)
    scales = ca.repmat(ca.DM(STATE_SCALES), 1, count+1)
    opti.set_linear_scale(x, scales)
    opti.set_linear_scale(u, ca.repmat(ca.DM(CONTROL_SCALES), 1, count))
    opti.set_initial(x, initial_x)
    opti.set_initial(u, initial_u)
    packed = ca.vertcat(x[:, :count], u)
    if rear_slip_limit is not None:
        slip = mapped_transition(production_rear_slip(repo/'build_task/command_ocp', digest),
                                 count, workers)(packed)
        # Two signed inequalities avoid abs/max kinks and smoothing bias.
        # Normalize so IPOPT's feasibility tolerance is relative to the limit.
        opti.subject_to(opti.bounded(-1., ca.vec(slip)/rear_slip_limit, 1.))
    mapped = mapped_transition(function, count, workers)(packed)
    prefix24 = production_fixed_prefix(repo, repo/'build_task/command_ocp', digest,
                                       packed, 24, workers=workers)
    fraction = None
    if time_predictor:
        fraction = opti.variable(time_sectors)
        opti.subject_to(opti.bounded(0., fraction, 1.))
        opti.set_initial(fraction, 1.)  # incumbent is an exact feasible endpoint
        fractions = ca.mtimes(ca.DM(periodic_sector_weights(count,time_sectors)),fraction)
        mapped = prefix24+ca.repmat(fractions.T,21,1)*(mapped-prefix24)
    opti.subject_to(ca.vec((x[:, 1:]-mapped)/scales[:, 1:]) == 0.)
    periodic_delta = x[:, -1]-x[:, 0]
    periodic_delta[2] -= 2*math.pi*winding
    opti.subject_to(periodic_delta/ca.DM(STATE_SCALES) == 0.)
    limit = float('0.52359877559829887308')
    opti.subject_to(opti.bounded(-limit, u[0, :], limit))
    opti.subject_to(opti.bounded(.001, u[1, :], 1.))
    opti.subject_to(opti.bounded(.35, x[3, :], 16.))
    # Numerical/domain guards, NOT claims of physical limits or a global floor.
    opti.subject_to(opti.bounded(-math.pi/3, x[12, :], math.pi/3))
    opti.subject_to(opti.bounded(-math.pi/3, x[14, :], math.pi/3))
    opti.subject_to(opti.bounded(-.1, x[10, :], .1))
    opti.subject_to(opti.bounded(-limit, x[16, :], limit))
    # Keep the ordered one-circuit basin while allowing metre-scale geometry
    # moves. This is a witness polisher, not the unrestricted geometry search.
    opti.subject_to(ca.sum1((x[:2, :]-initial_x[:2, :])**2) <= 4.)
    tangent = np.array([math.cos(initial_x[2, 0]), math.sin(initial_x[2, 0])])
    opti.subject_to(ca.dot(x[:2, 0]-initial_x[:2, 0], tangent) == 0.)
    # Use source prefixes to catch wall-margin violations between 25 ms nodes;
    # linearly interpolated poses can miss the vehicle motion.
    pose_parts = [x[:3, :], *[
        production_fixed_prefix(repo, repo/'build_task/command_ocp', digest, packed,
                                tick, workers=workers)[:3, :]
        for tick in (6, 12, 18)], prefix24[:3, :]]
    for interval, tick in clearance_cuts:
        if not isinstance(interval, int) or not 0 <= interval < count:
            raise ValueError('invalid clearance-cut interval')
        pose_parts.append(production_fixed_prefix(repo, repo/'build_task/command_ocp',
            digest, ca.vertcat(x[:, interval], u[:, interval]), tick)[:3])
    poses = ca.horzcat(*pose_parts)
    pose_count = poses.size2()
    extra_clearance = None
    if objective_mode == 'clearance':
        extra_clearance = opti.variable()
        opti.subject_to(opti.bounded(0., extra_clearance, .10))
        opti.set_initial(extra_clearance, 0.)
    c, s = ca.cos(poses[2, :]), ca.sin(poses[2, :])
    map_c, map_s = math.cos(grid.yaw), math.sin(grid.yaw)
    for along, side in _FOOTPRINT_LOCAL:
        wx = poses[0, :]+along*c-side*s-grid.origin[0]
        wy = poses[1, :]+along*s+side*c-grid.origin[1]
        local = ca.vertcat(map_c*wx+map_s*wy, -map_s*wx+map_c*wy)
        distance = wall_distance.map(pose_count, 'serial')(local)
        opti.subject_to(distance >= margin+_FOOTPRINT_UNSAMPLED_CORRECTION+
                        (extra_clearance if extra_clearance is not None else 0.))
    if time_predictor:
        # This is a LOCAL predictor. Keep its derivatives useful across tire
        # and steering branches rather than taking unrestricted free-time
        # Newton steps from a good witness. Bounds are numerical trust boxes,
        # not vehicle limits; the exact-grid repair retains its original bounds.
        scaled_step = (x-initial_x)/scales
        control_step = (u-initial_u)/ca.repmat(ca.DM(CONTROL_SCALES), 1, count)
        opti.subject_to(opti.bounded(-.25, ca.vec(scaled_step), .25))
        opti.subject_to(opti.bounded(-.25, ca.vec(control_step), .25))
        # Distribute timing gains across sectors; use periodic timing smoothing.
        time_cost=count*.024+.001*ca.sum1(fractions)
        smoothing = 0.
        if time_sectors > 1:
            cyclic = ca.vertcat(fraction[1:], fraction[:1]) - fraction
            smoothing = .00005 * ca.sumsqr(cyclic) / time_sectors
        opti.minimize(time_cost
                      +.01*(ca.sumsqr(scaled_step)+ca.sumsqr(control_step))/count
                      +smoothing)
    elif objective_mode == 'repair':
        # Scale the objective by count/.001 to avoid 1e-6-scale gradients
        # against unit-scale constraints. This positive factor preserves
        # minimizers and relative penalties.
        opti.minimize(ca.sumsqr((x-initial_x)/scales)
                     +ca.sumsqr(u-initial_u)
                     +.1*ca.sumsqr(ca.horzcat(u[:, 1:]-u[:, :-1], u[:, :1]-u[:, -1:])))
    else:
        # Fixed duration is the primary constraint; the seed path and commands
        # must remain free to change during equal-time exploration.
        # Penalize periodic steering/throttle changes, including lap closure.
        # A weak state prior keeps the local numerical problem conditioned;
        # geometry remains free inside the same ordered one-circuit basin.
        changes = ca.horzcat(u[:, 1:]-u[:, :-1], u[:, :1]-u[:, -1:])
        smoothness = (ca.sumsqr(changes[0, :]/.10)+
                      .1*ca.sumsqr(changes[1, :]/.10))/count
        movement = ca.sumsqr((x-initial_x)/scales)/(21*count)
        objective = smoothness+.001*movement
        if extra_clearance is not None:
            objective = -extra_clearance/.05+.02*smoothness+.001*movement
        opti.minimize(objective)
    return opti, x, u, fraction


def solve_witness(*, repo, checkpoint, mesh, audit, map_path, output,
                  count=197, iterations=80, cpu_seconds=120., margin=.05,
                  command_seed=None, workers=8, clearance_cuts=(),
                  shorten_packet=False, stagnation_iterations=0, cancel_requested=None,
                  recondition_seed=False, objective_mode='repair',
                  early_clearance_target_m=None, rear_slip_limit=None,
                  prepared_scout_gate=None, limited_memory_aug_solver='sherman-morrison'):
    augmentation = _command_augmentation_option(limited_memory_aug_solver)
    checkpoint_mode = {'limited_memory_aug_solver': limited_memory_aug_solver} if augmentation else {}
    margin = validate_margin(margin)
    rear_slip_limit = validate_rear_slip_limit(rear_slip_limit)
    if early_clearance_target_m is not None and (
            not math.isfinite(early_clearance_target_m) or
            early_clearance_target_m < 0. or early_clearance_target_m > .10 or
            objective_mode != 'repair'):
        raise ValueError('invalid early certification target for repair objective')
    if output.exists(): raise FileExistsError('refusing to overwrite command OCP')
    output.mkdir(parents=True)
    function, digest = production_command_map(repo, repo/'build_task/command_ocp')
    if shorten_packet:
        if command_seed is None:
            raise ValueError('packet shortening requires a command witness')
        initial_x, initial_u, winding, source_lap = shorten_seed_by_packet(
            command_seed, count, function, workers)
    else:
        initial_x, initial_u, winding, source_lap = (
            load_command_seed(command_seed, count) if command_seed is not None else
            load_seed(checkpoint, mesh, audit, count, repo))
    conditioning = None
    if recondition_seed:
        initial_x, conditioning = recondition_command_seed(function, initial_x, initial_u, workers)
        print(json.dumps(dict(stage='source history initialization', **conditioning)), flush=True)
    grid = MapGrid.load(map_path)
    inherited_cuts = inherited_clearance_cuts(command_seed, map_path, digest, count)
    clearance_cuts = sorted({tuple(c) for c in clearance_cuts} | set(inherited_cuts))
    # A power loss between callback checkpointing and parent-loop restart must
    # not discard the newly measured constraint. Reuse only same-map/source/
    # count/margin requests attached to this exact saved-primal directory.
    pending = Path(command_seed).with_name('clearance_refinement.json') if command_seed else None
    if pending is not None and pending.exists():
        saved = json.loads(pending.read_text())
        if (saved.get('source_plant_sha256') == digest and saved.get('intervals') == count
                and saved.get('map_sha256') == hashlib.sha256(map_path.read_bytes()).hexdigest()
                and saved.get('required_margin_m') == margin):
            clearance_cuts = sorted({tuple(c) for c in clearance_cuts} |
                                    {tuple(c) for c in saved['new_cuts']})
    solver_options = {
        'max_iter': iterations, 'max_cpu_time': cpu_seconds,
        'hessian_approximation': 'limited-memory', 'mu_strategy': 'adaptive',
        'bound_relax_factor': 0.,
        'tol': 1.e-6, 'acceptable_tol': 1.e-5, 'print_level': 5, **augmentation}
    prepared_identity = None
    native_backend = native_backend_identity(ca) if prepared_scout_gate is not None else None
    if native_backend is not None:
        prepared_identity = prepared_fingerprint(initial_x, initial_u, STATE_SCALES,
            CONTROL_SCALES, grid, map_path,
            policy=dict(source_plant=digest, count=count, winding=winding, duration_s=.025,
                        workers=workers, margin_m=margin, rear_slip_limit=rear_slip_limit,
                        cuts=clearance_cuts, objective_mode=objective_mode,
                        early_clearance_target_m=early_clearance_target_m,
                        stagnation_iterations=stagnation_iterations, solver_options=solver_options,
                        native_backend=native_backend))
        if cancel_requested is not None and cancel_requested():
            raise KeyboardInterrupt('scout interrupted before graph construction')
        duplicate_of = prepared_scout_gate(prepared_identity)
        if duplicate_of is not None:
            report = dict(status='duplicate_prepared_scout', duplicate_of=duplicate_of,
                          prepared_scout_identity=prepared_identity, trial_lap_s=count*.025,
                          **augmentation)
            save_json_checkpoint(output/'report.json', report)
            return report
    opti, x, u, _ = command_problem(repo, function, digest, initial_x, initial_u,
                                   winding, grid, margin, workers, clearance_cuts,
                                   objective_mode=objective_mode, rear_slip_limit=rear_slip_limit)
    evaluate_g = ca.Function('command_feasibility', [opti.x], [opti.g])
    evaluate_f = ca.Function('command_objective', [opti.x], [opti.f])
    lower = np.asarray(opti.value(opti.lbg, opti.initial())).reshape(-1)
    upper = np.asarray(opti.value(opti.ubg, opti.initial())).reshape(-1)
    def violation(flat):
        values = np.asarray(evaluate_g(flat)).reshape(-1)
        return float(np.max(np.maximum(np.maximum(lower-values, values-upper), 0.)))
    initial = np.asarray(opti.value(opti.x, opti.initial())).reshape(-1)
    initial_objective = float(evaluate_f(initial))
    print(json.dumps(dict(stage='production-command witness', output=str(output.resolve()), intervals=count,
        trial_lap_s=count*.025, source_lap_s=source_lap, states=21,
        decisions=opti.nx, constraints=opti.ng, initial_residual=violation(initial),
        max_iterations=iterations, cpu_seconds=cpu_seconds, workers=workers,
        objective_scaling_factor=count/.001,
        source_clearance_cuts=len(clearance_cuts),
        inherited_source_clearance_cuts=len(inherited_cuts),
        native_variable_bounds=True,
        objective_mode=objective_mode,
        source_sha256=digest, **augmentation)), flush=True)
    best = [None]
    best_quality_proposal = [None]
    significant = [float('inf'), 0]
    significant_objective = [float('inf')]
    early_verified = [None]
    early_refinement = [None]
    early_checked_iteration = [-40]
    def callback(iteration, getter):
        if cancel_requested is not None and cancel_requested():
            return 'campaign_interrupted'
        if iteration % 5: return
        flat = np.asarray(getter(opti.x)).reshape(-1)
        residual = violation(flat)
        objective = float(evaluate_f(flat))
        print(json.dumps(dict(iteration=int(iteration), trial_lap_s=count*.025,
                               max_constraint_violation=residual,
                               objective=objective, objective_mode=objective_mode)), flush=True)
        if np.isfinite(residual) and np.isfinite(objective) and (
                best[0] is None or iterate_rank(residual, objective) <
                iterate_rank(best[0][2], best[0][3])):
            best[0] = (np.asarray(getter(x)), np.asarray(getter(u)),
                       residual, objective)
            save_command_checkpoint(output/'best_iterate.npz', *best[0][:2],
                                    digest, residual, int(iteration), **checkpoint_mode)
        # The restoration OCP can have a source-certified, materially better
        # checkpoint hundreds of iterations before IPOPT satisfies dual
        # optimality. A newly violated 1ms point must also interrupt this stale
        # NLP: its caller rebuilds with exact prefix constraints at those ticks.
        # Never keep optimizing an objective that cannot see the measured miss.
        if (iteration-early_checked_iteration[0]>=40 and
                0. <= residual <= 1.e-5):
            early_checked_iteration[0]=int(iteration)
            candidate_x=np.asarray(getter(x))
            candidate_u=np.asarray(getter(u))
            periodic=candidate_x[:,-1]-candidate_x[:,0]
            periodic[2]-=winding*2*math.pi
            periodic_scaled=float(np.max(np.abs(periodic/STATE_SCALES)))
            if periodic_scaled<=1.e-5:
                candidate_rollout=check_full_witness(
                    function,candidate_x,candidate_u,grid,margin,repo=repo,
                    rear_slip_limit=rear_slip_limit)
                slack=float(candidate_rollout['minimum_1ms_footprint_slack_m'])
                target=early_clearance_target_m if early_clearance_target_m is not None else 0.
                passed=(candidate_rollout['full_lap_xy_max_m']<=.05 and clearance_passes(slack,target)
                        and rear_slip_passes(candidate_rollout, rear_slip_limit))
                print(json.dumps(dict(event='early_source_checkpoint_gate',
                    iteration=int(iteration), lap_s=count*.025,
                    clearance_slack_m=slack,
                    target_slack_m=target,
                    clearance_numerical_tolerance_m=CLEARANCE_NUMERICAL_TOLERANCE_M,
                    periodic_scaled_defect=periodic_scaled,
                    source_xy_error_m=candidate_rollout['full_lap_xy_max_m'],
                    worst_source_sample=candidate_rollout.get('worst_source_sample'),
                    clearance_measurement=candidate_rollout.get('clearance_measurement'),
                    accepted=passed)),flush=True)
                new_cuts=source_clearance_refinement(candidate_rollout,clearance_cuts,count)
                if new_cuts:
                    # Retain precisely the replayed primal. Restarting from a
                    # different, lower-objective saved point would lose causality.
                    best[0]=(candidate_x,candidate_u,residual,objective)
                    save_command_checkpoint(output/'best_iterate.npz',
                        candidate_x,candidate_u,digest,residual,int(iteration), **checkpoint_mode)
                    early_refinement[0]=dict(iteration=int(iteration),
                        source_plant_sha256=digest,intervals=count,
                        map_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
                        required_margin_m=margin,
                        new_cuts=[list(c) for c in new_cuts],
                        clearance_slack_m=slack,
                        worst_source_sample=candidate_rollout.get('worst_source_sample'),
                        **augmentation)
                    save_json_checkpoint(output/'clearance_refinement.json',early_refinement[0])
                    print(json.dumps(dict(event='source_clearance_refinement_requested',
                        **early_refinement[0])),flush=True)
                    return 'source_clearance_refinement'
                if passed and early_clearance_target_m is not None:
                    # The normal solve_witness post-IPOPT report and export
                    # still reruns the full source verifier. No shortcut is a
                    # substitute for the two independent certification gates.
                    best[0]=(candidate_x,candidate_u,residual,objective)
                    save_command_checkpoint(output/'best_iterate.npz',
                                            candidate_x,candidate_u,
                                            digest,residual,int(iteration), **checkpoint_mode)
                    early_verified[0]=dict(iteration=int(iteration),
                        clearance_slack_m=slack,source_xy_error_m=
                        candidate_rollout['full_lap_xy_max_m'])
                    return 'early_source_checkpoint'
        if objective_mode in ('clearance', 'smooth'):
            merit = quality_proposal_merit(residual, objective, initial_objective)
            if merit is not None and (best_quality_proposal[0] is None or
                    merit < best_quality_proposal[0][0]):
                proposal = (merit, np.asarray(getter(x)),
                            np.asarray(getter(u)), residual, objective,
                            int(iteration))
                best_quality_proposal[0] = proposal
                save_npz_checkpoint(output/'best_quality_proposal.npz',
                    schema='production-command-ocp/v1', state=proposal[1],
                    controls=proposal[2], dt_s=.025,
                    lap_time_s=count*.025, source_sha256=digest,
                    max_constraint_violation=residual, iteration=proposal[5],
                    objective_mode=objective_mode, objective_value=objective,
                    baseline_objective=initial_objective, proposal_merit=merit, **augmentation)
        if residual < significant[0]*.98:
            significant[:] = [residual, int(iteration)]
        if residual <= 1.e-5 and objective < significant_objective[0]-1.e-5*max(
                1., abs(significant_objective[0]) if math.isfinite(significant_objective[0]) else 1.):
            significant_objective[0] = objective
            significant[1] = int(iteration)
        if stagnation_iterations and iteration-significant[1] >= stagnation_iterations:
            return 'objective_stagnation' if residual <= 1.e-5 else 'feasibility_stagnation'
    started = time.monotonic()
    outcome = solve_with_controlled_stop(opti, callback, solver_options, lazy_primal=True)
    error = outcome.error
    # Handle interruption outside CasADi's C++ stack so it cannot be swallowed
    # as another failed solve or a normal search rotation.
    if cancel_requested is not None and cancel_requested():
        raise KeyboardInterrupt('campaign interrupted; durable primal retained')
    stats = opti.stats()
    if augmentation and (outcome.error is not None or
            any(outcome.options.get(key) != value for key, value in augmentation.items()) or
            stats.get('return_status') in ('Invalid_Option', 'Invalid_Problem_Definition',
                                           'Internal_Error')):
        raise RuntimeError('extended MUMPS command solver did not return usable output')
    flat = np.asarray(opti.debug.value(opti.x)).reshape(-1)
    residual = violation(flat)
    objective = float(evaluate_f(flat))
    states, controls = np.asarray(opti.debug.value(x)), np.asarray(opti.debug.value(u))
    if best[0] is not None and (early_refinement[0] is not None or
            iterate_rank(best[0][2], best[0][3]) < iterate_rank(residual, objective)):
        states, controls, residual, objective = best[0]
    rollout = check_full_witness(function, states, controls, grid, margin, repo=repo,
                                trace_path=output/'source_trace.npz', rear_slip_limit=rear_slip_limit)
    passed = (residual <= 1.e-5 and rollout['full_lap_xy_max_m'] <= .05
              and clearance_passes(rollout['minimum_1ms_footprint_slack_m'])
              and rear_slip_passes(rollout, rear_slip_limit))
    save_command_checkpoint(output/'witness.npz', states, controls, digest, residual,
                            int(stats.get('iter_count', -1)), **checkpoint_mode)
    report = dict(schema=1, status='source_witness_passed' if passed else 'no_validated_witness',
        source_plant_sha256=digest, trial_lap_s=count*.025, elapsed_s=time.monotonic()-started,
        required_margin_m=margin,
        rear_slip_limit=rear_slip_limit,
        clearance_numerical_tolerance_m=CLEARANCE_NUMERICAL_TOLERANCE_M,
        initial_residual=violation(initial), last_significant_iteration=significant[1],
        termination_reason=outcome.reason or stats.get('return_status'),
        early_source_checkpoint=early_verified[0],
        source_clearance_refinement=early_refinement[0],
        requested_source_clearance_cuts=(early_refinement[0]['new_cuts']
                                        if early_refinement[0] else []),
        max_constraint_violation=residual, ipopt_status=stats.get('return_status'),
        ipopt_iterations=stats.get('iter_count'), error=error, rollout=rollout,
        controlled_stop_reason=outcome.reason, stop_iteration=outcome.stop_iteration,
        solver_initialization=outcome.initialization,
        ipopt_options=outcome.options, **augmentation,
        native_variable_bounds=outcome.native_bounds,
        jacobian_workers=workers, initializer=str(command_seed or checkpoint),
        objective_scaling_factor=count/.001,
        stagnation_iterations=stagnation_iterations,
        initializer_strategy='drop-one-packet' if shorten_packet else 'resample-or-exact-restart',
        seed_reconditioning=conditioning,
        source_clearance_cuts=[list(item) for item in clearance_cuts],
        objective_mode=objective_mode, objective_value=objective,
        initializer_sha256=hashlib.sha256(Path(command_seed or checkpoint).read_bytes()).hexdigest(),
        map_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
        unity_validated=False, mpc_validated=False, runtime_promoted=False,
        limitations=['Fixed trial duration, not a global minimum-time certificate.',
            'Two-metre ordered initial-geometry basin; free pose on the phase cross-section.',
            'Exact production transition is not Unity private native solver parity.',
            'Perimeter checked at every 1 ms source tick; continuous inter-tick contact and Unity remain unvalidated.'])
    if prepared_identity is not None:
        report['prepared_scout_identity'] = prepared_identity
    elif prepared_scout_gate is not None:
        report['prepared_scout_backend_unverified'] = True
    report['quality'] = witness_quality(output/'witness.npz', report)
    if passed:
        report['reference_export'] = export_reference(output/'source_trace.npz', grid, output)
    save_json_checkpoint(output/'report.json', report)
    print(json.dumps(dict(status=report['status'], trial_lap_s=count*.025,
        iterations=report['ipopt_iterations'], elapsed_s=report['elapsed_s'],
        residual=residual, recursive_xy_max_m=rollout['full_lap_xy_max_m'],
        source_tick_footprint_slack_m=rollout['minimum_1ms_footprint_slack_m'],
        report=str(output/'report.json'))), flush=True)
    return report


def time_prediction_seed(states, controls, fraction, time_sectors=1):
    """Round relaxed timing UP to full packets; never certify interpolation."""
    if time_sectors>1:
        return resample_source_time_initialization(states,controls,fraction,time_sectors)
    fraction=float(np.asarray(fraction).reshape(-1)[0])
    count = controls.shape[1]
    if (states.shape != (21, count+1) or controls.shape[0] != 2 or
            not np.isfinite(states).all() or not np.isfinite(controls).all() or
            not math.isfinite(fraction) or not 0. <= fraction <= 1.):
        raise ValueError('invalid time predictor primal')
    predicted_lap = count*(.024+.001*fraction)
    target = int(math.ceil(predicted_lap/.025-1.e-9))
    if not 30 <= target < count:
        return None
    query = np.linspace(0., 1., target+1)
    grid = np.linspace(0., 1., count+1)
    state = np.array([np.interp(query, grid, row) for row in states])
    held = controls[:, np.arange(target, dtype=np.int64)*count//target].copy()
    return state, held, predicted_lap


def solve_time_predictor(*, repo, command_seed, map_path, output, workers=8,
                         iterations=200, stagnation_iterations=80, margin=.05,
                         cancel_requested=None, resume_checkpoint=None,
                         time_sectors=1, rear_slip_limit=None):
    """Minimum-time predictor followed by an obligatory exact-grid repair.

    Interpolates the fixed 24/25 ms source transition MAPS, not fitted vehicle
    forces. This relaxation has no physical certificate. It makes time, pose,
    hidden states and controls joint decisions from the feasible incumbent.
    Only solve_witness + certify_witness may approve the resampled proposal.
    """
    repo, output, command_seed = map(Path, (repo, output, command_seed))
    margin = validate_margin(margin)
    rear_slip_limit = validate_rear_slip_limit(rear_slip_limit)
    if output.exists():
        raise FileExistsError('refusing to overwrite minimum-time predictor')
    output.mkdir(parents=True)
    function, digest = production_command_map(repo, repo/'build_task/command_ocp')
    with np.load(command_seed, allow_pickle=False) as data:
        count = data['controls'].shape[1]
    initial_x, initial_u, winding, lap = load_command_seed(command_seed, count)
    opti, x, u, fraction = command_problem(repo, function, digest, initial_x, initial_u,
        winding, MapGrid.load(map_path), margin, workers, time_predictor=True,
        time_sectors=time_sectors, rear_slip_limit=rear_slip_limit)
    seed_hash = hashlib.sha256(command_seed.read_bytes()).hexdigest()
    map_hash = hashlib.sha256(Path(map_path).read_bytes()).hexdigest()
    metadata = Path(map_path).with_suffix('.yaml')
    metadata_hash = hashlib.sha256(metadata.read_bytes()).hexdigest() if metadata.exists() else ''
    if resume_checkpoint is not None:
        with np.load(resume_checkpoint, allow_pickle=False) as saved:
            if (str(saved['schema'].item()) != 'source-time-predictor/v1' or
                    str(saved['source_sha256'].item()) != digest or
                    str(saved['seed_sha256'].item()) != seed_hash or
                    str(saved['map_sha256'].item()) != map_hash or
                    str(saved['map_metadata_sha256'].item()) != metadata_hash or
                    saved['state'].shape != initial_x.shape or
                    np.asarray(saved['fraction']).size != time_sectors or
                    (int(saved['time_sectors']) if 'time_sectors' in saved else 1) != time_sectors):
                raise ValueError('time predictor checkpoint contract differs')
            opti.set_initial(x, saved['state'])
            opti.set_initial(u, saved['controls'])
            opti.set_initial(fraction, np.asarray(saved['fraction']).reshape(-1))
    solver_options = {
        'max_iter': iterations, 'hessian_approximation': 'limited-memory',
        'mu_strategy': 'adaptive', 'bound_relax_factor': 0.,
        'tol': 1.e-6, 'acceptable_tol': 1.e-5, 'print_level': 5}
    evaluator = ca.Function('time_predictor_constraints', [opti.x], [opti.g])
    lower = np.asarray(opti.value(opti.lbg, opti.initial())).reshape(-1)
    upper = np.asarray(opti.value(opti.ubg, opti.initial())).reshape(-1)
    def violation(flat):
        values = np.asarray(evaluator(flat)).reshape(-1)
        return float(np.max(np.maximum(np.maximum(lower-values, values-upper), 0.)))
    best, proposals, progress, proposal_progress = [None], {}, [lap, 0], [float('inf')]
    invalid_timing = dict(count=0, last=None)
    def checkpoint(name, candidate, iteration):
        save_npz_checkpoint(output/name, schema='source-time-predictor/v1',
            state=candidate['state'], controls=candidate['controls'], fraction=candidate['fraction'],
            time_sectors=time_sectors,
            lap_time_s=candidate['lap_s'], source_sha256=digest, seed_sha256=seed_hash,
            map_sha256=map_hash, map_metadata_sha256=metadata_hash,
            max_constraint_violation=candidate['residual'], iteration=iteration, source_certified=False)
    def observe(iteration, getter=None, initial=False, terminal=False):
        if cancel_requested is not None and cancel_requested():
            return 'campaign_interrupted'
        if not initial and not terminal and iteration % 5:
            return
        getter = (lambda value: opti.value(value, opti.initial())) if initial else getter or opti.debug.value
        flat = np.asarray(getter(opti.x)).reshape(-1)
        residual = violation(flat)
        theta = np.asarray(getter(fraction),dtype=float).reshape(-1)
        try:
            _,time_edges=predictor_timing(count,theta,time_sectors)
        except ValueError:
            # IPOPT may visit infeasible sector bounds, including at its final
            # iterate. Such a trial is not a usable timing proposal. Do not
            # clip it, weaken the domain check, or crash the whole campaign.
            # Invalid initial/resumed contracts still fail explicitly.
            if initial or theta.size != time_sectors:
                raise
            invalid_timing['count'] += 1
            invalid_timing['last'] = dict(iteration=int(iteration),
                sector_fractions=[float(v) if np.isfinite(v) else None for v in theta])
            print(json.dumps(dict(event='time_predictor_iterate_skipped',
                **invalid_timing['last'], reason='invalid sector timing decision',
                terminal=terminal, source_certified=False)), flush=True)
            return
        duration = float(time_edges[-1])
        rank = (residual > 1.e-4, duration if residual <= 1.e-4 else residual)
        current = dict(state=np.asarray(getter(x)), controls=np.asarray(getter(u)),
                       fraction=theta.copy(), residual=residual, lap_s=duration, rank=rank)
        if np.isfinite(residual) and (best[0] is None or rank < best[0]['rank']):
            best[0] = current
            checkpoint('best_predictor.npz', current, iteration)
        target = int(math.ceil(duration/.025-1.e-9))
        # A useful initial guess need not pass the relaxed NLP's feasibility
        # gate. Preserve shorter iterates for exact-map comparison/repair;
        # never call them source-feasible merely because they improve time.
        if (np.all((0. <= theta) & (theta <= 1.)) and 30 <= target < count
                and np.isfinite(residual)
                and (target not in proposals or residual < proposals[target]['residual'])):
            proposals[target] = current
            checkpoint(f'time_candidate_{target:04d}.npz', current, iteration)
            if residual <= min(c['residual'] for c in proposals.values()):
                checkpoint('best_time_candidate.npz', current, iteration)
        if residual <= 1.e-4 and duration < progress[0]-1.e-5:
            progress[:] = [duration, iteration]
        print(json.dumps(dict(stage='minimum-time predictor', iteration=iteration,
            source_lap_s=lap, predicted_lap_s=duration,
            time_sectors=time_sectors, sector_fraction_min=float(theta.min()),
            sector_fraction_max=float(theta.max()),
            max_constraint_violation=residual, source_certified=False)), flush=True)
        if 30 <= target < count and residual < proposal_progress[0]*.98:
            # Once a whole-packet gain is proposed, allow its feasibility to
            # improve before demanding another fully feasible time iterate.
            proposal_progress[0] = residual
            progress[1] = iteration
        if not initial and not terminal and stagnation_iterations and iteration-progress[1] >= stagnation_iterations:
            return 'time_stagnation'
    print(json.dumps(dict(stage='minimum-time predictor setup', output=str(output.resolve()), intervals=count,
        source_lap_s=lap, initial_residual=violation(
            np.asarray(opti.value(opti.x, opti.initial())).reshape(-1)),
        max_iterations=iterations, workers=workers, time_sectors=time_sectors,
        native_variable_bounds=True,
        source_certified=False)), flush=True)
    observe(0, initial=True)
    started = time.monotonic()
    outcome = solve_with_controlled_stop(opti, observe, solver_options, lazy_primal=True)
    error = outcome.error
    if cancel_requested is not None and cancel_requested():
        raise KeyboardInterrupt('time predictor interrupted; checkpoint retained')
    # Include the terminal iterate even when it is between callback samples.
    observe(int(opti.stats().get('iter_count', 0)), terminal=True)
    candidate = best[0]
    report = dict(status='no_time_proposal', mode=('source-24-25ms-sector-chord/v2'
                  if time_sectors>1 else 'source-24-25ms-chord/v1'),
                  time_sectors=time_sectors,
        source_certified=False, unity_validated=False, runtime_promoted=False,
        required_margin_m=margin,
        rear_slip_limit=rear_slip_limit,
        source_plant_sha256=digest, initializer=str(command_seed),
        predicted_lap_s=candidate['lap_s'] if candidate else lap,
        source_lap_s=lap, max_constraint_violation=candidate['residual'] if candidate else None,
        ipopt_iterations=opti.stats().get('iter_count'), ipopt_status=opti.stats().get('return_status'),
        elapsed_s=time.monotonic()-started, error=error,
        termination_reason=outcome.reason or opti.stats().get('return_status'),
        controlled_stop_reason=outcome.reason, stop_iteration=outcome.stop_iteration,
        solver_initialization=outcome.initialization,
        ipopt_options=outcome.options,
        native_variable_bounds=outcome.native_bounds,
        invalid_timing_iterates=invalid_timing['count'],
        last_invalid_timing=invalid_timing['last'],
        limitation='Interpolated transition predictor only; exact 25ms repair and certification required.')
    comparisons = []
    selected = None
    for target in sorted(proposals):
        point = proposals[target]
        state, held, predicted_lap = time_prediction_seed(
            point['state'],point['controls'],point['fraction'],time_sectors=time_sectors)
        state, conditioning = recondition_command_seed(function, state, held, workers)
        defect = conditioning['scaled_defect_after']
        baseline_x, baseline_u, _, _ = load_command_seed(command_seed, target)
        _, baseline_conditioning = recondition_command_seed(function, baseline_x, baseline_u, workers)
        baseline_defect = baseline_conditioning['scaled_defect_after']
        comparisons.append(dict(intervals=target, exact_initial_dynamic_defect=defect,
            resampled_initial_dynamic_defect=baseline_defect, predictor_residual=point['residual'],
            proposed_conditioning=conditioning, baseline_conditioning=baseline_conditioning))
        if defect < baseline_defect and (selected is None or defect < selected[3]):
            selected = (state, held, predicted_lap, defect, baseline_defect, point['residual'])
    report['initializer_comparisons'] = comparisons
    report['retained_shorter_proposals'] = len(proposals)
    report['proposal_selection_reason'] = (
        'A shorter proposal has lower exact-map initialization defect than plain resampling.'
        if selected is not None else
        'Shorter relaxed proposals did not improve exact-map initialization defect versus resampling.'
        if proposals else
        'No iterate proposed a whole 25 ms packet reduction; the incumbent remains the best feasible predictor.')
    if selected is not None:
        state, held, predicted_lap, defect, baseline_defect, predictor_residual = selected
        seed = output/'proposed_seed.npz'
        save_command_checkpoint(seed, state, held, digest, defect, int(report['ipopt_iterations']))
        report.update(status='uncertified_time_proposal', proposed_seed=str(seed),
            proposed_intervals=held.shape[1], trial_lap_s=held.shape[1]*.025,
            predicted_lap_s=predicted_lap, exact_initial_dynamic_defect=defect,
            resampled_initial_dynamic_defect=baseline_defect, predictor_residual=predictor_residual,
            best_feasible_predictor_residual=report['max_constraint_violation'],
            max_constraint_violation=predictor_residual)
    save_json_checkpoint(output/'report.json', report)
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    for name in ('checkpoint', 'mesh', 'audit', 'map', 'output'):
        parser.add_argument('--'+name, type=Path, required=name in ('map', 'output'))
    parser.add_argument('--command-seed', type=Path,
                        help='Resample an earlier command witness as an uncertified initializer')
    parser.add_argument('--shorten-packet', action='store_true',
                        help='Remove one source-selected packet instead of resampling all hidden history')
    parser.add_argument('--validate-only', action='store_true',
                        help='Recheck --command-seed and export only if source gates pass; no IPOPT')
    parser.add_argument('--time-predictor', action='store_true',
                        help='Minimum-time source-map relaxation; creates an uncertified exact-grid seed')
    parser.add_argument('--resume-predictor', type=Path)
    parser.add_argument('--limited-memory-aug-solver', choices=_COMMAND_AUGMENTATION_CHOICES,
                        help='Opt in to extended IPOPT command-witness linear algebra; default uses stock')
    parser.add_argument('--recondition-seed', action='store_true',
                        help='Initialize internal histories by source propagation before the exact NLP')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--refine-clearance-passes', type=int, default=0,
                        help='Add exact source-tick wall cuts after a failed margin check; bounded extra solves')
    parser.add_argument('--intervals', type=int, default=197)
    parser.add_argument('--iterations', type=int, default=80)
    parser.add_argument('--cpu-seconds', type=float, default=120.)
    parser.add_argument('--margin', type=float, default=.05,
                        help='Additional clearance beyond perimeter-probe geometry, metres (default 0.050)')
    parser.add_argument('--rear-slip-limit', type=float, default=None,
                        help='Absolute rear WheelHit lateral slip at every 1 ms tick (default off)')
    args = parser.parse_args()
    if args.limited_memory_aug_solver is not None and (args.time_predictor or args.validate_only):
        parser.error('--limited-memory-aug-solver only applies to the command-witness solve')
    augmentation = _command_augmentation_option(
        args.limited_memory_aug_solver or 'sherman-morrison')
    selection = {'limited_memory_aug_solver': args.limited_memory_aug_solver} if augmentation else {}
    if args.intervals < 30 or args.iterations < 1 or args.cpu_seconds <= 0:
        parser.error('positive budgets and at least 30 intervals required')
    if args.command_seed is None and not all((args.checkpoint, args.mesh, args.audit)):
        parser.error('provide --command-seed or all of --checkpoint --mesh --audit')
    if args.command_seed is not None and any((args.checkpoint, args.mesh, args.audit)):
        parser.error('choose one initializer source, not both')
    if args.refine_clearance_passes < 0 or args.refine_clearance_passes > 10:
        parser.error('clearance refinement must be in [0,10]')
    if args.output.exists(): parser.error('output already exists')
    if args.time_predictor:
        if args.command_seed is None or args.validate_only or args.shorten_packet:
            parser.error('--time-predictor requires --command-seed and its own output')
        solve_time_predictor(repo=args.repo_root.resolve(), command_seed=args.command_seed,
            map_path=args.map, output=args.output, workers=args.workers,
            iterations=args.iterations, resume_checkpoint=args.resume_predictor,
            margin=args.margin, rear_slip_limit=args.rear_slip_limit)
        return
    if args.validate_only:
        if args.command_seed is None: parser.error('--validate-only requires --command-seed')
        certify_witness(args.repo_root.resolve(), args.command_seed, args.map, args.output,
                        margin=args.margin, rear_slip_limit=args.rear_slip_limit)
        return
    seed, cuts = args.command_seed, set()
    for index in range(args.refine_clearance_passes+1):
        destination = (args.output/f'pass_{index:02d}' if args.refine_clearance_passes
                       else args.output)
        print(json.dumps(dict(clearance_refinement_pass=index, source_cuts=len(cuts))), flush=True)
        report = solve_witness(repo=args.repo_root.resolve(),
            checkpoint=args.checkpoint if seed is None else None,
            mesh=args.mesh if seed is None else None,
            audit=args.audit if seed is None else None,
            map_path=args.map, output=destination,
            count=args.intervals, iterations=args.iterations, cpu_seconds=args.cpu_seconds,
            command_seed=seed, workers=args.workers, clearance_cuts=sorted(cuts),
            recondition_seed=args.recondition_seed and index == 0,
            shorten_packet=args.shorten_packet and index == 0, margin=args.margin,
            rear_slip_limit=args.rear_slip_limit, **selection)
        if args.refine_clearance_passes:
            (args.output/'summary.json').write_text(json.dumps(dict(
                latest_pass=index, latest_report=str(destination/'report.json'),
                status=report['status'], trial_lap_s=report['trial_lap_s'],
                runtime_promoted=False, unity_validated=False, **augmentation), indent=2)+'\n')
        if (report['status'] == 'source_witness_passed' or
                report['max_constraint_violation'] > 1.e-3 or
                report['rollout']['full_lap_xy_max_m'] > .05):
            break
        discovered = {(int(item['interval']), int(item['tick'])) for item in
                      report['rollout']['violating_source_ticks']}
        if not discovered-cuts: break
        cuts.update(discovered)
        seed = destination/'witness.npz'


if __name__ == '__main__':
    main()
