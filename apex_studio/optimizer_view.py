"""Read-only raceline optimizer observations and public evidence views."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import re
import threading
import time

import numpy as np
from PIL import Image
import yaml

from tools.raceline.clearance import declared_tolerance, NUMERICAL_TOLERANCE_M
from tools.raceline.source_witness_catalog import certified_catalog

from .paths import ApiError, IMAGE_LIMIT, REPO, open_file, read_bounded
from .maps import MAX_CSV, map_image_png, raceline_geometry
from raceline_optimizer.optimizer_export import export_digest, read_export_evidence
from raceline_optimizer.optimizer_session import read_json as read_receipt
from raceline_optimizer.ros_map_io import MAX_PGM, MAX_YAML, decode_pgm, read_ros_yaml


ITERATION = re.compile(
    r'^\s*(\d+)(r?)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+')
TRIAL = re.compile(r'(?:from\d+_)?(\d+)_phase(\d+)_(.+)')
AUTONOMOUS_SCHEMA = 'sdu-apex-autonomous-search/v1'
SPATIAL_SCHEMA = 'sdu-spatial-same-time-proposal/v1'
SPATIAL_PORTFOLIO_SCHEMA = 'sdu-spatial-portfolio/v1'
SESSION_ACTIONS = ('start', 'pause', 'resume')
INPUT_PHASES = {'empty','ready','running','pausing','paused','finished','failed'}
INPUT_STAGES = {'input_ready','starting','source_seed_validation','centerline_and_geometry',
                'periodic_bootstrap','adaptive_minimum_time_search','paused_at_checkpoint',
                'interrupted','plateau','search_domain_reached','no_validated_raceline',
                'engine_failed','seed_rejected','evidence_changed'}


INPUT_DIRECTIONS = ('clockwise', 'counterclockwise')
ROUTE_ID = re.compile(r'[a-f0-9]{64}\Z')
MAX_PREVIEW_ROUTES, MAX_PREVIEW_POINTS = 8, 96


def public_route_preview(preview):
    routes, default = preview['routes'], preview['selected_route_id']
    if not isinstance(routes, (list, tuple)) or len(routes) > MAX_PREVIEW_ROUTES:
        raise ValueError('Invalid route preview')
    public, seen = [], set()
    for route in routes:
        key, rows = route['id'], route['preview']
        length = nonnegative(route.get('length_m'))
        if (not isinstance(key, str) or not ROUTE_ID.fullmatch(key) or key in seen or
                not length or not isinstance(rows,(list,tuple)) or not 3 <= len(rows) <= MAX_PREVIEW_POINTS):
            raise ValueError('Invalid route preview')
        clean = []
        for point in rows:
            if not isinstance(point,(list,tuple)) or len(point) != 2:
                raise ValueError('Invalid route preview point')
            xy = [finite(x) for x in point]
            if any(x is None or abs(x) > 1e5 for x in xy):
                raise ValueError('Invalid route preview point')
            clean.append(xy)
        public.append(dict(id=key, length_m=length, preview=clean))
        seen.add(key)
    # An ambiguous map must never inherit an automatic selection.
    return dict(routes=public,
                selected_route_id=public[0]['id'] if len(public)==1 and default==public[0]['id'] else None)


def public_inputs(status):
    phase, revision, mode = status['phase'], status['id'], status['mode']
    if (phase not in INPUT_PHASES or status.get('source_only') is not True
            or ((revision is None or mode is None) and phase != 'empty')
            or (phase == 'empty' and (revision is not None or mode is not None))
            or (revision is not None and not re.fullmatch('[a-f0-9]{32}', revision))
            or mode not in (None, 'cold', 'seeded')):
        raise ValueError('Invalid input campaign status')
    actions = status['actions']
    if not isinstance(actions, (tuple,list)):
        raise ValueError('Invalid input campaign capabilities')
    stage = status.get('stage')
    times = status.get('milestones_wall_s') or {}
    if not isinstance(times, dict):
        raise ValueError('Invalid milestone values')
    best = nonnegative(status.get('best_lap_s'))
    route = status.get('selected_route_id')
    if not isinstance(route, str) or not ROUTE_ID.fullmatch(route):
        route = None
    direction = status.get('direction')
    if direction not in INPUT_DIRECTIONS or route is None:
        direction = None
    practice = status.get('practice_reference') is True and direction == 'clockwise'
    reference_keys = ('within_1pct','within_one_hold','match_4_800') if practice else ()
    outcome = status.get('search_outcome')
    code = outcome.get('code') if isinstance(outcome, dict) else None
    if code not in ('budget_limit_reported', 'interrupted_unknown', 'outcome_unverified',
                    'no_validated_lap', 'configured_boundary'):
        code = None
    return dict(configured=True, phase=phase, mode=mode, id=revision, outcome=code,
                selected_route_id=route, direction=direction, practice_reference=practice,
                actions=[name for name in SESSION_ACTIONS if name in actions and
                         (name!='start' or (direction is not None and phase=='ready'))],
                best_lap_s=best, best_reserve_m=finite(status.get('best_reserve_m')) if best else None,
                milestones_wall_s={k:nonnegative(times.get(k)) for k in
                    ('first_valid',*reference_keys)},
                source_only=True, stage=stage if stage in INPUT_STAGES else None,
                can_create=status.get('can_create') is True)


@lru_cache(maxsize=1)
def session_backend():
    # Load the exact sibling implementation for both direct CLI and package
    # execution, without resolving a random module from the environment.
    from importlib.util import module_from_spec, spec_from_file_location
    path = REPO/'raceline_optimizer/optimizer_session.py'
    spec = spec_from_file_location('_sdu_dashboard_optimizer_session', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Local optimizer backend is unavailable')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def nonnegative(value):
    number = finite(value) if not isinstance(value, bool) else None
    return number if number is not None and number >= 0 else None


def candidate_acceptance(checkpoint, replay, report, *, predicting=False, margin=.05, archived=False):
    """Explain current-solve gates without borrowing the incumbent's certificate.

    An early replay checks its own iterate, not necessarily best_iterate.npz.
    Missing measurements stay pending; a small NLP residual proves no wall gap.
    """
    checkpoint, report = checkpoint or {}, report or {}
    residual = finite(report.get('max_constraint_violation', checkpoint.get('residual')))
    if residual is None and archived:
        defects = [finite(report.get(key)) for key in ('max_local_dynamic_defect', 'max_periodicity_defect')]
        if all(value is not None for value in defects):
            residual = max(defects)
    threshold = 1.e-4 if predicting else 1.e-5
    gates = []

    def gate(ident, label, value, limit, comparison='<=', unit='', detail='', tolerance_m=0.):
        value = finite(value)
        passed = value <= limit if value is not None and comparison == '<=' else (
            value >= limit-tolerance_m if value is not None else None)
        gates.append(dict(id=ident, label=label, status=(
            'pending' if passed is None else 'passed' if passed else 'failed'),
            value=value, limit=limit, comparison=comparison, unit=unit, detail=detail,
            tolerance_m=tolerance_m))

    gate('constraints', 'Relaxed predictor constraints' if predicting else 'Model constraints',
         residual, threshold,
         detail=('Completed selected witness' if report else
                 f"Saved checkpoint, iteration {checkpoint.get('iteration', 'unknown')}"))
    if predicting:
        return dict(status='initializer_only', gates=gates,
            summary='Predictor only: even passing relaxed constraints cannot certify a raceline. Exact-grid repair and source replay are required.',
            checkpoint_iteration=checkpoint.get('iteration'), replay_iteration=None,
            replay_matches_checkpoint=False)

    rollout = report.get('rollout') or {}
    origin = 'Completed selected witness' if rollout else (
        f"Latest early replay, iteration {replay.get('iteration')}" if replay else 'No current-solve replay recorded')
    replay_iteration = replay.get('iteration') if replay and not rollout else None
    sample = (dict(clearance_slack_m=rollout.get('minimum_1ms_footprint_slack_m'),
                   source_xy_error_m=rollout.get('full_lap_xy_max_m'),
                   periodic_scaled_defect=report.get('max_periodicity_defect'))
              if rollout else replay or {})
    gate('closure', 'Periodic lap closure', sample.get('periodic_scaled_defect'),
         1.e-5, detail=origin)
    if rollout and finite(report.get('max_constraint_violation')) is not None:
        # A completed OCP residual already includes its periodic equalities;
        # it is not a separate measured closure error, so invent no value.
        if gates[-1]['value'] is None:
            gates[-1].update(status='passed' if residual <= 1.e-5 else 'failed',
                             detail='Included in completed model-constraint check')
    gate('drift', 'Full-lap recursive XY drift', sample.get('source_xy_error_m'),
         .05, unit='m', detail=origin)
    extra = finite(sample.get('clearance_slack_m'))
    target = finite(sample.get('target_slack_m')) or 0.
    tolerance=(declared_tolerance(report if report else replay)
               if report or replay else NUMERICAL_TOLERANCE_M)
    gate('clearance', 'Conservative map clearance (1 ms)',
         None if extra is None else margin+extra, margin+target,
         comparison='>=', unit='m', detail=origin, tolerance_m=tolerance or 0.)
    if tolerance is None:
        gates[-1].update(status='failed',detail=origin+'; invalid declared numerical tolerance')
    elif extra is not None:
        # Match the verifier's raw-slack comparison even on the tolerance boundary.
        gates[-1]['status']='passed' if extra>=target-tolerance else 'failed'
    # A solve report is a preliminary source gate, not the separately exported
    # campaign certificate. Do not mark that later stage complete prematurely.
    gates.append(dict(id='archive', label='Independent certificate and archive',
        status='passed' if archived else 'pending', value=None, limit=None, comparison=None, unit='',
        detail='Independent source certificate and route proof verified' if archived else
        'Runs after solve completion; no current-solve export confirmed here'))
    failures = []
    for g in gates:
        if g['status'] != 'failed':
            continue
        text = g['label']
        if g['id'] == 'clearance':
            miss = g['limit']-g['value']
            scale, unit = ((1.e3, 'mm') if miss >= 1.e-3 else
                           (1.e6, 'µm') if miss >= 1.e-6 else
                           (1.e9, 'nm') if miss >= 1.e-9 else (1.e12, 'pm'))
            text += f" (short by {miss*scale:.2f} {unit})"
        failures.append(text)
    if failures:
        summary = 'Not accepted: '+', '.join(failures)+'.'
    elif archived:
        summary = 'Independent source certificate and route proof verified.'
    elif any(g['status']=='pending' for g in gates[:-1]):
        summary = 'Not accepted yet: replay/closure checks are still pending for this solve.'
    else:
        summary = 'Source checks passed; independent certification and archiving are still pending.'
    return dict(status='blocked' if failures else 'verified' if archived else 'pending', summary=summary, gates=gates,
                measurement=(rollout.get('clearance_measurement') if rollout else
                             (replay or {}).get('clearance_measurement')),
                clearance_numerical_tolerance_m=tolerance,
                checkpoint_iteration=checkpoint.get('iteration'), replay_iteration=replay_iteration,
                replay_matches_checkpoint=(replay_iteration is not None and
                    replay_iteration == checkpoint.get('iteration')))


def describe_solve(solver, active, acceptance, points, checkpoint, report, iteration):
    """Separate the optimization goal from evidence about particular iterates.

    Feasibility is not optimality. Only compare objective values from this
    solve's unscaled callbacks; IPOPT's displayed objective may be scaled.
    """
    mode = 'time' if active.get('time_predictor') else solver.get('objective_mode')
    lap = finite(active.get('trial_lap_s'))
    quality = mode in ('clearance', 'smooth')
    label, goal = {
        'clearance': ('Increase wall clearance',
                      'Increase minimum wall clearance; command smoothness is secondary.'),
        'smooth': ('Smooth steering and throttle',
                   'Reduce steering and throttle changes while retaining model feasibility.'),
        'time': ('Explore a shorter lap time',
                 'Optimize lap duration; this predictor still needs exact-command repair and replay.'),
        'repair': ('Find a model-feasible trajectory',
                   'Repair the trajectory at the requested duration and clearance.'),
    }.get(mode, ('Preparing the next solve', 'Waiting for this solve\'s objective to be reported.'))
    if mode == 'repair' and active.get('strategy') == 'adaptive':
        label = 'Repair an alternative corner trajectory'
        goal = 'Make the adaptive corner candidate feasible, including the added 1 ms wall checks.'
    elif mode == 'repair' and active.get('strategy') == 'proposal_restoration':
        label = 'Restore an improved quality proposal'
        goal = 'Restore model feasibility for an exploratory clearance or smoothness proposal.'
    elif mode == 'repair' and active.get('strategy') == 'margin':
        label = 'Increase verified wall clearance'
        requested = finite(active.get('margin'))
        goal = ('Meet a stronger full-lap wall-clearance target'+
                (f' of {requested*1000:.3f} mm.' if requested is not None else '.'))
    fixed_duration = quality or (mode == 'repair' and 'index' in active)
    if lap is not None:
        goal = (f'Fixed lap time: {lap:.3f} s. ' if fixed_duration else
                f'Current trial: {lap:.3f} s. ')+goal
    why = ('Passing feasibility does not finish this task: the solver is searching for a better '
           'objective at the same lap time, not trying to make the starting point pass again.'
           if quality else 'A small model residual alone does not prove the full replay will pass.')
    if mode:
        why += (' The solve ends on convergence, configured stagnation or iteration limits, '
                'or an explicit replay/refinement interruption.')
    if mode == 'repair' and active.get('strategy') == 'margin':
        why = ('This continuation step stops when the stronger target passes full source replay. '
               'Independent certification must then confirm the extra clearance before archiving it.')
    if report:
        why = 'Solve finished. The selected result must still be independently certified and archived.'

    checkpoint = checkpoint or {}
    saved = checkpoint.get('iteration')
    replay = acceptance.get('replay_iteration')
    evidence = (f'Live iteration: {iteration if iteration is not None else "not reported"}. '
                f'Saved checkpoint: {saved if saved is not None else "none"}. '
                f'Latest source replay: {replay if replay is not None else "none"}. '
                'Table results belong to the stated saved/replayed points, not automatically to the live iterate.')
    if report:
        evidence = 'The table describes the completed selected witness, not every iterate explored during the solve.'

    source_passed = all(g['status'] == 'passed' for g in acceptance.get('gates', [])[:4])
    seed_passed = (quality and not report and saved == 0 and replay == 0 and
                   len(acceptance.get('gates', [])) >= 4 and source_passed)
    progress = ('Starting point passed source checks at iteration 0. '
                'No improved feasible checkpoint has been saved yet.' if seed_passed else
                acceptance.get('summary', 'Waiting for verification evidence.'))
    if quality and not report and saved is not None and saved > 0:
        progress += ' A later saved checkpoint is not by itself a certified clearance or smoothness gain.'

    initial = next((p for p in points if p['iteration'] == 0), {})
    latest = points[-1] if points else {}
    saved_point = next((p for p in reversed(points) if p['iteration'] == saved), {})
    return dict(mode=mode, label=label, goal=goal, why_continuing=why,
                fixed_duration=fixed_duration, evidence=evidence, progress=progress,
                feasible_seed_checked=seed_passed,
                objective=dict(initial=finite(initial.get('objective')),
                    latest=finite(latest.get('objective')),
                    latest_iteration=latest.get('iteration'),
                    latest_residual=finite(latest.get('residual')),
                    saved=finite(saved_point.get('objective')), saved_iteration=saved))


class Workspace:
    """Confine all manifest-selected reads to one explicitly selected workspace."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.cache = {}

    def path(self, value):
        path = Path(value)
        path = (self.root/path if not path.is_absolute() else path).resolve()
        if not path.is_relative_to(self.root) or '.git' in path.parts:
            raise ValueError('manifest path leaves the selected workspace')
        return path

    def read(self, path, loader):
        path = self.path(path)
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        key = (path, loader)
        if key not in self.cache or self.cache[key][0] != stamp:
            self.cache[key] = (stamp, loader(path))
        return self.cache[key][1]

    def json(self, path):
        return self.read(path, read_json)


def json_dict(data):
    result = json.loads(data, parse_constant=lambda _: None)
    if not isinstance(result, dict):
        raise ValueError('expected a JSON object')
    return result


def read_json(path):
    return json_dict(path.read_text())


def read_spatial_receipt(path):
    data = path.read_bytes()
    return json_dict(data), hashlib.sha256(data).hexdigest()


def record(value):
    return value if isinstance(value, dict) else {}


class LogObserver:
    """Incremental bounded log reader; never reread a growing multi-day log."""
    def __init__(self, path: Path, root: Path | None = None):
        self.path = path
        self.root = root or path.parent
        self.identity = None
        self.offset = 0
        self.partial = b''
        self.lines = deque(maxlen=90)
        self.events = deque(maxlen=30)
        self.points = deque(maxlen=1600)
        self.ipopt_points = deque(maxlen=2000)
        self.solve = {}
        self.output = None
        self.unidentified_header = False
        self.completed = False
        self.live_iteration = None
        self.ipopt = {}
        self.source_gate = None
        self.initial_read = True
        self.last_change_seen = None
        self.log_mtime = None

    def parse(self, line):
        line = line.rstrip()
        if not line:
            return
        self.lines.append(line[:2000])
        try:
            item = json.loads(line, parse_constant=lambda _: None)
        except (ValueError, TypeError):
            item = None
        if isinstance(item, dict):
            if item.get('event') in ('solve', 'minimum_time_prediction'):
                self.output = item.get('output')
                self.unidentified_header = False
                self.points.clear()
                self.ipopt_points.clear()
                self.solve = {}
                self.completed = False
                self.live_iteration = None
                self.ipopt = {}
                self.source_gate = None
            if item.get('stage') in ('production-command witness', 'minimum-time predictor setup'):
                # Headers identify each solve: feasibility-repair calls need not
                # have an outer campaign event, and the tail may omit that event.
                self.unidentified_header = bool(self.solve) and not item.get('output')
                if item.get('output'):
                    self.output = item['output']
                self.solve = item
                self.points.clear()
                self.ipopt_points.clear()
                self.live_iteration = None
                self.ipopt = {}
                self.completed = False
                self.source_gate = None
            if item.get('event') == 'early_source_checkpoint_gate':
                self.source_gate = dict(item, output=self.output)
            if item.get('stage') == 'minimum-time predictor':
                self.solve['predicted_lap_s'] = item.get('predicted_lap_s')
            if 'iteration' in item and 'max_constraint_violation' in item:
                self.live_iteration = int(item['iteration'])
                self.add_point(item['iteration'], item['max_constraint_violation'],
                               objective=item.get('objective'))
            if item.get('event') or (item.get('stage') and
                                     item['stage'] != 'production-command witness'):
                self.events.append(item)
            if 'status' in item and 'report' in item:
                self.completed = True
            return
        match = ITERATION.match(line)
        if match:
            iteration, restoration, objective, primal, dual = match.groups()
            self.live_iteration = int(iteration)
            # IPOPT inf_pr can be internally scaled. The callback evaluates the
            # actual bounds; mixing these numbers would falsely imply feasibility.
            self.ipopt = dict(iteration=int(iteration), objective=finite(objective),
                              primal_infeasibility=finite(primal),
                              dual_infeasibility=finite(dual), restoration=bool(restoration))
            self.ipopt_points.append(dict(self.ipopt))

    def add_point(self, iteration, residual, objective=None, dual=None, restoration=False):
        point = dict(iteration=int(iteration), residual=finite(residual),
                     objective=finite(objective), dual=finite(dual), restoration=restoration)
        if self.points and self.points[-1]['iteration'] == point['iteration']:
            previous = self.points.pop()
            point = {k: previous[k] if v is None else v for k, v in point.items()}
        self.points.append(point)

    def poll(self):
        try:
            with open_file(self.root, self.path.relative_to(self.root).as_posix()) as (stream, info):
                self._poll(stream, info)
        except ApiError as error:
            if error.status != 404:
                raise ValueError('Optimizer log is unavailable.') from error

    def _poll(self, stream, stat):
        identity = (stat.st_dev, stat.st_ino)
        if self.identity != identity or stat.st_size < self.offset:
            self.offset = max(0, stat.st_size-1024*1024)
            self.partial = b''
            self.lines.clear()
            self.events.clear()
            self.points.clear()
            self.ipopt_points.clear()
            self.solve = {}
            self.output = None
            self.unidentified_header = False
            self.live_iteration = None
            self.ipopt = {}
            self.completed = False
            self.source_gate = None
            self.initial_read = True
            self.identity = identity
        if stat.st_size > self.offset:
            stream.seek(self.offset)
            chunk = stream.read(1024*1024)
            discard_first = self.initial_read and self.offset > 0
            self.offset += len(chunk)
            chunks = (self.partial+chunk).split(b'\n')
            self.partial = chunks.pop()[-8192:]
            if discard_first and chunks:
                chunks.pop(0)
            for line in chunks:
                self.parse(line.decode('utf-8', errors='replace'))
            self.last_change_seen = time.time()
            self.initial_read = False
        self.log_mtime = stat.st_mtime


def process_info(pid):
    """Check command identity as well as PID (PID reuse must not mean 'running')."""
    if not isinstance(pid, int) or pid <= 0:
        return dict(alive=False, verified=False)
    try:
        command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
        status = dict(line.split(':', 1) for line in Path(f'/proc/{pid}/status').read_text().splitlines()
                      if ':' in line)
        verified = 'track_optimizer.py' in command
        return dict(alive=verified and not status.get('State', '').strip().startswith('Z'),
                    verified=verified, pid=pid,
                    rss_mb=float(status.get('VmRSS', '0 kB').split()[0])/1024,
                    threads=int(status.get('Threads', '0').strip()))
    except (OSError, ValueError):
        return dict(alive=False, verified=False, pid=pid)


def checkpoint_data(path):
    # Read metadata only; do not decompress 21-state shooting arrays for status.
    with np.load(path, allow_pickle=False) as data:
        return dict(iteration=int(data['iteration']),
                    residual=finite(data['max_constraint_violation']))


def validation_supervisor(workspace, state):
    pid = state.get('supervisor', {}).get('pid')
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        proc = Path('/proc')/str(pid)
        args = proc.joinpath('cmdline').read_bytes().decode().split('\0')
        return (any(Path(arg).name == 'optimizer_mpc_validation.py' for arg in args)
                and (proc.joinpath('cwd').resolve(strict=True) /
                     args[args.index('--workspace')+1]).resolve() == workspace)
    except (OSError, ValueError, IndexError):
        return False


def mpc_failure_diagnostic(run_dir):
    """Extract the last exact-rollout rejection without loading a whole bag/log.

    The cycle sidecar is generated by the bag report decoder and carries the
    state and the full-horizon nonlinear validation result. Keep only the
    last 256 KiB in memory; this remains cheap for multi-lap recordings.
    """
    path = Path(run_dir) / 'mpc_cycle_detail_diagnostics.jsonl'
    try:
        with path.open('rb') as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - 256 * 1024))
            chunk = stream.read()
    except OSError:
        return None
    rows = []
    for line in chunk.splitlines()[-256:]:
        try:
            row = json.loads(line)
        except (ValueError, TypeError):
            continue
        payload = row.get('payload') if isinstance(row, dict) else None
        if not isinstance(payload, dict):
            continue
        if payload.get('status') == 'rejected_nonlinear_rollout':
            rows.append(payload)
    if not rows:
        return None
    payload = rows[-1]
    state = payload.get('state')
    reference = payload.get('reference')
    reference = reference if isinstance(reference, dict) else {}
    solver = payload.get('solver')
    solver = solver if isinstance(solver, dict) else {}
    state_values = state if isinstance(state, list) else []
    def state_at(index):
        return finite(state_values[index]) if len(state_values) > index else None
    return dict(
        progress_m=finite(payload.get('progress_m')),
        cross_track_m=state_at(0), heading_error_rad=state_at(1),
        forward_speed_mps=state_at(2), lateral_speed_mps=state_at(3),
        yaw_rate_radps=state_at(4),
        reference_speed_mps=finite(reference.get('speed_reference_mps')),
        candidate_invalid_stage=finite(payload.get('nonlinear_failure_stage')),
        candidate_invalid_slack_m=finite(solver.get('source_exact_nlp_original_minimum_corner_margin_m')),
        iterations=finite(solver.get('sqp_iterations_attempted')),
        accepted_iterations=finite(solver.get('sqp_iterations_accepted')),
        termination=solver.get('termination'),
        end_to_end_control_ms=finite(payload.get('end_to_end_control_ms')),
        cycle_budget_ms=finite(payload.get('end_to_end_cycle_budget_ms')),
    )


def reference_points(path):
    values = np.loadtxt(path, delimiter=',', comments='#', ndmin=2)
    values = values[np.isfinite(values[:, 1:3]).all(axis=1)]
    if not len(values):
        return []
    stride = max(1, math.ceil(len(values)/1600))
    return values[::stride, 1:3].tolist()


def map_centerline(image):
    """Same map-only extraction as geometry bootstrap; no optimization or writes."""
    from tools.raceline import build_mapped_raceline as builder
    from raceline_optimizer import map_track
    # Initialize the reusable geometry helper exactly as builder.build does,
    # without invoking its curvature optimization, plotting or file output.
    builder.map_track_module, builder.map_to_track = map_track, map_track.map_to_track
    grid = map_track.MapGrid.load(image)
    track, _ = builder._extract_map_track(grid, image, min(.12, grid.resolution*2.4))
    return track.xy[::max(1, math.ceil(len(track.xy)/1600))].tolist()


class Dashboard:
    def __init__(self, root, session=None):
        self.workspace = Workspace(root)
        self.session = session
        if session is not None and self.workspace.root != session.workspace:
            raise ValueError('Selected workspace must match the configured optimizer session')
        self.map_workspace = Workspace(session.map_path.parent) if session else self.workspace
        self.log = LogObserver(self.workspace.root/'optimizer.log')
        self.lock = threading.RLock()
        self.last_poll = 0.
        self.snapshot_cache = None
        self.warnings = []
        self.centerline_key = None
        self.centerline_points = []
        self.centerline_status = 'pending'
        self.centerline_message = ''
        self.cross_campaign_cache = None
        self.cross_campaign_scanned_at = 0.

    def is_autonomous(self):
        return self.workspace.path('search.json').is_file()

    def map_paths(self):
        if self.session is not None:
            pgm = self.map_workspace.path(self.session.map_path)
            return pgm, self.map_workspace.path(pgm.with_suffix('.yaml'))
        stem = 'inputs/track' if self.is_autonomous() else 'input/map'
        return tuple(self.workspace.path(stem+'.'+ext) for ext in ('pgm', 'yaml'))

    def derived_centerline(self):
        paths = self.map_paths()
        key = tuple((path.stat().st_mtime_ns, path.stat().st_size) for path in paths)
        if key != self.centerline_key:
            self.centerline_key = key
            self.centerline_points = []
            self.centerline_status = 'extracting'
            self.centerline_message = 'Extracting the centerline from this map…'
            def extract():
                try:
                    points, status, message = map_centerline(paths[0]), 'ready', ''
                except Exception as error:
                    points, status, message = [], 'unavailable', str(error)
                with self.lock:
                    if self.centerline_key == key:
                        self.centerline_points, self.centerline_status, self.centerline_message = points, status, message
            threading.Thread(target=extract, name='dashboard-map-centerline', daemon=True).start()
        return self.centerline_points

    def optional(self, path, default=None):
        try:
            return self.workspace.json(path)
        except (OSError, ValueError, TypeError) as error:
            if not isinstance(error, FileNotFoundError):
                self.warnings.append(f'{Path(path).name}: {error}')
            return {} if default is None else default

    def log_identity(self, active):
        """Match a solve explicitly, or prove an in-flight refinement handoff.

        Headers without an output path require the same
        polishing family, source, duration, margin and exact reported cut union
        (or a named quality proposal). Headers with a path identify the solve directly.
        """
        if not active.get('output') or not self.log.output:
            return None
        try:
            current = self.workspace.path(active['output'])
            announced = self.workspace.path(self.log.output)
            if not self.log.unidentified_header:
                return 'explicit output' if current == announced else None
            if self.log.solve.get('output') or current == announced:
                return None
            family = re.fullmatch(r'(polish_\d+)(?:_restore)?(?:_cut_\d+)?(?:_\d+)?', current.name)
            if (not family or current.parent != announced.parent or
                    not re.fullmatch(re.escape(family[1])+r'(?:_restore)?(?:_cut_\d+)?(?:_\d+)?', announced.name)):
                return None
            solver = self.log.solve
            cuts = {tuple(c) for c in active.get('source_clearance_cuts', [])}
            if (solver.get('source_clearance_cuts') != len(cuts) or
                    finite(solver.get('trial_lap_s')) != finite(active.get('trial_lap_s'))):
                return None
            for path in sorted(current.parent.glob(family[1]+'*/report.json')):
                if (path.parent == current or not re.fullmatch(
                        re.escape(family[1])+r'(?:_restore)?(?:_cut_\d+)?(?:_\d+)?', path.parent.name)):
                    continue
                parent = self.workspace.json(path)
                if (not solver.get('source_sha256') or
                        parent.get('source_plant_sha256') != solver['source_sha256'] or
                        finite(parent.get('trial_lap_s')) != finite(active.get('trial_lap_s')) or
                        finite(parent.get('required_margin_m')) != finite(active.get('margin'))):
                    continue
                requested = {tuple(c) for c in parent.get('requested_source_clearance_cuts', [])}
                is_restore = '_restore' in current.name
                parent_restore = '_restore' in path.parent.name
                if ('_cut_' in current.name and is_restore == parent_restore and requested and
                        cuts == requested | {tuple(c) for c in parent.get('source_clearance_cuts', [])}):
                    return 'verified refinement handoff'
                if (is_restore and '_cut_' not in current.name and
                        solver.get('objective_mode') == 'repair' and
                        parent.get('objective_mode') in ('clearance', 'smooth') and
                        active.get('proposal') and self.workspace.path(active['proposal']) ==
                        path.parent/'best_quality_proposal.npz'):
                    return 'verified proposal handoff'
        except (OSError, ValueError, TypeError):
            return None
        return None

    def autonomous_exports(self, best):
        certificate = best.get('certificate')
        if not certificate:
            return {}
        report = self.optional(certificate)
        if report.get('status') != 'source_witness_passed':
            return {}
        reference = report.get('reference_export') or {}
        paths = dict(validation=certificate, raceline=reference.get('path') or reference.get('csv'),
                     raceline_with_witness=reference.get('source_witness_csv'))
        exports = {}
        for key, path in paths.items():
            if path:
                try:
                    candidate = self.workspace.path(path)
                    if candidate.is_file():
                        exports[key] = candidate
                except (OSError, ValueError, TypeError) as error:
                    self.warnings.append(f'Autonomous export unavailable: {error}')
        return exports

    def autonomous_solve_details(self, item, round_index, contract):
        kind = item.get('kind')
        if kind not in ('scout', 'continue'):
            return None
        report = {}
        if item.get('solve_report'):
            try:
                path = self.workspace.path(item['solve_report'])
                key = item.get('key')
                if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', key):
                    raise ValueError('missing or invalid duration attempt key')
                attempt_root = self.workspace.root/f'round-{round_index:03d}'/key
                if (path.parent.parent != attempt_root or not re.fullmatch(r'solve(?:_[0-9]{3,})?', path.parent.name)
                        or path.name != 'report.json' or not path.is_file()):
                    raise ValueError('expected a report within the selected duration attempt')
                report = self.workspace.json(path)
            except (OSError, ValueError, TypeError):
                warning = 'Archived duration solve report unavailable'
                if warning not in self.warnings:
                    self.warnings.append(warning)
        cpu_cap = nonnegative(record(report.get('ipopt_options')).get('max_cpu_time'))
        if cpu_cap is None:
            cpu_cap = nonnegative(contract.get(
                'extended_cpu_s' if kind == 'continue' else 'scout_cpu_s'))
        iterations = report.get('ipopt_iterations')
        return dict(wall_s=nonnegative(report.get('elapsed_s')), cpu_cap_s=cpu_cap,
                    iterations=iterations if type(iterations) is int and iterations >= 0 else None,
                    termination=item.get('termination') or report.get('termination_reason'),
                    ipopt_status=report.get('ipopt_status'))

    def autonomous_spatial(self, state, contract, best, active):
        spatial_contract = contract.get('spatial')
        if not isinstance(spatial_contract, dict):
            return None
        portfolio = record(spatial_contract.get('portfolio'))
        portfolio_mode = 'portfolio' in spatial_contract
        marker, schema = (('portfolio.json', SPATIAL_PORTFOLIO_SCHEMA) if portfolio_mode
                          else ('proposal.json', SPATIAL_SCHEMA))
        result = record(state.get('spatial'))
        replay = record(result.get('replay'))
        active_spatial = active.get('kind') == 'spatial'
        directory = result.get('directory') or (active.get('producer_dir') if active_spatial else None)
        expected = result.get('receipt_sha256') if result else active.get('receipt_sha256')
        receipt, diagnostic = {}, {}
        verified_archive = False
        if directory:
            try:
                folder = self.workspace.path(directory)
                stage_root = self.workspace.root/'spatial'
                marker_path = folder/marker
                path = self.workspace.path(marker_path)
                if (folder.parent != stage_root or not path.is_relative_to(folder)
                        or (portfolio_mode and marker_path.is_symlink())):
                    raise ValueError('spatial receipt outside the selected attempt')
                if path.is_file():
                    receipt, digest = self.workspace.read(path, read_spatial_receipt)
                    if (receipt.get('schema') != schema or
                            (expected is not None and digest != expected) or
                            (result and (expected is None or receipt.get('stage') != 'done'
                                         or receipt.get('result') != result.get('status')))):
                        raise ValueError('spatial receipt does not match the saved record')
                    if portfolio_mode:
                        done = receipt.get('stage') == 'done' and receipt.get('result') in ('candidate', 'no_improvement')
                        count = receipt.get('hold_count')
                        input_hashes = record(receipt.get('input_hashes'))
                        parent_sha = spatial_contract.get('pinned_parent_sha256')
                        if (portfolio.get('receipt_schema') != schema or not portfolio.get('plan_version')
                                or receipt.get('plan_version') != portfolio['plan_version']
                                or not isinstance(portfolio.get('limits'), dict)
                                or receipt.get('limits') != portfolio['limits']
                                or ((done or count is not None)
                                    and (type(count) is not int or count != spatial_contract.get('start_count')))
                                or (done and (not parent_sha or input_hashes.get('witness.npz') != parent_sha))
                                or (done and result and result.get('mode') != 'portfolio')
                                or (expected is not None and not done)):
                            raise ValueError('spatial portfolio receipt disagrees with the frozen plan')
                        verified_archive = bool(done and expected is not None)
                    else:
                        scout_path = self.workspace.path(folder/'scout.json')
                        if scout_path.is_relative_to(folder) and scout_path.is_file():
                            diagnostic = self.optional(scout_path)
                elif result or expected:
                    raise ValueError('saved spatial receipt missing')
            except (OSError, ValueError, TypeError):
                self.warnings.append('Archived spatial receipt unavailable or inconsistent')
                receipt = {}
        producer_result = receipt.get('result')
        if result.get('status') == 'no_improvement':
            outcome = 'no_improvement'
        elif result.get('status') == 'candidate':
            outcome = ('selected' if result.get('selected') is True and result.get('certified') is True else
                       'not_selected' if result.get('certified') is True else 'replay_rejected')
        elif state.get('status') == 'spatial_failed' or producer_result == 'error':
            outcome = 'error'
        elif producer_result == 'cancelled' or state.get('status') == 'interrupted':
            outcome = 'interrupted'
        elif active_spatial:
            outcome = ({'candidate': 'outer_replay', 'no_improvement': 'finalizing'}.get(producer_result, 'running')
                       if receipt.get('stage') == 'done' else 'running')
        else:
            outcome = 'pending'
        current_best = None
        if outcome == 'selected' and isinstance(result.get('replay_report'), str) and isinstance(best.get('certificate'), str):
            try:
                current_best = self.workspace.path(result['replay_report']) == self.workspace.path(best['certificate'])
            except (OSError, ValueError, TypeError):
                pass
        baseline = record(receipt.get('baseline'))
        trials = receipt.get('trials')
        trials = [record(entry) for entry in trials] if isinstance(trials, list) else None
        passing = [trial for trial in trials or [] if trial.get('passed') is True]
        passing_slack = [finite(trial.get('minimum_extra_margin_m')) for trial in passing]
        sweeps = diagnostic.get('sweeps')
        last_sweep = record(sweeps[-1]) if isinstance(sweeps, list) and sweeps else {}
        summary = dict(outcome=outcome, producer_stage=receipt.get('stage'),
                    reason=state.get('spatial_error') or receipt.get('stopped_reason') or receipt.get('error'),
                    certified=result.get('certified') is True, selected=outcome == 'selected',
                    current_best=current_best, replay_status=replay.get('status'),
                    outer_slack_m=finite(replay.get('slack_m')), outer_xy_m=finite(replay.get('xy_m')),
                    outer_defect=finite(replay.get('defect')), outer_periodicity=finite(replay.get('periodicity')),
                    parent_slack_m=finite(baseline.get('minimum_extra_margin_m')),
                    producer_trial_count=len(trials) if trials is not None else None,
                    producer_passing_count=len(passing) if trials is not None else None,
                    best_passing_producer_slack_m=max((x for x in passing_slack if x is not None), default=None),
                    geometry_wall_s=nonnegative(last_sweep.get('elapsed_s')),
                    wall_cap_s=nonnegative(record(receipt.get('configuration')).get('wall_seconds')))
        if portfolio_mode:
            limits = record(portfolio.get('limits'))
            attempts = receipt.get('attempts')
            research = receipt.get('research')
            branch_cap = limits.get('attempts')
            summary.update(mode='portfolio', archive_verified=verified_archive,
                           parent_slack_m=finite(baseline.get('clearance_m')),
                           elapsed_wall_s=nonnegative(receipt.get('elapsed_wall_s')),
                           elapsed_cpu_s=nonnegative(receipt.get('elapsed_cpu_s')),
                           wall_cap_s=nonnegative(limits.get('wall_seconds')),
                           cpu_cap_s=nonnegative(limits.get('cpu_seconds')),
                           branches_recorded=len(attempts) if isinstance(attempts, list) else None,
                           branch_cap=branch_cap if type(branch_cap) is int and branch_cap >= 0 else None,
                           research_archived=len(research) if verified_archive and isinstance(research, list) else None,
                           stop_reason=receipt.get('stop_reason') if verified_archive else None)
        return summary

    def autonomous_snapshot(self, state):
        if state.get('schema') != AUTONOMOUS_SCHEMA:
            raise ValueError('unsupported autonomous search manifest')
        rounds = state.get('rounds') or []
        current = rounds[-1] if rounds else {}
        jobs = current.get('jobs') or []
        completed = len(current.get('attempts') or [])
        ongoing = state.get('active') or {}
        status = state.get('status', 'waiting')
        best, contract = state.get('best') or {}, state.get('contract') or {}
        spatial = self.autonomous_spatial(state, contract, best, ongoing)
        attempt = None
        if spatial is not None and ongoing.get('kind') == 'spatial' and status in ('running', 'interrupted'):
            attempt = dict(kind='spatial', key='spatial', count=contract.get('start_count'), phase='current')
        elif status in ('running', 'yielded', 'interrupted') and not current.get('outcome'):
            if current.get('placement_done') is False:
                attempt = dict(kind='placement', key='placement', count=(current.get('entry') or {}).get('count'),
                               phase='current' if ongoing else 'next')
            elif completed < len(jobs):
                job = jobs[completed]
                attempt = {k: job.get(k) for k in ('kind', 'method', 'key', 'count')}
                attempt.update(number=completed+1, phase='current' if ongoing.get('key') else 'next')
        history = deque(maxlen=12)
        completed_attempts = failed_attempts = 0
        for round_state in rounds:
            records = ([dict(round_state['placement'], kind='placement', key='placement',
                             count=(round_state.get('entry') or {}).get('count'))]
                       if 'placement' in round_state else [])
            records.extend(round_state.get('attempts') or [])
            for item in records:
                replay = item.get('replay') or {}
                index = round_state.get('index', 0)
                certified = item.get('certified') is True
                completed_attempts += 1
                failed_attempts += not certified
                history.append((item, dict(round=index+1,
                    key=item.get('key'), kind=item.get('kind'), method=item.get('method'),
                    count=item.get('count'), certified=item.get('certified') is True,
                    reason=item.get('error') or item.get('termination') or replay.get('status'),
                    replay_status=replay.get('status'), slack_m=finite(replay.get('slack_m')),
                    xy_m=finite(replay.get('xy_m')))))
        latest = [dict(row, solve=self.autonomous_solve_details(item, row['round']-1, contract))
                  for item, row in reversed(history)]
        slack, margin = finite(best.get('slack_m')), finite(contract.get('margin_m'))
        return dict(mode='autonomous', workspace=str(self.workspace.root), name=self.workspace.root.name,
                    status=status, round=current.get('index', -1)+1 if current else None,
                    max_rounds=contract.get('max_rounds'), attempt=attempt, completed_in_round=completed,
                    queued_in_round=len(jobs), round_outcome=current.get('outcome'), spatial=spatial,
                    attempts=latest, completed_attempts=completed_attempts,
                    failed_attempts=failed_attempts,
                    certified_count=len(state.get('certified') or []),
                    best=dict(id=best.get('sha256'), count=best.get('count'), lap_s=finite(best.get('lap_s')),
                              clearance_slack_m=slack, required_margin_m=margin,
                              minimum_clearance_m=slack+margin if slack is not None and margin is not None else None,
                              available_downloads=list(self.autonomous_exports(best))),
                    source_only=True, unity_validated=False, global_minimum_proven=False,
                    error=state.get('error'), warnings=list(self.warnings))

    def managed_progress(self, snapshot):
        # Inspect known journal locations, not a path or command from HTTP.
        # These are recorded diagnostics, not a new certification authority.
        campaign = snapshot.get('campaign') or {}
        turns = campaign.get('turns')
        if type(turns) is not int or not 0 <= turns <= 64:
            return dict(attempts=[], not_accepted=None)
        rows = []
        with self.lock:
            try:
                for i in range(turns):
                    event = self.workspace.json(f'turn-{i:02d}.json')
                    turn = event.get('turn') or {}
                    kind, count = turn.get('kind'), turn.get('count')
                    report = {}
                    if kind == 'shorter':
                        for suffix in ('', '_001'):
                            stage = self.workspace.root/f'attempt-{i:02d}{suffix}'/'proposal'
                            if event.get('stage') == str(stage):
                                try:
                                    report = self.workspace.json(stage/'report.json')
                                except (OSError, ValueError):
                                    pass
                                break
                    diagnosis = event.get('diagnosis') or {}
                    rows.append(dict(number=i+1, kind=kind, method=turn.get('method'), count=count,
                        accepted=event.get('accepted') is not None,
                        reason=diagnosis.get('label'), rationale=turn.get('rationale'),
                        clearance_m=finite(diagnosis.get('clearance_m')),
                        wall_s=nonnegative(report.get('elapsed_s')),
                        iterations=report.get('ipopt_iterations')))
            except (OSError, TypeError, ValueError, KeyError, AttributeError):
                return dict(attempts=[], not_accepted=None)
        return dict(attempts=rows[-6:][::-1], not_accepted=sum(not row['accepted'] for row in rows))

    def optimizer_session(self, snapshot=None):
        if self.session is None:
            return dict(configured=False)
        snapshot = self.session.status() if snapshot is None else snapshot
        campaign = snapshot.get('campaign') or {}
        # Keep host paths, process details, and arbitrary backend fields out of this API.
        public_campaign = {key:campaign[key] for key in ('track', 'engine', 'minimum_packets',
            'turns', 'best_lap_s', 'best_reserve_m', 'stop_reason') if key in campaign}
        for decision_key, allowed in (('next_decision', ('kind','method','count','reason')),
                                      ('last_decision', ('kind','count','diagnosis','accepted'))):
            decision = campaign.get(decision_key)
            if isinstance(decision,dict):
                public_campaign[decision_key] = {k:decision[k] for k in allowed if k in decision}
        for key in ('best_lap_s','best_reserve_m'):
            public_campaign[key] = finite(public_campaign.get(key))
        return dict(configured=True, state=snapshot['state'], reason=snapshot['reason'],
            capabilities={name:snapshot['capabilities'].get(name) is True for name in SESSION_ACTIONS},
            updated_at=snapshot.get('updated_at'), campaign=public_campaign,
            global_optimum_proven=False, progress=self.managed_progress(snapshot))

    def snapshot(self):
        with self.lock:
            if self.session is not None:
                return dict(mode='managed', name='Practice', workspace=str(self.workspace.root))
            if self.snapshot_cache is not None and time.monotonic()-self.last_poll < 1.:
                return self.snapshot_cache
            self.warnings = []
            if self.is_autonomous():
                self.snapshot_cache = self.autonomous_snapshot(self.workspace.json('search.json'))
                self.last_poll = time.monotonic()
                return self.snapshot_cache
            state = self.optional('optimizer.json')
            best = self.optional('best.json')
            portfolio = self.optional('portfolio.json')
            self.log.poll()
            now = time.time()
            active_name = state.get('active_start')
            campaign = (self.optional(f'starts/{active_name}/campaign/campaign.json')
                        if active_name else {})
            # Multi-incumbent campaigns run one child branch synchronously.
            # Prefer that branch's actual solver checkpoints, not a stale
            # parent solve or the incumbent's metrics.
            elite_job = campaign.get('active_elite') or {}
            child_campaign = {}
            if elite_job.get('output'):
                try:
                    child_folder = self.workspace.path(elite_job['output'])
                    child_campaign = self.optional(child_folder/'campaign.json')
                except (ValueError, OSError) as error:
                    self.warnings.append(f'Elite branch inaccessible: {error}')
            active_campaign = child_campaign if child_campaign else campaign
            polishing = campaign.get('active_elite_polish') or {}
            polish_archive = {}
            if polishing.get('output'):
                try:
                    polish_archive=self.optional(
                        self.workspace.path(polishing['output'])/'elite.json')
                except (OSError, ValueError) as error:
                    self.warnings.append(f'Elite polishing state inaccessible: {error}')
            polish_active=polish_archive.get('active_attempt') or {}
            # Parent polishing may preempt a child branch retained for resume.
            # That child's pending predictor is not the currently running job.
            if polish_active:
                active_campaign = campaign
            predicting = None if polish_active else active_campaign.get('active_predictor')
            active = ((polish_active or predicting or active_campaign.get('active') or {})
                      if state.get('stage') == 'adaptive_minimum_time_search' else (
                          state.get('starts', {}).get(active_name, {}).get('active') or {}))
            context = dict(active)
            checkpoint = None
            report = None
            if active.get('output'):
                try:
                    folder = self.workspace.path(active['output'])
                    saved = folder/('best_predictor.npz' if predicting else 'best_iterate.npz')
                    if saved.is_file():
                        checkpoint = dict(self.workspace.read(saved, checkpoint_data),
                                          saved_epoch_s=saved.stat().st_mtime,
                                          path=str(saved.relative_to(self.workspace.root)))
                    report = self.optional(folder/'report.json') or None
                    context['output'] = str(folder.relative_to(self.workspace.root))
                except (OSError, ValueError, KeyError) as error:
                    self.warnings.append(f'Checkpoint unavailable: {error}')
            # A campaign can select the next solve before its solver header appears.
            # Never show the previous solve's iteration/residual as the new one's.
            identity = self.log_identity(active)
            matches = identity is not None
            context['identity_source'] = identity
            # Bootstrap has no campaign 'solve' event; match its explicit duration.
            if not self.log.output and state.get('stage') == 'periodic_bootstrap':
                matches = self.log.solve.get('trial_lap_s') == state.get('trial_lap_s')
            if active.get('output') and self.log.solve and not matches:
                self.warnings.append('Live solver identity does not match the active manifest; '
                                     'withholding unassociated iteration and replay data.')
            solver = dict(self.log.solve) if matches else {}
            points = list(self.log.points) if matches else []
            ipopt_points = list(self.log.ipopt_points) if matches else []
            trial = TRIAL.fullmatch(active.get('key', ''))
            trial_s = finite(solver.get('predicted_lap_s') if predicting else solver.get('trial_lap_s'))
            if trial_s is None:
                trial_s = int(trial[1])*.025 if trial else finite(active.get('trial_lap_s'))
            if trial_s is None:
                trial_s = (
                    finite(state.get('trial_lap_s')) if state.get('stage') == 'periodic_bootstrap' else None)
            history = []
            for path in sorted((self.workspace.root/'exports').glob('*/manifest.json')):
                item = self.optional(path)
                lap = finite(item.get('lap_s'))
                if lap is not None and item.get('source_only'):
                    history.append(dict(lap_s=lap, epoch_s=path.stat().st_mtime,
                                        id=path.parent.name))
            history.sort(key=lambda item: item['epoch_s'])
            validation = self.optional(best.get('files', {}).get('validation', 'missing'))
            source_digest=validation.get('source_plant_sha256')
            map_file=self.workspace.root/'input/map.pgm'
            if now-self.cross_campaign_scanned_at>20. or self.cross_campaign_cache is None:
                try:
                    map_digest=(hashlib.sha256(map_file.read_bytes()).hexdigest()
                                if map_file.is_file() else None)
                    self.cross_campaign_cache=certified_catalog(
                        self.workspace.root.parent,source_sha256=source_digest,
                        map_sha256=map_digest,max_results=25)
                except (OSError,ValueError) as error:
                    self.warnings.append(f'Historical certificate scan unavailable: {error}')
                    self.cross_campaign_cache=dict(candidates=[],pareto=[],total=0)
                self.cross_campaign_scanned_at=now
            historic=self.cross_campaign_cache
            proc = process_info(state.get('pid'))
            status = state.get('status', 'waiting')
            if status == 'running' and not proc['alive']:
                status = 'not_running'
            age = max(0., now-self.log.log_mtime) if self.log.log_mtime is not None else None
            log_status = ('not_running' if not proc['alive'] else
                          'quiet' if age is None or age > 90 else 'active')
            attempts = active_campaign.get('attempts', [])
            elites = []
            for archive_path in (campaign.get('elite_archives') or {}).values():
                try:
                    archive = self.optional(archive_path)
                    elites.extend(archive.get('accepted', []))
                except (OSError, ValueError) as error:
                    self.warnings.append(f'Elite archive unavailable: {error}')
            elite_progress = dict(
                enabled=bool(state.get('contract', {}).get('elite_refinements')),
                polishing=polishing,
                polishing_attempts=len(polish_archive.get('attempts',[])),
                polishing_total=(sum(len(polish_archive.get('contract',{}).get(key,[]))
                                    for key in ('quality_objectives','control_seeds',
                                                'extra_margin_m','geometry_seeds'))
                                 +polish_archive.get('contract',{}).get('adaptive_regions',0)
                                 +len(polish_archive.get('clearance_retry_indices',[]))),
                adaptive_regions=polish_archive.get('contract',{}).get('adaptive_regions',0),
                adaptive_hotspots=polish_archive.get('adaptive_hotspots',[]),
                adaptive_history=[x for x in polish_archive.get('attempts',[])
                                  if x.get('strategy')=='adaptive'][-8:],
                polishing_active=polish_active,
                parent_attempts=len(campaign.get('attempts', [])),
                current_attempts=len(attempts),
                archived_alternatives=len(elites)+len(polish_archive.get('accepted',[])),
                active_branch=elite_job,
                schedule=campaign.get('elite_schedule', {}),
                child_status=child_campaign.get('status') if child_campaign else None,
                explored_basins=(len(set((campaign.get('elite_schedule') or {}).get('visits', {})) |
                                      ({elite_job['sha256']} if elite_job.get('sha256') else set()))
                                 if campaign.get('elite_schedule') else
                                 len(campaign.get('elite_explored', []))),
                failed_time_starts=sum(not a.get('certified') for a in
                    campaign.get('attempts', [])+(attempts if child_campaign else [])),
                archive_count=len(campaign.get('elite_archives', {})),
                historic_certified_count=historic.get('total',0),
                historic_pareto_count=historic.get('pareto_count',0),
                historical_quality=historic,
                current_saved_quality=report.get('quality') if report else None,
                recent_alternatives=(elites+polish_archive.get('accepted',[]))[-6:])
            context.update(trial_lap_s=trial_s, phase=int(trial[2]) if trial else None,
                           strategy=('minimum-time predictor' if predicting else
                                     trial[3] if trial else active.get('strategy')),
                           time_predictor=bool(predicting))
            # Explain real gains separately from solver activity. The local
            # portfolio is exported from this exact map/source workspace.
            roomiest = portfolio.get('roomiest')
            if not roomiest:
                roomiest = max(elites+polish_archive.get('accepted', []),
                    key=lambda e: e.get('clearance_slack_m', 0.), default=None)
            required = finite(validation.get('required_margin_m'))
            required = .05 if required is None else required
            fastest_slack = finite((validation.get('rollout') or {}).get(
                'minimum_1ms_footprint_slack_m'))
            speed_floor, last_speed_gain = float('inf'), None
            for item in history:
                if item['lap_s'] < speed_floor-1.e-9:
                    speed_floor, last_speed_gain = item['lap_s'], item['epoch_s']
            progress = dict(
                nlp_threshold=1.e-4 if predicting else 1.e-5,
                trial_certified=False,
                fastest_clearance_cm=None if fastest_slack is None else
                    (required+fastest_slack)*100.,
                roomiest_lap_s=roomiest.get('lap_s') if roomiest else None,
                roomiest_clearance_cm=(
                    (roomiest.get('required_margin_m', required)+
                     roomiest['clearance_slack_m'])*100. if roomiest else None),
                last_speed_gain_age_s=(now-last_speed_gain if last_speed_gain else None),
                certified_choices=portfolio.get('certified_count', len(history)),
                pareto_choices=len(portfolio.get('pareto', [])))
            current_gate = self.log.source_gate if matches else None
            replay_margin = next((value for value in (
                finite((report or {}).get('required_margin_m')), finite(active.get('margin')),
                finite(active_campaign.get('contract', {}).get('required_margin_m')), required)
                if value is not None), required)
            progress['acceptance'] = candidate_acceptance(
                checkpoint, current_gate, report, predicting=bool(predicting),
                margin=replay_margin)
            progress['task'] = describe_solve(
                solver, context, progress['acceptance'], points, checkpoint, report,
                self.log.live_iteration if matches else None)
            best_summary = {key: best.get(key) for key in (
                'lap_s', 'direction', 'source_only', 'unity_validated', 'mpc_validated', 'runtime_promoted')}
            best_summary['available_downloads'] = [key for key in (
                'raceline', 'raceline_with_witness', 'validation') if best.get('files', {}).get(key)]
            mpc_state = self.optional('mpc_validation/state.json', {})
            supervisor_alive = validation_supervisor(self.workspace.root, mpc_state)
            mpc_attempts = []
            for trial in sorted(
                mpc_state.get('attempts', []),
                key=lambda attempt: (finite(attempt.get('started_epoch_s')) or
                                     finite(attempt.get('finished_epoch_s')) or
                                     finite(attempt.get('queued_epoch_s')) or 0.,
                                     int(attempt.get('attempt') or 0)),
                reverse=True,
            )[:1]:
                compact = {key: trial.get(key) for key in (
                    'id', 'model_lap_s', 'run_id', 'status', 'reason', 'attempt',
                    'started_epoch_s', 'finished_epoch_s', 'analysis_error',
                    'trajectory_sha256', 'mpc_validated', 'unity_trial_completed',
                    'mpc_profile_sha256')}
                metrics = trial.get('metrics') or {}
                compact['metrics'] = {key: metrics.get(key) for key in (
                    'warmup_lap_s', 'scored_lap_times_s', 'completed_scored_laps',
                    'per_official_lap_tracking',
                    'total_scored_s', 'average_scored_s', 'best_scored_s',
                    'worst_scored_s', 'stddev_scored_s', 'tracking',
                    'absolute_error_distributions', 'status_counts', 'cycle_reason_counts',
                    'nonlinear_failure_reason_counts', 'controller_cycles',
                    'score_cutoff_reason', 'gate_timing_ms', 'solver_termination_counts',
                    'solver_stop_reason_counts', 'fixed_command_rollout',
                    'first_collision_from_start_s', 'first_unpublished_mpc_rejection_from_start_s')}
                run_id = compact.get('run_id') or ''
                # Only read artifacts from explicitly named auto-trial directories.
                if re.fullmatch(r'apex_mpc_[a-f0-9]{16}_a[0-9]{2,}', run_id):
                    run_dir = (REPO/'live_runs'/run_id).resolve()
                    if run_dir.is_relative_to((REPO/'live_runs').resolve()):
                        failure = mpc_failure_diagnostic(run_dir)
                        if failure is not None:
                            compact['failure_diagnostic'] = failure
                    if compact['status'] == 'running':
                        watcher = run_dir/'watcher.log'
                        compact['live_phase'] = ('analyzing' if (run_dir/'analysis.log').exists()
                                                 else 'driving' if watcher.exists()
                                                 else 'launching' if (run_dir/'controller.log').exists()
                                                 else 'building')
                        if watcher.is_file() and not watcher.is_symlink():
                            try:
                                lines = watcher.read_text(errors='replace').splitlines()
                                counts = [int(m.group(1)) for line in lines[-300:]
                                          if (m := re.fullmatch(r'lap_count=(\d+)', line))]
                                compact['official_laps_seen'] = max(counts, default=0)
                                aborts = [line for line in lines[-100:] if 'SCREEN_ABORT:' in line]
                                if aborts:
                                    compact['live_failure'] = aborts[-1][:400]
                            except OSError:
                                pass
                mpc_attempts.append(compact)
            mpc_trials = dict(enabled=bool(mpc_state), pending=len(mpc_state.get('pending', [])),
                              supervisor_alive=supervisor_alive,
                              retry_requests=len(list((self.workspace.root/'mpc_validation/retry_requests').glob('*.json'))),
                              optimizer_pause=self.optional('mpc_validation/optimizer_pause.json', {}),
                              total_trials=len(mpc_state.get('attempts', [])),
                              successful_trials=sum(bool(a.get('mpc_validated')) for a in mpc_state.get('attempts', [])),
                              worker=mpc_state.get('worker', {'status': 'not_configured'}),
                              attempts=mpc_attempts)
            result = dict(workspace=str(self.workspace.root), name=self.workspace.root.name,
                          now_epoch_s=now, status=status, recorded_status=state.get('status'),
                          stage=state.get('stage', 'waiting'), active_start=active_name,
                          direction=state.get('contract', {}).get('direction'),
                          contract=state.get('contract', {}), process=proc,
                          log_age_s=age, activity=log_status, best=best_summary,
                          validation=validation, history=history, active=context,
                          solver=solver, iteration=self.log.live_iteration if matches else None,
                          ipopt=dict(self.log.ipopt) if matches else {},
                          checkpoint=checkpoint, residuals=points, ipopt_history=ipopt_points, solve_report=report,
                          completed_attempts=len(attempts),
                          elite_progress=elite_progress,
                          search_progress=progress,
                          passed_attempts=sum(bool(v.get('certified')) for v in attempts),
                          geometry_starts=state.get('geometry_starts', []),
                          attempts=attempts[-12:][::-1], events=list(self.log.events)[::-1],
                          log_lines=list(self.log.lines), warnings=list(self.warnings), mpc_trials=mpc_trials,
                          error=state.get('error'))
            self.snapshot_cache = result
            self.last_poll = time.monotonic()
            return result

    def map_payload(self):
        image, metadata = self.map_paths()
        config = self.map_workspace.read(metadata, read_map_config)
        return self.map_workspace.read(image, map_png), config

    def managed_track(self):
        points = self.derived_centerline()
        layers = [dict(name='Extracted map centerline', kind='centerline', points=points)] if points else []
        evidence = self.session.best_evidence()
        best_id = None
        if evidence is not None:
            witness, _report = evidence
            best_id = hashlib.sha256(witness.read_bytes()).hexdigest()
            with np.load(witness, allow_pickle=False) as data:
                points = np.asarray(data['state'][:2, :-1].T, dtype=float)
            if 3 <= len(points) <= 512 and np.isfinite(points).all():
                layers.append(dict(name='Best source-certified planned path', kind='best',
                                   points=points.tolist()))
        _, config = self.map_payload()
        with Image.open(self.map_paths()[0]) as image:
            return dict(layers=layers, width=image.width, height=image.height,
                        resolution=float(config['resolution']), origin=config['origin'],
                        centerline_status=self.centerline_status,
                        centerline_message=self.centerline_message, best_id=best_id)

    def track(self):
        with self.lock:
            if self.session is not None:
                return self.managed_track()
            autonomous = self.is_autonomous()
            best = ((self.workspace.json('search.json').get('best') or {}) if autonomous
                    else self.optional('best.json'))
            state = {} if autonomous else self.optional('optimizer.json')
            layers = []
            starts = state.get('geometry_starts', [])
            if starts:
                try:
                    path = self.workspace.path(starts[0]['csv']).with_name('centerline.csv')
                except ValueError:
                    path = self.workspace.path('geometry/unity_reverse_seed/centerline.csv')
                if path.is_file():
                    layers.append(dict(name='Extracted centerline', kind='centerline',
                                       points=self.workspace.read(path, reference_points)))
            centerline_status, centerline_message = 'ready', ''
            if not layers:
                points = self.derived_centerline()
                centerline_status, centerline_message = self.centerline_status, self.centerline_message
                if points:
                    layers.append(dict(name='Extracted map centerline', kind='centerline', points=points))
            reference = (self.autonomous_exports(best).get('raceline') if autonomous
                         else best.get('files', {}).get('raceline'))
            portfolio = {} if autonomous else self.optional('portfolio.json')
            roomiest = portfolio.get('roomiest') or {}
            if roomiest.get('manifest'):
                room = self.optional(roomiest['manifest'])
                room_reference = room.get('files', {}).get('raceline')
                if room_reference and room_reference != reference:
                    layers.append(dict(name='Roomiest certified alternative', kind='roomiest',
                        points=self.workspace.read(room_reference, reference_points)))
            if reference:
                layers.append(dict(name='Best source-validated line', kind='best',
                                   points=self.workspace.read(reference, reference_points)))
            _, config = self.map_payload()
            with Image.open(self.map_paths()[0]) as image:
                return dict(layers=layers, width=image.width, height=image.height,
                            resolution=float(config['resolution']), origin=config['origin'],
                            centerline_status=centerline_status, centerline_message=centerline_message,
                            best_id=best.get('sha256' if autonomous else 'witness_sha256'))

    def download(self, name):
        if self.session is not None:
            evidence = self.session.best_evidence() if name == 'validation.json' else None
            if evidence is None:
                raise FileNotFoundError(name)
            return evidence[1]
        mapping = {'raceline.csv': 'raceline', 'commands.csv': 'raceline_with_witness',
                   'validation.json': 'validation'}
        if name not in mapping:
            raise FileNotFoundError(name)
        if self.is_autonomous():
            best = self.workspace.json('search.json').get('best') or {}
            path = self.autonomous_exports(best).get(mapping[name])
            if not path:
                raise FileNotFoundError(name)
            return path
        best = self.workspace.json('best.json')
        return self.workspace.path(best['files'][mapping[name]])


def read_map_config(path):
    return yaml.safe_load(path.read_text())


def map_png(path):
    buffer = io.BytesIO()
    with Image.open(path) as source:
        source.save(buffer, format='PNG')
    return buffer.getvalue()


class CampaignView:
    """Bounded read-only view of the active input revision's private run."""

    def __init__(self, workspace: Path, work: Path):
        self.workspace = workspace
        self.work = work
        self.job = work.parent
        self.bundle = self.job / 'inputs'
        self.log = LogObserver(self.job / 'worker.log', workspace)

    @lru_cache(maxsize=4)
    def map_payload(self, theme: str) -> tuple[dict, bytes]:
        rel = self.bundle.relative_to(self.workspace)
        cfg = read_ros_yaml(read_bounded(self.workspace, (rel / 'map.yaml').as_posix(), MAX_YAML))
        pixels, _ = decode_pgm(read_bounded(self.workspace, (rel / 'map.pgm').as_posix(), MAX_PGM))
        data = map_image_png(pixels, tuple(cfg[k] for k in ('negate', 'occupied_thresh', 'free_thresh')), theme)
        if len(data) > IMAGE_LIMIT:
            raise ValueError('Map image exceeds its size limit.')
        height, width = pixels.shape
        return dict(width_px=width, height_px=height, origin=cfg['origin'], resolution=cfg['resolution']), data

    def checkpoint(self) -> dict:
        try:
            return read_receipt(self.work / 'optimizer.json')
        except FileNotFoundError:
            return {}

    def export(self, ident: str, checkpoint: dict) -> tuple[dict, dict, Path]:
        if not re.fullmatch('[a-f0-9]{16}', ident):
            raise ValueError('Invalid export ID')
        manifest = self.work / 'exports' / ident / 'manifest.json'
        inputs = read_receipt(self.bundle / 'manifest.json')
        item, report = read_export_evidence(self.work, manifest, inputs, checkpoint['contract'])
        csv = Path(item['files']['raceline'])
        if csv.parent != manifest.parent or csv.suffix != '.csv':
            raise ValueError('Invalid export path')
        sha = export_digest(csv, MAX_CSV)
        if sha != report.get('reference_export', {}).get('sha256') or not item['witness_sha256'].startswith(ident):
            raise ValueError('Export digest differs')
        return dict(id=ident, lap_s=item['lap_s'],
                    reserve_m=report['rollout']['minimum_1ms_footprint_slack_m'],
                    sha256=sha, size=csv.stat().st_size, published=manifest.stat().st_mtime), report, csv

    def exports(self, checkpoint: dict) -> tuple[list[dict], str | None, dict | None]:
        from itertools import islice

        pointer = checkpoint.get('best_manifest')
        if not pointer:
            return [], None, None
        best = Path(pointer).parent.name
        folder = self.work / 'exports'
        if folder.is_symlink() or not folder.is_dir():
            return [], None, None
        rows, best_report = [], None
        names = {path.name for path in islice(folder.iterdir(), 1024)}
        for ident in names | {best}:
            try:
                row, report, _ = self.export(ident, checkpoint)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue
            rows.append(row)
            if ident == best:
                best_report = report
        rows.sort(key=lambda row: (row['lap_s'], -row['reserve_m'], row['id']))
        return rows, best if best_report else None, best_report

    def track(self, ident: str | None, checkpoint: dict, status: dict) -> dict:
        map_data, _ = self.map_payload('dark')
        routes = public_route_preview(dict(routes=status['routes'], selected_route_id=status['selected_route_id']))['routes']
        route = next((route for route in routes if route['id'] == status['selected_route_id']), None)
        layers = []
        if route:
            x, y = zip(*route['preview'])
            layers.append(dict(kind='route', name='Prepared route', x=list(x), y=list(y)))
        if ident:
            _, _, csv = self.export(ident, checkpoint)
            _, values = raceline_geometry(self.workspace, csv.relative_to(self.workspace).as_posix())
            layers.append(dict(kind='raceline', name='Source-certified raceline',
                               x=values['x'], y=values['y'], v=values['v']))
        return dict(map=map_data, layers=layers, revision=status['id'],
                    route_length_m=route['length_m'] if route else None)

    def snapshot(self, status: dict, checkpoint: dict, exports: list[dict],
                 best_id: str | None, report: dict | None) -> dict:
        self.log.poll()
        try:
            clock = read_receipt(self.job / 'clock.json')
        except FileNotFoundError:
            clock = {}
        elapsed = None
        history = []
        if clock.get('id') == status['id'] and type(clock.get('start_wall_ns')) is int:
            start = clock['start_wall_ns'] / 1e9
            end = ((self.job / 'state.json').stat().st_mtime
                   if status['phase'] in ('finished', 'failed') else time.time())
            elapsed = max(0., end - start)
            for row in sorted(exports, key=lambda row: row['published']):
                if not history or row['lap_s'] < history[-1]['lap_s']:
                    history.append(dict(t=max(0., row['published'] - start), lap_s=row['lap_s']))
        stages = list(dict.fromkeys(event['stage'] for event in self.log.events
                                    if event.get('stage') in INPUT_STAGES))
        if checkpoint.get('stage') in INPUT_STAGES and checkpoint['stage'] not in stages:
            stages.append(checkpoint['stage'])
        return dict(revision=status['id'], elapsed_s=elapsed, history=history, stages=stages,
                    ipopt_history=list(self.log.ipopt_points), log_lines=list(self.log.lines),
                    best_id=best_id, acceptance=candidate_acceptance({}, {}, report, archived=True) if report else None)
