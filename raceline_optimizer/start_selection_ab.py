"""A/B of start-line selection for the same-time spatial stage (source-only research tool).

Both arms start from the same certified parent, build four start lines with the
existing generator and run every line through the stages of `run_spatial_proposer`:
warm start, dynamic projection with measured-tick corrections, rigid placement of a
winner, each followed by the unchanged independent 1 ms certification (`certify_witness`). With `--shorten`, each line's last
projected witness also goes through the same one-packet-shorter solve and
certification that the autonomous search's scouts use.

  A  the portfolio's plan: neutral, multiwall and two wall-focused lines, each
     the generator's proxy optimum from its own start
  B  the same plan plus apex lines for the sharpest corner (apex moved along the
     track by +-0.2 and +-0.4 m); four lines are chosen so that their lateral
     offsets differ most at the same stations (`start_diversity.select_distinct`)

The slot scales are the plan's. Nothing here promotes a line, edits a reference
or certifies Unity behaviour; a faster proxy is not a faster lap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

import start_diversity as sd
from spatial_producer import (_module_origins, _require_exact_baseline_arrays, _require_report_duration,
                              _witness_arrays)
from spatial_producer_geometry import Source, Spatial, initializer, scout
from spatial_producer_portfolio import _exact_bits, _parent_coordinates, choose_wall_spans, diversify
from spatial_producer_projection import project

MARGIN = .05
ATTEMPTS = 4
APEX_SHIFTS_M = (-.4, -.2, 0., .2, .4)
TOLERANCES_M = (.002, .010, .020)   # the portfolio's duplicate limit, then 10 mm and 20 mm
REACH_SCALES = (.08, .25, .5, 1.)
SHORTEN_ITERATIONS, SHORTEN_CPU_S = 12, 8.     # the autonomous search's scout budget
SIMULATOR = re.compile(r'^(Unity|AutoDRIVE|RoboRacer)', re.I)     # process names, not command lines


def local_docker_endpoints():
    """Only conventional host-local socket nodes; identity makes aliases one probe."""
    uid = os.getuid()
    run = Path('/run')
    var_run = Path('/var/run')
    user_run = run/'user'/str(uid)
    locations = ((run, (run,), 0), (var_run, (var_run, run), 0), (user_run, (user_run,), uid))
    endpoints = {}
    seen = set()
    for parent, allowed, owner in locations:
        path = parent/'docker.sock'
        try:
            node = path.lstat()  # A socket-node symlink is never accepted.
        except FileNotFoundError:
            continue
        canonical = parent.resolve(strict=True)
        if canonical not in allowed or not stat.S_ISSOCK(node.st_mode) or node.st_uid != owner:
            raise RuntimeError(f'untrusted local Docker socket: {path}')
        identity = (node.st_dev, node.st_ino, node.st_uid)
        if identity not in seen:
            endpoints[canonical/path.name] = identity
            seen.add(identity)
    if not endpoints:
        raise RuntimeError('cannot confirm quiet host: no system or current-user local Docker socket')
    return endpoints


def require_quiet():
    """Sample this host and each recognized, conventional local Docker socket."""
    env = {'PATH': '/usr/bin:/bin', 'HOME': '/', 'LC_ALL': 'C'}
    try:
        names = subprocess.run(['/usr/bin/ps', '-eo', 'comm='], env=env,
                               capture_output=True, text=True, check=True, timeout=5).stdout.splitlines()
        if not any(n.strip() for n in names):
            raise RuntimeError('cannot confirm quiet host: local process listing was empty')
        running = [n for n in names if SIMULATOR.search(n.strip())]
        if running:
            raise RuntimeError(f'simulator or Unity process is running: {running[0]}')
        endpoints = local_docker_endpoints()
        for path in endpoints:
            containers = subprocess.run(['/usr/bin/docker', f'--host=unix://{path}', 'ps', '--quiet'],
                                        env=env, capture_output=True, text=True, check=True, timeout=5).stdout.split()
            if containers:
                raise RuntimeError(f'a container is running on the local Docker socket: {path}')
        if local_docker_endpoints() != endpoints:
            raise RuntimeError('local Docker socket identity changed during the quiet-host check')
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('cannot confirm quiet host and local Docker; aborting research') from exc


class QuietChecks:
    def __init__(self):
        self.last = -math.inf
        self.failure = None

    def check(self):
        if self.failure is not None:
            raise RuntimeError('quiet-host check already failed; refusing to continue') from self.failure
        try:
            require_quiet()
        except RuntimeError as exc:
            self.failure = exc
            raise
        self.last = time.monotonic()

    def poll(self):
        # Stock direction/project loops may call hundreds of times per second.
        # Stage starts always check; within loops sample without subprocess per trial.
        if time.monotonic()-self.last >= 1.:
            self.check()
        return False  # placement's cancellation poll expects a bool


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def exact_snapshot(path, limit):
    path = Path(path).absolute()
    if path.resolve(strict=True) != path:
        raise ValueError(f'not an exact local input file: {path.name}')
    def identity(value):
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
            raise ValueError(f'not a nonempty bounded regular input file: {path.name}')
        raw = stream.read(limit+1)
        if (len(raw) != before.st_size or identity(os.fstat(stream.fileno())) != identity(before)
                or identity(path.lstat()) != identity(before)):
            raise ValueError(f'input changed while reading: {path.name}')
    return raw


def output_path(repo, output):
    output = Path(output).absolute()
    if (output.resolve() != output or output.is_relative_to(repo) or repo.is_relative_to(output)
            or not output.parent.is_dir()):
        raise ValueError('use a new, non-symlink output beneath an existing folder outside the checkout')
    if output.exists():
        raise FileExistsError('refusing to overwrite an existing research output')
    return output


def inspect_inputs(repo, parent, map_path, output):
    repo = Path(repo).resolve(strict=True)
    if repo != Path(__file__).resolve().parents[1]:
        raise ValueError('run the research script from the exact selected checkout')
    output = output_path(repo, output)
    witness = exact_snapshot(Path(parent)/'witness.npz', 8_000_000)
    with ZipFile(BytesIO(witness)) as archive:
        entries = archive.infolist()
        if (len(entries) > 24 or len({e.filename for e in entries}) != len(entries)
                or sum(e.file_size for e in entries) > 8_000_000):
            raise ValueError('unbounded or ambiguous witness archive')
    with np.load(BytesIO(witness), allow_pickle=False) as archive:
        archived_source = str(archive['source_sha256'].item())
    if not re.fullmatch(r'[0-9a-f]{64}', archived_source):
        raise ValueError('invalid archived witness source identity')
    # Old toolchains can change the stored source ID; no old certificate is used.
    # Validate raw shape/bounds now; stock fresh replay supplies the current proof.
    _, winding, count = _witness_arrays(BytesIO(witness), archived_source)
    map_path = Path(map_path)
    pgm = exact_snapshot(map_path, 16_000_000)
    yaml = exact_snapshot(map_path.with_suffix('.yaml'), 65_536)
    practice = repo/'f1tenth_planning/maps/practice.pgm'
    if (pgm != exact_snapshot(practice, 16_000_000)
            or yaml != exact_snapshot(practice.with_suffix('.yaml'), 65_536)):
        raise ValueError('research requires the exact Practice raster and matching YAML from this checkout')
    return repo, output, {'witness.npz': witness, 'practice.pgm': pgm, 'practice.yaml': yaml}, count, winding


def _must_be_artifact(path, root):
    if path.resolve(strict=True) != path or not path.is_relative_to(root) or not path.is_file():
        raise ValueError('source replay must use exact local research artifacts')


def _source_trace(trace_raw, witness_raw, count):
    # Decode the same immutable bytes we hash, not another open of their paths.
    with np.load(BytesIO(trace_raw), allow_pickle=False) as trace, np.load(BytesIO(witness_raw), allow_pickle=False) as witness:
        states = trace['state']
        if (states.shape != (21, 25*count+1) or not np.isfinite(states).all()
                or float(trace['dt_s']) != .001 or float(trace['command_dt_s']) != .025
                or not _exact_bits(trace['commands'], witness['controls'])
                or not _exact_bits(states[:,0], witness['state'][:,0])):
            raise ValueError('fresh dense trace disagrees with exact held commands and initial state')
    return states


def _original_input_bytes(ctx, raw):
    if raw != ctx.output/'inputs/witness.npz':
        raise ValueError('parent replay requires the exact frozen witness path')
    contents = exact_snapshot(raw, 8_000_000)
    if digest(contents) != ctx.hashes['witness.npz']:
        raise ValueError('frozen parent witness changed before replay')
    return contents


def validated_trace(ctx, record):
    """Reuse a completed same-duration replay only if it still has the same bytes."""
    if (record['passed'] is not True or record['hold_count'] != ctx.hold_count
            or record['winding'] != ctx.winding):
        raise ValueError('diversity requires a validated same-duration trace')
    witness = Path(record['witness'])
    trace = witness.with_name('source_trace.npz')
    receipt = witness.with_name('report.json')
    for path in (witness, trace, receipt):
        _must_be_artifact(path, ctx.output)
    copied_raw = exact_snapshot(witness, 8_000_000)
    trace_raw = exact_snapshot(trace, 8_000_000)
    if (digest(copied_raw) != record['witness_sha256'] or digest(trace_raw) != record['trace_sha256']
            or digest(exact_snapshot(receipt, 8_000_000)) != record['report_sha256']
            or _witness_arrays(BytesIO(copied_raw), ctx.digest, expected_count=ctx.hold_count)[1] != ctx.winding):
        raise ValueError('validated diversity replay artifacts changed')
    return _source_trace(trace_raw, copied_raw, ctx.hold_count)


def replay_checked(ctx, raw, folder, count, *, original=False):
    from command_ocp import certify_witness
    ctx.quiet.check()
    ctx.check_map()
    _module_origins(ctx.repo)
    _must_be_artifact(raw, ctx.output)
    raw_bytes = _original_input_bytes(ctx, raw) if original else exact_snapshot(raw, 8_000_000)
    if not original and _witness_arrays(BytesIO(raw_bytes), ctx.digest, expected_count=count)[1] != ctx.winding:
        raise ValueError('candidate changes parent winding')
    original_hash = digest(raw_bytes)
    report = certify_witness(ctx.repo, raw, ctx.map, folder, margin=MARGIN, rear_slip_limit=None)
    ctx.check_map()
    copied = folder/'witness.npz'
    trace = folder/'source_trace.npz'
    report_path = folder/'report.json'
    for path in (copied, trace, report_path):
        _must_be_artifact(path, ctx.output)
    copied_raw = exact_snapshot(copied, 8_000_000)
    trace_raw = exact_snapshot(trace, 8_000_000)
    report_raw = exact_snapshot(report_path, 8_000_000)
    rollout = report['rollout']
    _require_report_duration(report, count)
    if (report['status'] not in ('source_witness_passed', 'no_validated_witness')
            or report['original_witness_sha256'] != original_hash or sha(raw) != original_hash
            or report['original_witness'] != str(raw) or report['source_plant_sha256'] != ctx.digest
            or report['map_sha256'] != ctx.hashes['practice.pgm'] or report['required_margin_m'] != MARGIN
            or report['rear_slip_limit'] is not None or report['unity_validated'] is not False
            or report['mpc_validated'] is not False or report['runtime_promoted'] is not False
            or rollout['recursive_start_only'] is not True or type(rollout['reset_count']) is not int
            or rollout['reset_count'] != 0 or rollout['source_trace'] != str(trace)
            or rollout['clearance_measurement']['source_tick_s'] != .001
            or json.loads(report_raw) != report):
        raise ValueError('fresh replay does not bind the exact source, witness, map and policy')
    _require_exact_baseline_arrays(BytesIO(raw_bytes), BytesIO(copied_raw))
    if _witness_arrays(BytesIO(copied_raw), ctx.digest, expected_count=count)[1] != ctx.winding:
        raise ValueError('fresh replay changes parent winding')
    states = _source_trace(trace_raw, copied_raw, count)
    slack, xy = float(rollout['minimum_1ms_footprint_slack_m']), float(rollout['full_lap_xy_max_m'])
    if not math.isfinite(slack) or not math.isfinite(xy) or xy < 0.:
        raise ValueError('fresh replay has invalid physical metrics')
    passed = (report['status'] == 'source_witness_passed' and slack >= 0. and xy <= .05
              and rollout['source_tick_perimeter_validated'] is True)
    return dict(status=report['status'], lap_s=report['trial_lap_s'], slack_m=slack, slack_mm=1e3*slack,
                xy_err_m=xy, witness=str(copied), passed=passed, hold_count=count, winding=ctx.winding,
                witness_sha256=digest(copied_raw), trace_sha256=digest(trace_raw),
                report_sha256=digest(report_raw)), states


def sha(path):
    return digest(Path(path).read_bytes())


def hausdorff_m(a, b):
    return float(max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()))


class Context:
    def __init__(self, repo, parent, map_path, output):
        repo, output, frozen, self.hold_count, self.winding = inspect_inputs(repo, parent, map_path, output)
        _module_origins(repo)
        self.quiet = QuietChecks()
        self.quiet.check()
        output.mkdir(mode=0o700)
        inputs = output/'inputs'
        inputs.mkdir(mode=0o700)
        for name, raw in frozen.items():
            with (inputs/name).open('xb') as stream:
                stream.write(raw)
        self.repo, self.parent, self.map, self.output = repo, output/'baseline', inputs/'practice.pgm', output
        self.hashes = {name: digest(raw) for name, raw in frozen.items()}
        self.check_map()
        self.quiet.check()
        from command_ocp import production_command_map
        _module_origins(repo)
        raw = inputs/'witness.npz'
        _original_input_bytes(self, raw)
        self.model, self.digest = production_command_map(repo, repo/'build_task/command_ocp')
        baseline, states = replay_checked(self, raw, self.parent, self.hold_count, original=True)
        if not baseline['passed']:
            raise ValueError('parent failed fresh independent 50 mm source replay')
        self.trace = self.parent/'source_trace.npz'
        self.trace_hash = baseline['trace_sha256']
        self.parent_hashes = {'witness.npz': baseline['witness_sha256'], 'report.json': baseline['report_sha256']}
        self.check_parent()
        with (output/'parent-replay.json').open('x') as stream:
            json.dump(dict(inputs_sha256=self.hashes, source_sha256=self.digest, trace_sha256=self.trace_hash,
                           witness_sha256=self.parent_hashes['witness.npz'], report_sha256=self.parent_hashes['report.json'],
                           parent_count=self.hold_count, winding=self.winding, source_only=True), stream, indent=1)
        self.floor = baseline['slack_m']
        self.reserve = max(.018, self.floor+.008)
        self.src = Source(self.trace, self.map, MARGIN, self.reserve)
        self.knots = self.src.knots(True, sd.KNOTS)
        self.mesh = Spatial(self.src, self.knots, 2048)      # common stations for every comparison
        xy, station, normals = _parent_coordinates(states)
        from map_track import MapGrid, _FOOTPRINT_UNSAMPLED_CORRECTION
        from rigid_pose_polish import footprint_points
        grid = MapGrid.load(self.map)
        def slack(offset=None):
            probes = footprint_points(states[:, :-1])
            if offset is not None:
                probes = probes+offset[:, None, :]
            return grid.distance(probes).min(axis=1)-_FOOTPRINT_UNSAMPLED_CORRECTION-MARGIN
        self.spans = choose_wall_spans(station, slack(), slack(.003*normals), slack(-.003*normals))
        seed = ':'.join(self.hashes[n] for n in ('witness.npz', 'practice.pgm', 'practice.yaml'))
        self.plan = diversify(self.spans, attempts=ATTEMPTS, seed_material=seed)

    def check_map(self):
        if (sha(self.map) != self.hashes['practice.pgm']
                or sha(self.map.with_suffix('.yaml')) != self.hashes['practice.yaml']):
            raise ValueError('frozen Practice raster or YAML changed')

    def check_parent(self):
        self.check_map()
        if (sha(self.trace) != self.trace_hash
                or any(sha(self.parent/name) != value for name, value in self.parent_hashes.items())):
            raise ValueError('fresh parent replay artifacts changed')

    def generate(self, config):
        self.quiet.check()
        self.check_parent()
        return scout(self.trace, self.map, MARGIN, self.reserve, config['seed'], config['basin'],
                     self.quiet.poll, focus=config['focus'])[2]


def lines_a(ctx):
    return [dict(name=f'A{i}-{c["kind"]}', coefficients=ctx.generate(c), scale=c['scale'])
            for i, c in enumerate(ctx.plan)]


def lines_b(ctx):
    pool = lines_a(ctx)
    ctx.quiet.check()
    ctx.check_parent()
    corner, free_apex, apex = sd.apex_lines(ctx.trace, ctx.map, MARGIN, ctx.reserve, APEX_SHIFTS_M,
                                            corner_m=None, seed=ctx.plan[0]['seed'], poll=ctx.quiet.poll)
    pool += [dict(name=f'B-apex{shift:+.1f}', coefficients=c) for shift, c in apex.items() if shift != 0.]
    corner_rows = {f'{shift:+.1f}': sd.corner_row(ctx.mesh, sd.profile(ctx.mesh, c), corner)
                   for shift, c in sorted(apex.items())}
    offsets = [sd.profile(ctx.mesh, p['coefficients'])['offset_m'] for p in pool]
    chosen = sd.select_distinct(offsets, ATTEMPTS, anchor=0)      # anchor: the plan's neutral line
    scales = [c['scale'] for c in ctx.plan]
    return [dict(pool[i], scale=scales[slot]) for slot, i in enumerate(chosen)], dict(
        corner_station_m=corner, unpinned_apex_offset_m=free_apex, corner=corner_rows, pool=[p['name'] for p in pool],
        chosen=[pool[i]['name'] for i in chosen])


def certify(ctx, candidate, folder, *, shorter=False):
    result, _ = replay_checked(ctx, candidate, folder, ctx.hold_count-int(shorter))
    return result


def run_line(ctx, line, folder, clock):
    """Warm start, projection with measured-tick corrections, independent certification."""
    from command_ocp import save_command_checkpoint, seed_dynamic_defect
    ctx.quiet.check()
    ctx.check_parent()
    folder.mkdir(parents=True)
    x, u, digest = initializer(ctx.src, ctx.knots, line['coefficients'], line['scale'], ctx.parent, ctx.repo)
    start = folder/'initializer.npz'
    save_command_checkpoint(start, x, u, digest, seed_dynamic_defect(ctx.model, x, u, 1), -1)
    trials = []
    for i in range(4):
        ctx.quiet.check()
        ctx.check_map()
        stage = 'projection' if i == 0 else f'tick-correction-{i}'
        project(start, folder/stage, repo=ctx.repo, map_path=ctx.map, margin=MARGIN,
                trace=None if i == 0 else start.with_name('source_trace.npz'),
                reserve=max(.0015, ctx.floor+.0015), poll=ctx.quiet.poll)
        trial = dict(stage=stage, **certify(ctx, folder/stage/'witness.npz', folder/f'{stage}-replay'))
        trial['elapsed_s'] = clock()
        trials.append(trial)
        if trial['passed'] and trial['slack_mm'] > 1e3*ctx.floor or trial['xy_err_m'] > .05:
            break
        start = Path(trial['witness'])
    winner = [t for t in trials if t['passed'] and t['slack_mm'] > 1e3*ctx.floor]
    if winner:
        ctx.quiet.check()
        ctx.check_map()
        from placement_search import search_certified_placement
        placed = search_certified_placement(repo=ctx.repo, witness=Path(winner[0]['witness']), map_path=ctx.map,
                                            output=folder/'placement', margin=MARGIN, rear_slip_limit=None,
                                            cancel_requested=ctx.quiet.poll)
        if placed is not None:
            trial = dict(stage='placement', **certify(ctx, placed, folder/'placement-replay'))
            trial['elapsed_s'] = clock()
            trials.append(trial)
    return trials


def shorten(ctx, line, trials, folder, clock):
    """One packet shorter, with the autonomous search's scout budget; then independent certification."""
    from command_ocp import solve_witness
    ctx.quiet.check()
    ctx.check_map()
    seed = Path(trials[-1]['witness'])
    t0 = time.monotonic()
    report = solve_witness(repo=ctx.repo, checkpoint=None, mesh=None, audit=None, map_path=ctx.map,
                           output=folder, count=ctx.hold_count-1, command_seed=seed, workers=1,
                           iterations=SHORTEN_ITERATIONS, cpu_seconds=SHORTEN_CPU_S, margin=MARGIN,
                           cancel_requested=ctx.quiet.poll)
    result = dict(solve_s=time.monotonic()-t0, residual=report.get('max_constraint_violation'),
                  termination=report.get('termination_reason'))
    result.update(certify(ctx, folder/'witness.npz', folder.with_name(folder.name+'-replay'), shorter=True))
    result['elapsed_s'] = clock()
    return result


def run_arm(ctx, arm, with_shortening):
    ctx.quiet.check()
    root = ctx.output/arm
    root.mkdir(parents=True)
    t0 = time.monotonic()
    clock = lambda: time.monotonic()-t0
    lines, extra = (lines_a(ctx), {}) if arm == 'A' else lines_b(ctx)
    found_s = clock()
    applied = [ln['scale']*(ctx.mesh.B@ln['coefficients']) for ln in lines]
    full = [ctx.mesh.B@ln['coefficients'] for ln in lines]
    gaps = lambda o: [1e3*sd.separation_m(o[i], o[j]) for i in range(len(o)) for j in range(i)]
    result = dict(arm=arm, find_s=found_s, names=[ln['name'] for ln in lines], scales=[ln['scale'] for ln in lines],
                  full_separation_mm=gaps(full), applied_separation_mm=gaps(applied),
                  applied_distinct={f'{1e3*t:g}mm': sd.distinct_count(applied, t) for t in TOLERANCES_M},
                  proxy_s=[sd.profile(ctx.mesh, ln['scale']*ln['coefficients'])['proxy_s'] for ln in lines],
                  proxy_full_s=[sd.profile(ctx.mesh, ln['coefficients'])['proxy_s'] for ln in lines],
                  slack_full_mm=[1e3*sd.profile(ctx.mesh, ln['coefficients'])['min_slack_m'] for ln in lines],
                  lines=[], **extra)
    for i, line in enumerate(lines):
        folder = root/f'line-{i}'
        trials = run_line(ctx, line, folder, clock)
        entry = dict(name=line['name'], trials=trials)
        if with_shortening:
            entry['shortened'] = shorten(ctx, line, trials, root/f'short-{i}', clock)
        result['lines'].append(entry)
    result['total_s'] = clock()
    valid = [t for e in result['lines'] for t in e['trials'] if t['passed']]
    result['first_valid_same_duration_s'] = min((t['elapsed_s'] for t in valid), default=None)
    result['valid_same_duration_trials'] = len(valid)
    result['best_lap_s'] = min([t['lap_s'] for t in valid]+[e['shortened']['lap_s'] for e in result['lines']
                                if e.get('shortened', {}).get('passed')], default=None)
    shorter = [e['shortened'] for e in result['lines'] if e.get('shortened', {}).get('passed')]
    result['valid_shorter_trials'] = len(shorter)
    result['first_valid_shorter_s'] = min((t['elapsed_s'] for t in shorter), default=None)
    result['best_shorter_clearance_mm'] = max((t['slack_mm'] for t in shorter), default=None)
    result['best_same_duration_clearance_mm'] = max((t['slack_mm'] for t in valid), default=None)
    best = {}
    for e in result['lines']:
        winners = [t for t in e['trials'] if t['passed']]
        if winners:
            best[e['name']] = max(winners, key=lambda t: t['slack_mm'])
    traces = [validated_trace(ctx, record)[:2].T for record in best.values()]
    result['validated_same_duration_distinct'] = {f'{1e3*t:g}mm': sd.distinct_count(traces, t, hausdorff_m) for t in TOLERANCES_M}
    (root/'result.json').write_text(json.dumps(result, indent=1, default=float))
    return result


def run_control(ctx):
    """The autonomous search's own one-packet-shorter scouts, started from the parent line itself."""
    from command_ocp import solve_witness
    results = {}
    for method in ('drop', 'dense'):
        ctx.quiet.check()
        ctx.check_parent()
        folder = ctx.output/f'control-{method}'
        t0 = time.monotonic()
        report = solve_witness(repo=ctx.repo, checkpoint=None, mesh=None, audit=None, map_path=ctx.map,
                               output=folder, count=ctx.hold_count-1, command_seed=ctx.parent/'witness.npz',
                               workers=1, iterations=SHORTEN_ITERATIONS, cpu_seconds=SHORTEN_CPU_S,
                               margin=MARGIN, shorten_packet=method == 'drop', cancel_requested=ctx.quiet.poll)
        results[method] = dict(solve_s=time.monotonic()-t0, residual=report.get('max_constraint_violation'),
                               termination=report.get('termination_reason'),
                               **certify(ctx, folder/'witness.npz', ctx.output/f'control-{method}-replay', shorter=True))
    (ctx.output/'control.json').write_text(json.dumps(results, indent=1, default=float))
    return results


def run_reach(ctx):
    """How much of the generator's neutral line the dynamic projection can follow (one projection each)."""
    from command_ocp import save_command_checkpoint, seed_dynamic_defect
    line = ctx.generate(ctx.plan[0])
    results = {}
    for scale in REACH_SCALES:
        ctx.quiet.check()
        ctx.check_parent()
        folder = ctx.output/f'reach-{scale:g}'
        folder.mkdir(parents=True)
        x, u, digest = initializer(ctx.src, ctx.knots, line, scale, ctx.parent, ctx.repo)
        save_command_checkpoint(folder/'initializer.npz', x, u, digest, seed_dynamic_defect(ctx.model, x, u, 1), -1)
        residual = project(folder/'initializer.npz', folder/'projection', repo=ctx.repo, map_path=ctx.map,
                           margin=MARGIN, trace=None, reserve=max(.0015, ctx.floor+.0015), poll=ctx.quiet.poll)
        info = json.loads((folder/'projection/projection.json').read_text())
        results[f'{scale:g}'] = dict(
            asked_offset_mm=1e3*float(np.abs(scale*(ctx.mesh.B@line)).max()), projection_residual=residual,
            iterations=len(info['history'])-1, moved_mm=1e3*info['max_move_from_initial_path_m'],
            **certify(ctx, folder/'projection/witness.npz', folder/'replay'))
    (ctx.output/'reach.json').write_text(json.dumps(results, indent=1, default=float))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--parent', type=Path, required=True,
                        help='folder containing the witness.npz to independently certify again')
    parser.add_argument('--map', dest='map_path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new folder, outside the repository')
    parser.add_argument('--arms', nargs='*', choices=('A', 'B'), default=['A', 'B'])
    parser.add_argument('--reach', action='store_true', help='also project the neutral line at 8, 25, 50 and 100 %%')
    parser.add_argument('--shorten', action='store_true')
    parser.add_argument('--control', action='store_true',
                        help='also run the search\'s own drop and dense scouts from the parent')
    args = parser.parse_args(argv)
    ctx = Context(args.repo, args.parent, args.map_path, args.output)
    for arm in args.arms:
        result = run_arm(ctx, arm, args.shorten)
        print(json.dumps({k: v for k, v in result.items() if k not in ('lines', 'corner')}, default=float), flush=True)
    if args.control:
        print(json.dumps(dict(control=run_control(ctx)), default=float), flush=True)
    if args.reach:
        print(json.dumps(dict(reach=run_reach(ctx)), default=float), flush=True)


if __name__ == '__main__':
    main()
