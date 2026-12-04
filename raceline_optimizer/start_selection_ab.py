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
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import start_diversity as sd
from spatial_producer_geometry import Source, Spatial, initializer, scout
from spatial_producer_portfolio import _parent_coordinates, _trace_data, choose_wall_spans, diversify
from spatial_producer_projection import project

MARGIN = .05
ATTEMPTS = 4
APEX_SHIFTS_M = (-.4, -.2, 0., .2, .4)
TOLERANCES_M = (.002, .010, .020)   # the portfolio's duplicate limit, then 10 mm and 20 mm
REACH_SCALES = (.08, .25, .5, 1.)
SHORTEN_ITERATIONS, SHORTEN_CPU_S = 12, 8.     # the autonomous search's scout budget
SIMULATOR = re.compile(r'^(Unity|AutoDRIVE|RoboRacer)', re.I)     # process names, not command lines


def require_quiet():
    """Refuse to run next to a simulator or Unity player on this host."""
    names = subprocess.run(['ps', '-eo', 'comm='], capture_output=True, text=True, check=True).stdout.splitlines()
    running = [n for n in names if SIMULATOR.search(n.strip())]
    if running:
        raise RuntimeError(f'simulator or Unity process is running: {running[0]}')
    if subprocess.run(['docker', 'ps', '-q'], capture_output=True, text=True).stdout.split():
        raise RuntimeError('a docker container is running')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hausdorff_m(a, b):
    return float(max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()))


class Context:
    def __init__(self, repo, parent, map_path, output):
        from command_ocp import production_command_map
        self.repo, self.parent, self.map, self.output = repo, parent, map_path, output
        self.trace = parent/'source_trace.npz'
        report = json.loads((parent/'report.json').read_text())
        self.floor = float(report['rollout']['minimum_1ms_footprint_slack_m'])
        self.reserve = max(.018, self.floor+.008)
        self.model, self.digest = production_command_map(repo, repo/'build_task/command_ocp')
        self.src = Source(self.trace, map_path, MARGIN, self.reserve)
        self.knots = self.src.knots(True, sd.KNOTS)
        self.mesh = Spatial(self.src, self.knots, 2048)      # common stations for every comparison
        self.hold_count = np.load(parent/'witness.npz')['controls'].shape[1]
        states = _trace_data(parent/'witness.npz', self.hold_count)
        xy, station, normals = _parent_coordinates(states)
        from map_track import MapGrid, _FOOTPRINT_UNSAMPLED_CORRECTION
        from rigid_pose_polish import footprint_points
        grid = MapGrid.load(map_path)
        def slack(offset=None):
            probes = footprint_points(states[:, :-1])
            if offset is not None:
                probes = probes+offset[:, None, :]
            return grid.distance(probes).min(axis=1)-_FOOTPRINT_UNSAMPLED_CORRECTION-MARGIN
        self.spans = choose_wall_spans(station, slack(), slack(.003*normals), slack(-.003*normals))
        seed = f'{sha(parent/"witness.npz")}:{sha(map_path)}:{sha(map_path.with_suffix(".yaml"))}'
        self.plan = diversify(self.spans, attempts=ATTEMPTS, seed_material=seed)

    def generate(self, config):
        return scout(self.trace, self.map, MARGIN, self.reserve, config['seed'], config['basin'],
                     lambda: None, focus=config['focus'])[2]


def lines_a(ctx):
    return [dict(name=f'A{i}-{c["kind"]}', coefficients=ctx.generate(c), scale=c['scale'])
            for i, c in enumerate(ctx.plan)]


def lines_b(ctx):
    pool = lines_a(ctx)
    corner, free_apex, apex = sd.apex_lines(ctx.trace, ctx.map, MARGIN, ctx.reserve, APEX_SHIFTS_M,
                                            corner_m=None, seed=ctx.plan[0]['seed'])
    pool += [dict(name=f'B-apex{shift:+.1f}', coefficients=c) for shift, c in apex.items() if shift != 0.]
    corner_rows = {f'{shift:+.1f}': sd.corner_row(ctx.mesh, sd.profile(ctx.mesh, c), corner)
                   for shift, c in sorted(apex.items())}
    offsets = [sd.profile(ctx.mesh, p['coefficients'])['offset_m'] for p in pool]
    chosen = sd.select_distinct(offsets, ATTEMPTS, anchor=0)      # anchor: the plan's neutral line
    scales = [c['scale'] for c in ctx.plan]
    return [dict(pool[i], scale=scales[slot]) for slot, i in enumerate(chosen)], dict(
        corner_station_m=corner, unpinned_apex_offset_m=free_apex, corner=corner_rows, pool=[p['name'] for p in pool],
        chosen=[pool[i]['name'] for i in chosen])


def certify(ctx, candidate, folder):
    from command_ocp import certify_witness
    report = certify_witness(ctx.repo, candidate, ctx.map, folder, margin=MARGIN)
    slack = float(report['rollout']['minimum_1ms_footprint_slack_m'])
    return dict(status=report['status'], lap_s=report['trial_lap_s'], slack_mm=1e3*slack,
                xy_err_m=report['rollout']['full_lap_xy_max_m'], witness=str(folder/'witness.npz'),
                passed=report['status'] == 'source_witness_passed' and math.isfinite(slack) and slack >= 0.)


def run_line(ctx, line, folder, clock):
    """Warm start, projection with measured-tick corrections, independent certification."""
    from command_ocp import save_command_checkpoint, seed_dynamic_defect
    folder.mkdir(parents=True)
    x, u, digest = initializer(ctx.src, ctx.knots, line['coefficients'], line['scale'], ctx.parent, ctx.repo)
    start = folder/'initializer.npz'
    save_command_checkpoint(start, x, u, digest, seed_dynamic_defect(ctx.model, x, u, 1), -1)
    trials = []
    for i in range(4):
        require_quiet()
        stage = 'projection' if i == 0 else f'tick-correction-{i}'
        project(start, folder/stage, repo=ctx.repo, map_path=ctx.map, margin=MARGIN,
                trace=None if i == 0 else start.with_name('source_trace.npz'),
                reserve=max(.0015, ctx.floor+.0015), poll=lambda: None)
        trial = dict(stage=stage, **certify(ctx, folder/stage/'witness.npz', folder/f'{stage}-replay'))
        trial['elapsed_s'] = clock()
        trials.append(trial)
        if trial['passed'] and trial['slack_mm'] > 1e3*ctx.floor or trial['xy_err_m'] > .05:
            break
        start = Path(trial['witness'])
    winner = [t for t in trials if t['passed'] and t['slack_mm'] > 1e3*ctx.floor]
    if winner:
        from placement_search import search_certified_placement
        placed = search_certified_placement(repo=ctx.repo, witness=Path(winner[0]['witness']), map_path=ctx.map,
                                            output=folder/'placement', margin=MARGIN, rear_slip_limit=None,
                                            cancel_requested=lambda: False)
        if placed is not None:
            trial = dict(stage='placement', **certify(ctx, placed, folder/'placement-replay'))
            trial['elapsed_s'] = clock()
            trials.append(trial)
    return trials


def shorten(ctx, line, trials, folder, clock):
    """One packet shorter, with the autonomous search's scout budget; then independent certification."""
    from command_ocp import solve_witness
    require_quiet()
    seed = Path(trials[-1]['witness'])
    t0 = time.monotonic()
    report = solve_witness(repo=ctx.repo, checkpoint=None, mesh=None, audit=None, map_path=ctx.map,
                           output=folder, count=ctx.hold_count-1, command_seed=seed, workers=1,
                           iterations=SHORTEN_ITERATIONS, cpu_seconds=SHORTEN_CPU_S, margin=MARGIN)
    result = dict(solve_s=time.monotonic()-t0, residual=report.get('max_constraint_violation'),
                  termination=report.get('termination_reason'))
    result.update(certify(ctx, folder/'witness.npz', folder.with_name(folder.name+'-replay')))
    result['elapsed_s'] = clock()
    return result


def run_arm(ctx, arm, with_shortening):
    root = ctx.output/arm
    root.mkdir(parents=True)
    t0 = time.monotonic()
    clock = lambda: time.monotonic()-t0
    require_quiet()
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
    result['first_valid_s'] = min((t['elapsed_s'] for t in valid), default=None)
    result['valid_trials'] = len(valid)
    result['best_lap_s'] = min([t['lap_s'] for t in valid]+[e['shortened']['lap_s'] for e in result['lines']
                                if e.get('shortened', {}).get('passed')], default=None)
    result['best_clearance_mm'] = max((t['slack_mm'] for t in valid), default=None)
    best = {}
    for e in result['lines']:
        winners = [t for t in e['trials'] if t['passed']]
        if winners:
            best[e['name']] = max(winners, key=lambda t: t['slack_mm'])['witness']
    traces = [np.load(Path(w).with_name('source_trace.npz'))['state'][:2].T for w in best.values()]
    result['validated_distinct'] = {f'{1e3*t:g}mm': sd.distinct_count(traces, t, hausdorff_m) for t in TOLERANCES_M}
    (root/'result.json').write_text(json.dumps(result, indent=1, default=float))
    return result


def run_control(ctx):
    """The autonomous search's own one-packet-shorter scouts, started from the parent line itself."""
    from command_ocp import solve_witness
    results = {}
    for method in ('drop', 'dense'):
        require_quiet()
        folder = ctx.output/f'control-{method}'
        t0 = time.monotonic()
        report = solve_witness(repo=ctx.repo, checkpoint=None, mesh=None, audit=None, map_path=ctx.map,
                               output=folder, count=ctx.hold_count-1, command_seed=ctx.parent/'witness.npz',
                               workers=1, iterations=SHORTEN_ITERATIONS, cpu_seconds=SHORTEN_CPU_S,
                               margin=MARGIN, shorten_packet=method == 'drop')
        results[method] = dict(solve_s=time.monotonic()-t0, residual=report.get('max_constraint_violation'),
                               termination=report.get('termination_reason'),
                               **certify(ctx, folder/'witness.npz', ctx.output/f'control-{method}-replay'))
    (ctx.output/'control.json').write_text(json.dumps(results, indent=1, default=float))
    return results


def run_reach(ctx):
    """How much of the generator's neutral line the dynamic projection can follow (one projection each)."""
    from command_ocp import save_command_checkpoint, seed_dynamic_defect
    line = ctx.generate(ctx.plan[0])
    results = {}
    for scale in REACH_SCALES:
        require_quiet()
        folder = ctx.output/f'reach-{scale:g}'
        folder.mkdir(parents=True)
        x, u, digest = initializer(ctx.src, ctx.knots, line, scale, ctx.parent, ctx.repo)
        save_command_checkpoint(folder/'initializer.npz', x, u, digest, seed_dynamic_defect(ctx.model, x, u, 1), -1)
        residual = project(folder/'initializer.npz', folder/'projection', repo=ctx.repo, map_path=ctx.map,
                           margin=MARGIN, trace=None, reserve=max(.0015, ctx.floor+.0015), poll=lambda: None)
        info = json.loads((folder/'projection/projection.json').read_text())
        results[f'{scale:g}'] = dict(
            asked_offset_mm=1e3*float(np.abs(scale*(ctx.mesh.B@line)).max()), projection_residual=residual,
            iterations=len(info['history'])-1, moved_mm=1e3*info['max_move_from_initial_path_m'],
            **certify(ctx, folder/'projection/witness.npz', folder/'replay'))
    (ctx.output/'reach.json').write_text(json.dumps(results, indent=1, default=float))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--parent', type=Path, required=True,
                        help='folder with the certified witness, its report.json and source_trace.npz')
    parser.add_argument('--map', dest='map_path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new folder, outside the repository')
    parser.add_argument('--arms', nargs='*', choices=('A', 'B'), default=['A', 'B'])
    parser.add_argument('--reach', action='store_true', help='also project the neutral line at 8, 25, 50 and 100 %%')
    parser.add_argument('--shorten', action='store_true')
    parser.add_argument('--control', action='store_true',
                        help='also run the search\'s own drop and dense scouts from the parent')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ctx = Context(args.repo.resolve(), args.parent.resolve(), args.map_path.resolve(), args.output.resolve())
    for arm in args.arms:
        result = run_arm(ctx, arm, args.shorten)
        print(json.dumps({k: v for k, v in result.items() if k not in ('lines', 'corner')}, default=float), flush=True)
    if args.control:
        print(json.dumps(dict(control=run_control(ctx)), default=float), flush=True)
    if args.reach:
        print(json.dumps(dict(reach=run_reach(ctx)), default=float), flush=True)


if __name__ == '__main__':
    main()
