"""Bounded, unattended offline search over exact command-packet witnesses.

Every incumbent is independently accepted by the existing source certifier.
Scouts only determine how to allocate this run's budget; unsuccessful scouts
are not lower bounds. No Unity, MPC, or runtime promotion occurs here.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal

import numpy as np

from command_campaign import file_hash, unused_directory
from command_ocp import (certify_witness, production_command_map, reported_clearance_cuts,
                         save_json_checkpoint, solve_witness, validate_margin,
                         validate_rear_slip_limit)

DT = .025
MIN_PACKETS = 30
SCHEMA = 'sdu-apex-autonomous-search/v1'


def witness_shape(path):
    with np.load(path, allow_pickle=False) as data:
        if str(data['schema'].item()) != 'production-command-ocp/v1' or float(data['dt_s']) != DT:
            raise ValueError(f'not an exact command-packet archive: {path}')
        x, u = data['state'], data['controls']
        if (u.ndim != 2 or u.shape[0] != 2 or u.shape[1] < MIN_PACKETS or
                x.shape != (21, u.shape[1]+1) or not np.isfinite(x).all() or
                not np.isfinite(u).all()):
            raise ValueError(f'invalid command archive dimensions or values: {path}')
        winding = round(float(x[2, -1]-x[2, 0]) / (2*math.pi))
        if abs(winding) != 1:
            raise ValueError(f'not one complete oriented circuit: {path}')
        return u.shape[1], winding


def scout_plan(count, minimum, depth=0):
    """Cover three targets per round and widen to distinct durations after stalls."""
    if type(depth) is not int or depth < 0:
        raise ValueError('invalid widening depth')
    available = count-minimum
    priorities = [(1, 2, 4), (3, 6, 8)]
    levels = [[d for d in group if d <= available] for group in priorities]
    used = {d for group in priorities for d in group}
    remaining = [d for d in range(1, available+1) if d not in used]
    levels += [remaining[i:i+3] for i in range(0, len(remaining), 3)]
    levels = [group for group in levels if group]
    targets = [count-d for d in levels[depth]] if depth < len(levels) else []
    queue = [{'count': n, 'method': 'drop' if n == count-1 else 'dense'} for n in targets]
    queue += [{'count': n, 'method': 'dense' if n == count-1 else 'settled'}
              for n in targets]
    return [dict(kind='scout', key=f'{j["count"]}-{j["method"]}', **j) for j in queue]


def finite(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def replay_metrics(report):
    rollout = report.get('rollout') or {}
    return dict(status=report.get('status'),
                xy_m=finite(rollout.get('full_lap_xy_max_m')),
                slack_m=finite(rollout.get('minimum_1ms_footprint_slack_m')),
                defect=finite(report.get('max_local_dynamic_defect')),
                periodicity=finite(report.get('max_periodicity_defect')))


def continuation_order(records, best_count):
    """Scheduling heuristic only. Jointly consider replay and local solve progress."""
    choices = []
    for record in records:
        replay = record.get('replay') or {}
        if ('candidate' not in record or record['count'] > best_count or
                replay.get('status') != 'no_validated_witness'):
            continue
        xy, slack, defect = (replay.get(key) for key in ('xy_m', 'slack_m', 'defect'))
        if any(value is None for value in (xy, slack, defect)):
            continue
        before, after = record.get('initial_residual'), record.get('final_residual')
        progress = before is not None and after is not None and before > 0. and after <= .8*before
        # These are budget-allocation thresholds, NOT certificate tolerances.
        if xy <= .30 and slack >= -.02 and (progress or defect <= .005):
            choices.append(((xy, max(0., -slack), defect, record['count'], record['key']), record))
    return [record for _, record in sorted(choices, key=lambda pair: pair[0])]


def better(candidate, incumbent):
    if incumbent is None:
        return True
    if candidate['count'] != incumbent['count']:
        return candidate['count'] < incumbent['count']
    return candidate['slack_m'] > incumbent['slack_m'] + 1.e-9


def exact_output(path, source, count, winding):
    if witness_shape(path) != (count, winding):
        raise ValueError('wrong reported duration or travel direction')
    # A certification is a check, not an optimizer, and must preserve the
    # actual candidate states and held commands.
    with np.load(path, allow_pickle=False) as copied, np.load(source, allow_pickle=False) as original:
        if not all(np.array_equal(copied[key], original[key]) for key in ('state', 'controls')):
            raise ValueError('certificate produced a different witness')


def run_search(*, repo, witness, map_path, output, margin=.05, rear_slip_limit=None,
               minimum=MIN_PACKETS, workers=1, scout_iterations=12, scout_cpu_s=8.,
               extended_iterations=60, extended_cpu_s=35., max_rounds=4, max_extensions=1,
               jobs_per_run=None, resume=False, solve=solve_witness, certify=certify_witness,
               placement=None, cancel_requested=None, digest=None):
    """Run one bounded search or resume the same search contract after interruption.

    The injected placement provider may propose another witness at the same
    duration. Its own output cannot enter the archive without this driver's
    independent source replay.
    """
    repo, witness, map_path, output = (Path(p).resolve() for p in (repo, witness, map_path, output))
    margin, rear_slip_limit = validate_margin(margin), validate_rear_slip_limit(rear_slip_limit)
    ints = (minimum, workers, scout_iterations, extended_iterations, max_rounds, max_extensions)
    if (any(type(x) is not int for x in ints) or minimum < MIN_PACKETS or workers < 1 or
            not 1 <= scout_iterations <= extended_iterations or max_rounds < 1 or
            max_extensions < 0 or not math.isfinite(scout_cpu_s) or
            not math.isfinite(extended_cpu_s) or not 0. < scout_cpu_s <= extended_cpu_s or
            (jobs_per_run is not None and (type(jobs_per_run) is not int or jobs_per_run < 1))):
        raise ValueError('invalid autonomous search budget')
    count, winding = witness_shape(witness)
    if minimum > count:
        raise ValueError('minimum packet count exceeds the starting witness')
    if (output == repo or repo.is_relative_to(output) or
            output.is_relative_to(repo/'f1tenth_planning') or
            output.is_relative_to(repo/'live_runs')):
        raise ValueError('choose a dedicated offline output, not a runtime or source directory')
    metadata = map_path.with_suffix('.yaml')
    if digest is None:
        _, digest = production_command_map(repo, repo/'build_task/command_ocp')
    contract = dict(seed_sha256=file_hash(witness), map_sha256=file_hash(map_path),
                    map_metadata_sha256=file_hash(metadata), source_plant_sha256=digest,
                    start_count=count, winding=winding, margin_m=margin,
                    rear_slip_limit=rear_slip_limit, minimum=minimum, workers=workers,
                    scout_iterations=scout_iterations, scout_cpu_s=scout_cpu_s,
                    extended_iterations=extended_iterations, extended_cpu_s=extended_cpu_s,
                    max_rounds=max_rounds, max_extensions=max_extensions,
                    placement_enabled=placement is not None)
    if output.exists() and not resume:
        raise FileExistsError('output exists; use --resume with the same contract')
    output.mkdir(parents=True, exist_ok=True)
    state_path = output/'search.json'
    state = None
    caps = dict(margin=margin, rear_slip_limit=rear_slip_limit)

    def save():
        save_json_checkpoint(state_path, state)
        if state['best'] is not None:
            save_json_checkpoint(output/'best.json', dict(
                **state['best'], source_only=True, unity_validated=False,
                mpc_validated=False, runtime_promoted=False))

    def stop():
        if cancel_requested is not None and cancel_requested():
            raise KeyboardInterrupt('autonomous search interrupted')

    def snapshot(src, dst, sha):
        if not dst.exists():
            data = src.read_bytes()
            # Verify the snapshot, not only the file initially fingerprinted.
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError('input changed while beginning the search')
            pending = dst.with_suffix('.tmp')
            with pending.open('wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, dst)
            fd = os.open(dst.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        if file_hash(dst) != sha:
            raise ValueError(f'workspace input no longer matches: {dst}')

    def read_report(path):
        return json.loads((path/'report.json').read_text())

    def recover_dir(owner, key, preferred):
        if key in owner:
            old = Path(owner[key])
            if (old/'report.json').exists():
                return old
        directory = unused_directory(preferred)
        owner[key] = str(directory)
        save()
        return directory

    def independently_check(proposed, expected, owner, preferred):
        if witness_shape(proposed) != (expected, winding):
            raise ValueError('candidate has wrong packet count or travel direction')
        stop()
        folder = recover_dir(owner, 'certificate_dir', preferred)
        def check_map():
            if (file_hash(frozen_map) != contract['map_sha256'] or
                    file_hash(frozen_map.with_suffix('.yaml')) != contract['map_metadata_sha256']):
                raise ValueError('frozen map contract changed')
        check_map()
        if not (folder/'report.json').exists():
            certify(repo, proposed, frozen_map, folder, **caps)
        check_map()
        report = read_report(folder)
        if (report.get('original_witness_sha256') != file_hash(proposed) or
                report.get('source_plant_sha256') != digest or
                report.get('map_sha256') != contract['map_sha256'] or
                report.get('required_margin_m') != margin or
                report.get('rear_slip_limit') != rear_slip_limit or
                not math.isclose(report['trial_lap_s'], expected*DT, abs_tol=1.e-9, rel_tol=0.)):
            raise ValueError('independent certificate does not match the candidate contract')
        metrics = replay_metrics(report)
        record = None
        if metrics['status'] == 'source_witness_passed':
            if metrics['slack_m'] is None:
                raise ValueError('certified candidate is missing comparable clearance')
            accepted = folder/'witness.npz'
            exact_output(accepted, proposed, expected, winding)
            manifest = folder/'report.json'
            record = dict(witness=str(accepted), sha256=file_hash(accepted),
                          certificate=str(manifest), certificate_sha256=file_hash(manifest),
                          count=expected, lap_s=expected*DT, slack_m=metrics['slack_m'],
                          map_metadata_sha256=contract['map_metadata_sha256'])
        elif metrics['status'] != 'no_validated_witness':
            raise ValueError('unexpected independent certificate status')
        return metrics, record

    def keep(record):
        if record is not None:
            if not any(record['certificate'] == x['certificate'] for x in state['certified']):
                state['certified'].append(record)
            if better(record, state['best']):
                state['best'] = record

    def solve_one(job, incumbent, current, directory):
        extend = job['kind'] == 'continue'
        parent = job.get('from_scout')
        seed_path = Path(parent['candidate'] if extend else incumbent['witness'])
        flags = dict(shorten_packet=not extend and job['method'] == 'drop',
                     recondition_seed=not extend and job['method'] == 'settled')
        if extend:
            flags['clearance_cuts'] = parent.get('cuts', [])
        old = current.get('solve_dir')
        fallback = current.get('resume_seed')
        # A controlled stop can leave a best primal even before a report. A
        # restart from it has the target duration already: never drop twice.
        if old is not None and not (Path(old)/'report.json').exists():
            primal = Path(old)/'best_iterate.npz'
            if primal.is_file() and witness_shape(primal) == (job['count'], winding):
                fallback = str(primal)
        if fallback:
            seed_path = Path(fallback)
            current['resume_seed'] = fallback
            flags.update(shorten_packet=False, recondition_seed=False)
        solved = recover_dir(current, 'solve_dir', directory/'solve')
        if not (solved/'report.json').exists():
            solve(repo=repo, checkpoint=None, mesh=None, audit=None, map_path=frozen_map,
                  output=solved, count=job['count'], command_seed=seed_path, workers=workers,
                  iterations=extended_iterations if extend else scout_iterations,
                  cpu_seconds=extended_cpu_s if extend else scout_cpu_s,
                  cancel_requested=cancel_requested, **caps, **flags)
        report = read_report(solved)
        candidate = solved/'witness.npz'
        replay, accepted = independently_check(candidate, job['count'], current,
                                               directory/'certificate')
        final = finite(report.get('max_constraint_violation'))
        cuts = []
        if final is not None and final <= 1.e-3 and replay['xy_m'] is not None and replay['xy_m'] <= .05:
            cuts = [list(c) for c in sorted(reported_clearance_cuts(report))]
        result = dict(kind=job['kind'], key=job['key'], count=job['count'],
                      method=job['method'], candidate=str(candidate), replay=replay,
                      solve_report=str(solved/'report.json'),
                      replay_report=str(Path(current['certificate_dir'])/'report.json'),
                      initial_residual=finite(report.get('initial_residual')),
                      final_residual=final, cuts=cuts,
                      termination=report.get('termination_reason'),
                      certified=accepted is not None)
        keep(accepted)
        return result

    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if state_path.exists():
                state = json.loads(state_path.read_text())
                if state.get('schema') != SCHEMA or state.get('contract') != contract:
                    raise ValueError('autonomous search contract changed; choose a fresh output')
                if state['best'] is not None:
                    best_path = Path(state['best']['witness'])
                    if file_hash(best_path) != state['best']['sha256']:
                        raise ValueError('archived best witness changed')
                    if witness_shape(best_path) != (state['best']['count'], winding):
                        raise ValueError('archived best witness is out of contract')
                    best = state['best']
                    report_path = Path(best['certificate']).resolve()
                    if (not best_path.resolve().is_relative_to(output)
                            or not report_path.is_relative_to(output)
                            or not report_path.is_file()
                            or file_hash(report_path) != best.get('certificate_sha256')):
                        raise ValueError('archived best certificate is missing or changed')
                    report = read_report(report_path.parent)
                    if (report.get('status') != 'source_witness_passed'
                            or report.get('source_plant_sha256') != digest
                            or report.get('map_sha256') != contract['map_sha256']
                            or best.get('map_metadata_sha256') != contract['map_metadata_sha256']
                            or report.get('required_margin_m') != margin
                            or report.get('rear_slip_limit') != rear_slip_limit
                            or report.get('trial_lap_s') != best['count'] * DT
                            or best['lap_s'] != best['count'] * DT
                            or best['slack_m'] != replay_metrics(report)['slack_m']):
                        raise ValueError('archived best certificate is out of contract')
            else:
                if any(p.name != '.lock' for p in output.iterdir()):
                    raise FileExistsError('output is not an autonomous search workspace')
                state = dict(schema=SCHEMA, contract=contract, status='initializing',
                             best=None, certified=[], rounds=[], active={}, baseline={},
                             source_only=True, unity_validated=False, runtime_promoted=False,
                             global_minimum_proven=False)
                save()
            inputs = output/'inputs'
            inputs.mkdir(exist_ok=True)
            frozen_map, frozen_witness = inputs/'track.pgm', inputs/'witness.npz'
            snapshot(map_path, frozen_map, contract['map_sha256'])
            snapshot(metadata, frozen_map.with_suffix('.yaml'), contract['map_metadata_sha256'])
            snapshot(witness, frozen_witness, contract['seed_sha256'])
            if state['best'] is None:
                _, baseline = independently_check(frozen_witness, count, state['baseline'],
                                                  output/'baseline')
                if baseline is None:
                    raise ValueError('starting witness failed independent source certification')
                keep(baseline)
                save()
            if state['status'] in {'minimum_reached', 'search_exhausted', 'round_budget_reached'}:
                save()
                return state
            state['status'] = 'running'
            completed = 0
            save()
            while True:
                stop()
                rounds = state['rounds']
                if not rounds or 'outcome' in rounds[-1]:
                    if state['best']['count'] <= minimum and (placement is None or rounds):
                        state['status'] = 'minimum_reached'
                        break
                    depth = (rounds[-1]['depth']+1 if rounds and
                             rounds[-1]['outcome'] != 'shorter_certified' else 0)
                    if depth > 0 and not scout_plan(state['best']['count'], minimum, depth):
                        state['status'] = 'search_exhausted'
                        break
                    if len(rounds) >= max_rounds:
                        state['status'] = 'round_budget_reached'
                        break
                    rounds.append(dict(index=len(rounds), depth=depth, entry=state['best'],
                                       incumbent=None, placement_done=placement is None or depth > 0,
                                       jobs=None, attempts=[]))
                    save()
                current = rounds[-1]
                round_dir = output/f'round-{current["index"]:03d}'
                round_dir.mkdir(exist_ok=True)
                if not current['placement_done']:
                    if jobs_per_run is not None and completed >= jobs_per_run:
                        state['status'] = 'yielded'
                        break
                    active = state['active']
                    if 'proposal' not in active:
                        previous_dir = active.get('placement_dir')
                        previous = Path(previous_dir).resolve() if previous_dir else None
                        if previous is not None and not previous.is_relative_to(round_dir):
                            raise ValueError('placement checkpoint outside its offline round')
                        marker = previous/'placement.json' if previous is not None else None
                        if marker is not None and marker.is_file():
                            recovered = json.loads(marker.read_text())
                            status = recovered.get('status')
                            if status not in ('accepted', 'rejected', 'no_placement_improvement'):
                                raise ValueError('unexpected saved placement status')
                            proposal = previous/'certified/witness.npz' if status == 'accepted' else None
                        else:
                            place_dir = unused_directory(round_dir/'placement')
                            active['placement_dir'] = str(place_dir)
                            save()
                            try:
                                proposal = placement(repo=repo, witness=Path(current['entry']['witness']),
                                    map_path=frozen_map, output=place_dir, cancel_requested=cancel_requested,
                                    **caps)
                            except (ValueError, RuntimeError) as error:
                                proposal = None
                                active['error'] = str(error)
                        active['proposal'] = str(Path(proposal).resolve()) if proposal is not None else None
                        save()
                    if active['proposal'] is not None:
                        proposal = Path(active['proposal'])
                        if not proposal.is_relative_to(round_dir):
                            raise ValueError('placement must return a witness in its offline round directory')
                        metrics, candidate = independently_check(proposal, current['entry']['count'],
                                                             active, round_dir/'placement-replay')
                        keep(candidate)
                        current['placement'] = dict(replay=metrics, certified=candidate is not None,
                                                   replay_report=str(Path(active['certificate_dir'])/'report.json'))
                    else:
                        current['placement'] = dict(certified=False, error=active.get('error'))
                    current['placement_done'] = True
                    state['active'] = {}
                    completed += 1
                    save()
                if current['jobs'] is None:
                    current['incumbent'] = state['best']
                    current['jobs'] = scout_plan(state['best']['count'], minimum, current['depth'])
                    save()
                jobs, attempts = current['jobs'], current['attempts']
                if len(attempts) >= len(jobs) and 'continued' not in current:
                    choices = continuation_order(attempts, state['best']['count'])[:max_extensions]
                    jobs.extend(dict(kind='continue', key='continue-'+x['key'],
                                     count=x['count'], method='warm-exact', from_scout=x)
                                for x in choices)
                    current['continued'] = len(choices)
                    save()
                if len(attempts) == len(jobs):
                    shorter = state['best']['count'] < current['incumbent']['count']
                    current['outcome'] = 'shorter_certified' if shorter else 'no_shorter_witness_in_queued_search'
                    save()
                    continue
                if jobs_per_run is not None and completed >= jobs_per_run:
                    state['status'] = 'yielded'
                    break
                stop()
                job = jobs[len(attempts)]
                key = f'{current["index"]}:{job["key"]}'
                active = state['active']
                if active and active.get('key') != key:
                    raise ValueError('active attempt does not match the deterministic queue')
                if not active:
                    active = state['active'] = dict(key=key)
                    save()
                directory = round_dir/job['key']
                directory.mkdir(exist_ok=True)
                record = solve_one(job, current['incumbent'], active, directory)
                attempts.append(record)
                state['active'] = {}
                completed += 1
                save()
            save()
            return state
        except KeyboardInterrupt:
            if state is not None and state.get('contract') == contract:
                state['status'] = 'interrupted'
                save()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--witness', required=True, type=Path)
    parser.add_argument('--map', dest='map_path', required=True, type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--margin', type=float, default=.05)
    parser.add_argument('--rear-slip-limit', type=float)
    parser.add_argument('--minimum', type=int, default=MIN_PACKETS, help='minimum packet count to scout')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--scout-iterations', type=int, default=12)
    parser.add_argument('--scout-cpu-s', type=float, default=8.)
    parser.add_argument('--extended-iterations', type=int, default=60)
    parser.add_argument('--extended-cpu-s', type=float, default=35.)
    parser.add_argument('--max-extensions', type=int, default=1)
    parser.add_argument('--max-rounds', type=int, default=4)
    parser.add_argument('--jobs-per-run', type=int, help='yield and save after this many jobs')
    parser.add_argument('--no-placement', action='store_true', help='disable same-time placement proposals')
    parser.add_argument('--resume', action='store_true')
    options = vars(parser.parse_args())
    if not options.pop('no_placement'):
        from placement_search import search_certified_placement
        options['placement'] = search_certified_placement
    stopping = False
    def terminate(_signal, _frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, terminate)
    try:
        state = run_search(cancel_requested=lambda: stopping, **options)
    except KeyboardInterrupt:
        return 130
    print(json.dumps(dict(status=state['status'], best=state['best'],
                          source_only=True, runtime_promoted=False), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
