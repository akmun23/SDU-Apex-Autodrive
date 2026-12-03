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
import re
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
MIN_SPATIAL_PACKETS, MAX_SPATIAL_PACKETS = 30, 512
SPATIAL_BINDING_SCHEMA = 'sdu-certified-parent-policy/v2'
SPATIAL_PROPOSAL_SCHEMA = 'sdu-spatial-same-time-proposal/v1'
PORTFOLIO_SCHEMA = 'sdu-spatial-portfolio/v1'
PORTFOLIO_PLAN_VERSION = 'wall-spans-v1'
PORTFOLIO_LIMITS = (4, 65., 85.)  # planned basins, CPU seconds, wall seconds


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


def pinned_spatial_parent(binding, sha256, policy_report, contract):
    """Match the external pin to the exact original input and equal campaign gates."""
    if not isinstance(sha256, str) or re.fullmatch(r'[0-9a-f]{64}', sha256) is None:
        raise ValueError('spatial search requires an independently supplied SHA-256 pin')
    content = binding.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError('spatial parent binding SHA-256 mismatch')
    info = json.loads(content)
    policy_hash = file_hash(policy_report)
    expected = dict(schema=SPATIAL_BINDING_SCHEMA,
                    witness_sha256=contract['seed_sha256'],
                    report_sha256=policy_hash,
                    map_sha256=contract['map_sha256'],
                    yaml_sha256=contract['map_metadata_sha256'],
                    source_plant_sha256=contract['source_plant_sha256'],
                    required_margin_m=contract['margin_m'],
                    rear_slip_limit=contract['rear_slip_limit'])
    if (not isinstance(info, dict) or
            any(k not in info or info[k] != v for k, v in expected.items())):
        raise ValueError('spatial binding disagrees with witness, map, report or campaign policy')
    return dict(binding_sha256=sha256, policy_report_sha256=policy_hash,
                pinned_parent_sha256=contract['seed_sha256'], start_count=contract['start_count'],
                policy='once-before-shortening/v2')


def run_search(*, repo, witness, map_path, output, margin=.05, rear_slip_limit=None,
               minimum=MIN_PACKETS, workers=1, scout_iterations=12, scout_cpu_s=8.,
               extended_iterations=60, extended_cpu_s=35., max_rounds=4, max_extensions=1,
               jobs_per_run=None, resume=False, solve=solve_witness, certify=certify_witness,
               placement=None, cancel_requested=None, digest=None, spatial=None,
               spatial_read_receipt=None, spatial_preflight=None, spatial_binding=None,
               spatial_binding_sha256=None,
               spatial_policy_report=None, deduplicate_scouts=False, duplicate_scout_retries=0,
               spatial_portfolio=False):
    """Run one bounded search or resume the same search contract after interruption.

    The injected placement provider may propose another witness at the same
    duration. Its own output cannot enter the archive without this driver's
    independent source replay. The experimental spatial provider, when opted
    in, is bound once to the exact external starting parent and never follows
    later incumbents without a separate, explicitly pinned campaign.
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
    if (type(deduplicate_scouts) is not bool or type(duplicate_scout_retries) is not int
            or duplicate_scout_retries < 0 or (duplicate_scout_retries and not deduplicate_scouts)):
        raise ValueError('invalid prepared scout repeat policy')
    if (output == repo or repo.is_relative_to(output) or
            output.is_relative_to(repo/'f1tenth_planning') or
            output.is_relative_to(repo/'live_runs')):
        raise ValueError('choose a dedicated offline output, not a runtime or source directory')
    spatial_enabled = spatial is not None
    if type(spatial_portfolio) is not bool or (spatial_portfolio and not spatial_enabled):
        raise ValueError('spatial portfolio requires its producer and explicit opt-in')
    spatial_schema, spatial_marker, spatial_label = (
        (PORTFOLIO_SCHEMA, 'portfolio.json', 'portfolio') if spatial_portfolio else
        (SPATIAL_PROPOSAL_SCHEMA, 'proposal.json', 'producer'))
    portfolio_limits = dict(zip(('attempts', 'cpu_seconds', 'wall_seconds'), PORTFOLIO_LIMITS))
    if spatial_enabled:
        if spatial_read_receipt is None or spatial_preflight is None or spatial_binding is None:
            raise ValueError('spatial search requires producer, gate preflight, verifier and external parent binding')
        if output.is_relative_to(repo):
            raise ValueError('spatial search requires an outside-repo workspace')
        if not MIN_SPATIAL_PACKETS <= count <= MAX_SPATIAL_PACKETS:
            raise ValueError(f'spatial start requires {MIN_SPATIAL_PACKETS}–{MAX_SPATIAL_PACKETS} packets')
        spatial_binding = Path(spatial_binding).resolve()
        spatial_policy_report = (Path(spatial_policy_report).resolve() if spatial_policy_report is not None
                                 else witness.with_name('report.json'))
    elif any(x is not None for x in (spatial_read_receipt, spatial_preflight, spatial_binding,
                                     spatial_binding_sha256, spatial_policy_report)):
        raise ValueError('spatial options require explicit spatial search opt-in')
    metadata = map_path.with_suffix('.yaml')
    if spatial_enabled:
        # The explicit pin must match the selected source/cache BEFORE any
        # native factory or baseline recheck can load a library.
        pinned_digest = spatial_preflight(repo=repo, witness=witness, map_path=map_path,
            margin=margin, rear_slip_limit=rear_slip_limit,
            expected_contract=dict(binding=spatial_binding, binding_sha256=spatial_binding_sha256,
                                   policy_report=spatial_policy_report))
        if digest is not None and digest != pinned_digest:
            raise ValueError('requested source build differs from the pinned spatial gate')
        digest = pinned_digest
    elif digest is None:
        _, digest = production_command_map(repo, repo/'build_task/command_ocp')
    contract = dict(seed_sha256=file_hash(witness), map_sha256=file_hash(map_path),
                    map_metadata_sha256=file_hash(metadata), source_plant_sha256=digest,
                    start_count=count, winding=winding, margin_m=margin,
                    rear_slip_limit=rear_slip_limit, minimum=minimum, workers=workers,
                    scout_iterations=scout_iterations, scout_cpu_s=scout_cpu_s,
                    extended_iterations=extended_iterations, extended_cpu_s=extended_cpu_s,
                    max_rounds=max_rounds, max_extensions=max_extensions,
                    placement_enabled=placement is not None)
    if spatial_enabled:
        contract['spatial'] = pinned_spatial_parent(spatial_binding, spatial_binding_sha256,
                                                    spatial_policy_report, contract)
        if spatial_portfolio:
            contract['spatial']['portfolio'] = dict(receipt_schema=PORTFOLIO_SCHEMA,
                plan_version=PORTFOLIO_PLAN_VERSION, limits=portfolio_limits)
    if deduplicate_scouts:
        contract['prepared_scout_repeat_policy'] = dict(schema=1, retries=duplicate_scout_retries)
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

    def recover_dir(owner, key, preferred, *, fresh=False):
        if not fresh and key in owner:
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

    def spatial_inputs(directory):
        return dict(repo=repo, witness=frozen_witness, map_path=frozen_map,
                    output=directory, expected_contract=frozen_spatial, **caps,
                    **(portfolio_limits if spatial_portfolio else {}))

    def spatial_receipt_marker(directory):
        marker = directory/spatial_marker
        if spatial_portfolio and marker.is_symlink():
            raise ValueError('spatial portfolio receipt must not be a symlink')
        return marker

    def verify_spatial_receipt(directory, expected_sha=None):
        directory = Path(directory).resolve()
        if not directory.is_relative_to(output/'spatial'):
            raise ValueError('spatial receipt is outside its offline stage')
        marker = spatial_receipt_marker(directory)
        sha = file_hash(marker)
        if expected_sha is not None and sha != expected_sha:
            raise ValueError('spatial receipt changed after checkpoint')
        receipt = spatial_read_receipt(**spatial_inputs(directory))
        if (receipt.get('schema') != spatial_schema or receipt.get('stage') != 'done'
                or receipt.get('result') not in ('candidate', 'no_improvement')
                or file_hash(marker) != sha):
            raise ValueError('spatial producer did not emit a stable completed receipt')
        pinned_count = contract['spatial']['start_count']
        if type(receipt.get('hold_count')) is not int or receipt['hold_count'] != pinned_count:
            raise ValueError('spatial receipt has the wrong packet count for the pinned parent')
        if spatial_portfolio and (receipt.get('plan_version') != PORTFOLIO_PLAN_VERSION
                                  or receipt.get('limits') != portfolio_limits):
            raise ValueError('spatial portfolio receipt changed the frozen plan version or budget')
        if receipt['result'] == 'candidate':
            raw = receipt.get('candidate')
            if not isinstance(raw, dict):
                raise ValueError('spatial candidate missing in completed receipt')
            candidate = Path(raw['witness']).resolve()
            if (not candidate.is_relative_to(directory) or
                    file_hash(candidate) != raw.get('artifact_sha256')):
                raise ValueError('spatial candidate path/hash mismatch')
        else:
            if receipt.get('candidate') is not None:
                raise ValueError('unexpected candidate in a no-improvement receipt')
            candidate = None
        return receipt, sha, candidate

    def spatial_stage():
        parent = state['best']
        # The baseline was freshly checked on the same frozen bytes. Its new
        # certificate can differ in audit paths; do not silently substitute it
        # for the explicitly bound, external policy report.
        exact_output(Path(parent['witness']), frozen_witness, contract['spatial']['start_count'], winding)
        active = state['active']
        if active and active.get('key') != 'spatial':
            raise ValueError('unexpected active job before the pinned spatial stage')
        if not active:
            active = state['active'] = dict(key='spatial', kind='spatial', parent_sha256=file_hash(frozen_witness))
            save()
        if active.get('parent_sha256') != contract['spatial']['pinned_parent_sha256']:
            raise ValueError('spatial checkpoint is anchored to a different parent')
        previous = active.get('producer_dir')
        directory = None
        if previous is not None:
            folder = Path(previous).resolve()
            if not folder.is_relative_to(output/'spatial'):
                raise ValueError('spatial checkpoint is outside its offline stage')
            marker = spatial_receipt_marker(folder)
            if marker.exists():
                raw = json.loads(marker.read_text())
                # A known interrupted attempt cannot be promoted. Its partial
                # files are kept, and a fresh bounded attempt may resume it.
                if spatial_portfolio:
                    restartable = (raw.get('schema') == PORTFOLIO_SCHEMA and (
                        (raw.get('result') is None and raw.get('stage') in {
                            'freezing-parent', 'certifying-parent', 'planned', 'branch',
                            'branch-replayed', 'branch-ended'})
                        or (raw.get('stage'), raw.get('result')) == ('cancelled', 'cancelled')))
                else:
                    restartable = raw.get('result') in ('running', 'cancelled')
                if active.get('receipt_sha256') is not None or not restartable:
                    directory = folder
            elif active.get('receipt_sha256') is not None:
                raise ValueError('completed spatial receipt went missing')
        returned = None
        produced_now = directory is None
        if produced_now:
            stop()
            directory = unused_directory(output/'spatial'/spatial_label)
            active['producer_dir'] = str(directory)
            save()
            returned = spatial(cancel_requested=cancel_requested, **spatial_inputs(directory))
        receipt, receipt_sha, proposed = verify_spatial_receipt(directory, active.get('receipt_sha256'))
        if produced_now:
            agrees = (json.loads(json.dumps(returned)) == receipt if spatial_portfolio else
                      (Path(returned).resolve() if returned is not None else None) == proposed)
            if not agrees:
                raise ValueError('spatial producer return and receipt disagree')
        active['receipt_sha256'] = receipt_sha
        save()
        result = dict(status=receipt['result'], directory=str(directory), receipt_sha256=receipt_sha,
                      parent_sha256=active['parent_sha256'], certified=False, selected=False)
        if spatial_portfolio:
            # Its diagnostic alternatives remain only in the producer receipt.
            result['mode'] = 'portfolio'
            stop()
        if proposed is not None:
            replay, candidate = independently_check(
                proposed, contract['spatial']['start_count'], active, output/'spatial'/'outer-certificate')
            verify_spatial_receipt(directory, receipt_sha)
            if spatial_portfolio:
                stop()
            result.update(replay=replay,
                          replay_report=str(Path(active['certificate_dir'])/'report.json'),
                          certified=candidate is not None,
                          selected=candidate is not None and better(candidate, state['best']))
            keep(candidate)
        state['spatial'] = result
        state['active'] = {}
        save()

    def previous_prepared_scout(identity):
        prior = []
        for iteration in state['rounds']:
            for attempt in iteration['attempts']:
                if (attempt.get('prepared_scout_identity') != identity or
                        attempt.get('duplicate_of') or attempt.get('kind') != 'scout'):
                    continue
                manifest = Path(attempt['solve_report']).resolve()
                replay = Path(attempt['replay_report']).resolve()
                # A completed, independently replayed scout can be omitted
                # even if it failed certification, but not without receipts.
                if not all(p.is_relative_to(output) and p.is_file() for p in (manifest, replay)):
                    continue
                solve_bytes, replay_bytes = manifest.read_bytes(), replay.read_bytes()
                if (hashlib.sha256(solve_bytes).hexdigest() != attempt.get('solve_report_sha256')
                        or hashlib.sha256(replay_bytes).hexdigest() != attempt.get('replay_report_sha256')
                        or json.loads(solve_bytes).get('prepared_scout_identity') != identity
                        or json.loads(replay_bytes).get('status') not in (
                            'source_witness_passed', 'no_validated_witness')):
                    continue
                prior.append(dict(round=iteration['index'], key=attempt['key']))
        return prior[0] if len(prior) > duplicate_scout_retries else None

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
        previous_report = Path(old)/'report.json' if old is not None else None
        pending_omission = (previous_report is not None and previous_report.is_file() and
                            read_report(previous_report.parent).get('status') == 'duplicate_prepared_scout')
        if previous_report is not None and not previous_report.exists():
            primal = Path(old)/'best_iterate.npz'
            if primal.is_file() and witness_shape(primal) == (job['count'], winding):
                fallback = str(primal)
        if fallback:
            seed_path = Path(fallback)
            current['resume_seed'] = fallback
            flags.update(shorten_packet=False, recondition_seed=False)
        # Genuine warm starts and explicit longer continuations always run.
        if deduplicate_scouts and not extend and not fallback:
            flags['prepared_scout_gate'] = previous_prepared_scout
        # If interrupted before committing an omission, recompute its policy
        # and prepare again. A new backend/affinity may invalidate an old skip.
        solved = recover_dir(current, 'solve_dir', directory/'solve', fresh=pending_omission)
        if not (solved/'report.json').exists():
            solve(repo=repo, checkpoint=None, mesh=None, audit=None, map_path=frozen_map,
                  output=solved, count=job['count'], command_seed=seed_path, workers=workers,
                  iterations=extended_iterations if extend else scout_iterations,
                  cpu_seconds=extended_cpu_s if extend else scout_cpu_s,
                  cancel_requested=cancel_requested, **caps, **flags)
        report = read_report(solved)
        identity = report.get('prepared_scout_identity')
        if report.get('status') == 'duplicate_prepared_scout':
            if not (deduplicate_scouts and not extend and not fallback and isinstance(identity, str)
                    and previous_prepared_scout(identity) == report.get('duplicate_of')
                    and report.get('duplicate_of') is not None):
                raise ValueError('saved prepared-scout omission is out of contract')
            return dict(kind=job['kind'], key=job['key'], count=job['count'], method=job['method'],
                        solve_report=str(solved/'report.json'), prepared_scout_identity=identity,
                        duplicate_of=report['duplicate_of'], certified=False,
                        termination='duplicate_prepared_scout', replay={'status': 'not_run'})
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
        if identity is not None:
            result.update(prepared_scout_identity=identity,
                          solve_report_sha256=file_hash(Path(result['solve_report'])),
                          replay_report_sha256=file_hash(Path(result['replay_report'])))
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
            if spatial_enabled:
                frozen_binding = inputs/'spatial-binding.json'
                frozen_policy = inputs/'spatial-policy-report.json'
                snapshot(spatial_binding, frozen_binding, contract['spatial']['binding_sha256'])
                snapshot(spatial_policy_report, frozen_policy, contract['spatial']['policy_report_sha256'])
                frozen_spatial = dict(binding=frozen_binding, policy_report=frozen_policy,
                                      binding_sha256=contract['spatial']['binding_sha256'])
                if spatial_preflight(repo=repo, witness=frozen_witness, map_path=frozen_map,
                                     expected_contract=frozen_spatial, **caps) != digest:
                    raise ValueError('frozen spatial gate changed before independent replay')
                if state.get('spatial_error'):
                    raise ValueError('prior spatial stage failed; inspect its receipt and use a fresh workspace')
                previous_spatial = state.get('spatial')
                if previous_spatial is not None:
                    verify_spatial_receipt(previous_spatial['directory'], previous_spatial['receipt_sha256'])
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
            if spatial_enabled and state.get('spatial') is None:
                try:
                    spatial_stage()
                except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
                    state.update(status='spatial_failed', spatial_error=str(error))
                    save()
                    raise
                completed += 1
            while True:
                stop()
                rounds = state['rounds']
                if not rounds or 'outcome' in rounds[-1]:
                    if state['best']['count'] <= minimum and (placement is None or rounds or spatial_enabled):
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
                                       incumbent=None, placement_done=(placement is None or depth > 0 or
                                                                       (spatial_enabled and not rounds)),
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
                if not record.get('duplicate_of'):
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
    parser.add_argument('--deduplicate-scouts', action='store_true',
                        help='omit exact repeats after preparation; timed outcomes may still differ')
    parser.add_argument('--duplicate-scout-retries', type=int, default=0,
                        help='allow this many extra exact repeats when deduplicating scouts')
    parser.add_argument('--no-placement', action='store_true', help='disable ordinary same-time placement proposals')
    spatial_flags = parser.add_mutually_exclusive_group()
    spatial_flags.add_argument('--spatial', action='store_true',
                               help='opt in to one same-time stage at the externally pinned starting count')
    spatial_flags.add_argument('--spatial-portfolio', action='store_true',
                               help='opt in to one bounded multi-basin stage on the pinned starting witness')
    parser.add_argument('--spatial-binding', type=Path, help='external v2 parent policy binding')
    parser.add_argument('--spatial-binding-sha256', help='independently retained expected binding SHA-256')
    parser.add_argument('--spatial-policy-report', type=Path, help='pinned report (default: report.json beside input)')
    parser.add_argument('--resume', action='store_true')
    options = vars(parser.parse_args())
    if options.pop('spatial') or options['spatial_portfolio']:
        if options['spatial_binding'] is None or options['spatial_binding_sha256'] is None:
            parser.error('spatial modes require --spatial-binding and --spatial-binding-sha256')
        if options['repo'].resolve() != Path(__file__).resolve().parents[1]:
            parser.error('spatial modes must use the trusted checkout containing this entry point')
        from spatial_producer import preflight_spatial_parent
        if options['spatial_portfolio']:
            from spatial_producer_portfolio import read_spatial_portfolio_receipt, run_spatial_portfolio
            options.update(spatial=run_spatial_portfolio, spatial_read_receipt=read_spatial_portfolio_receipt)
        else:
            from spatial_producer import read_proposal_receipt, run_spatial_proposer
            options.update(spatial=run_spatial_proposer, spatial_read_receipt=read_proposal_receipt)
        options['spatial_preflight'] = preflight_spatial_parent
    elif any(options[key] is not None for key in ('spatial_binding', 'spatial_binding_sha256',
                                                 'spatial_policy_report')):
        parser.error('spatial bindings and policy report require --spatial or --spatial-portfolio')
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
