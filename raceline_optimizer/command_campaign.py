"""Run a resumable raceline search with independent source-model checks.

Recursive source replay discovers wall cuts for IPOPT to repair from the
saved primal. Shorter durations and cyclic starting phases supply new
initializers. Runtime inputs require separate promotion, and a search
plateau does not establish a global minimum lap time.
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
import time
from zipfile import BadZipFile

import numpy as np

from command_ocp import (certify_witness, load_command_seed, production_command_map,
                         save_command_checkpoint, save_json_checkpoint, solve_witness,
                         solve_time_predictor, validate_margin, validate_rear_slip_limit,
                         reported_clearance_cuts)


def unused_directory(path):
    """Never overwrite an incomplete certification after interruption."""
    if not path.exists(): return path
    index = 1
    while path.with_name(path.name+f'_{index:03d}').exists(): index += 1
    return path.with_name(path.name+f'_{index:03d}')


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phase_seed(path, phase, destination):
    """Rotate complete packets, preserving physical history and yaw winding.

    No dynamics are changed or certified here. The unchanged closing state is
    reconstructed from the selected phase, not interpolated across the yaw seam.
    """
    with np.load(path, allow_pickle=False) as data:
        count = data['controls'].shape[1]
    x, u, winding, _ = load_command_seed(path, count)
    if not 0 <= phase < count: raise ValueError('invalid packet phase')
    indices = np.arange(count+1)+phase
    state = x[:, indices % count].copy()
    state[2] += indices//count*(winding*2*math.pi)
    controls = np.roll(u, -phase, axis=1)
    save_command_checkpoint(destination, state, controls, 'uncertified-phase-initializer',
                            0., -1)
    return destination


def source_count(path):
    with np.load(path, allow_pickle=False) as data:
        return data['controls'].shape[1]


def trial_counts(count, fraction, minimum):
    """Coarse-to-fine duration trials; always include the one-packet step."""
    if not 0. <= fraction < 1. or minimum < 2:
        raise ValueError('invalid duration search domain')
    step = max(1, int(count*fraction))
    result = []
    while True:
        candidate = max(minimum, count-step)
        if candidate < count and candidate not in result:
            result.append(candidate)
        if step == 1:
            return result
        step = max(1, step//2)


def search_starts(counts, rotations, old_count, include_packet_starts):
    """Try the smallest physical time reduction first, then explore coarse jumps.

    The adjacent 25ms target can delete exactly one production command packet,
    preserving all other discrete vehicle transitions. Larger jumps resample
    more hidden physical history and should only consume solver budget after
    nearby candidates. Phase rotations remain independent follow-up basins.
    """
    ordered_counts=sorted(set(counts),reverse=True)
    return [(count, rotation, strategy)
            for rotation in rotations for count in ordered_counts
            for strategy in (('drop-packet','resample')
                if include_packet_starts and count==old_count-1 else ('resample',))]


def breadth_scout_starts(starts):
    """Visit each duration before a duplicate phase or seed strategy."""
    first, rest, seen = [], [], set()
    for start in starts:
        count = start[0]
        if count in seen:
            rest.append(start)
        else:
            seen.add(count)
            first.append(start)
    return first + rest


def elite_branch_order(candidates):
    """Roomiest seed first, then distinct geometry, without discarding any seed.

    Archive insertion order reflects which local solve finished first, not its
    value as a new basin. A tiny smoothing improvement must not monopolize the
    search before a centimetres-wide geometry/clearance alternative is tried.
    """
    return sorted(candidates, key=lambda item: (
        -float(item.get('clearance_slack_m', 0.)),
        -float(item.get('geometry_diversity_m', 0.)), item['sha256']))


def budget_increase_only(previous, requested):
    """Changing patience/iteration ceilings cannot transfer a physics certificate."""
    keys = ('iterations', 'stagnation_iterations')
    a = {k: v for k, v in previous.items() if k not in keys}
    b = {k: v for k, v in requested.items() if k not in keys}
    return a == b and all(requested.get(k, 50) >= previous.get(k, 50) for k in keys)


def quality_search_update_only(previous, requested):
    """Migrate search objectives while requiring identical map/source/seed inputs."""
    keys = ('command_objective_scaling', 'equal_time_search')
    return (any(previous.get(k) != requested.get(k) for k in keys) and
            requested.get('equal_time_search') in ('clearance-smooth-v3','causal-control-basin-v4') and
            budget_increase_only({k:v for k,v in previous.items() if k not in keys},
                                 {k:v for k,v in requested.items() if k not in keys}))


# Scope here is the legacy worker's raw producer evidence, never admission
# into staged_phase_dispatch. An IPOPT exit code is not an independent
# conclusion about the feasibility of a goal or another search basin.
_LIMIT_REASONS = {
    'Maximum_Iterations_Exceeded': 'iteration_limit',
    'Maximum_CpuTime_Exceeded': 'cpu_limit',
    'Maximum_WallTime_Exceeded': 'wall_limit',
    'feasibility_stagnation': 'stagnation_limit',
    'objective_stagnation': 'stagnation_limit',
    'time_stagnation': 'stagnation_limit',
    'User_Requested_Stop': 'interrupted',
    'campaign_interrupted': 'interrupted',
    'source_clearance_refinement': 'refinement_requested',
    'early_source_checkpoint': 'checkpoint_reported',
}
_RETRY_CAP = {'iteration_limit': 'iterations', 'stagnation_limit': 'stagnation_iterations'}


def _producer_stop(report):
    """Classify raw stop reasons conservatively; never emit a terminal receipt."""
    if type(report) is not dict:
        return None
    observations = (report.get('termination_reason'), report.get('ipopt_status'),
                    report.get('controlled_stop_reason'))
    if any(value is not None and type(value) is not str for value in observations):
        return 'ambiguous_stop'
    # A specific measured cutoff outranks a generic callback stop. Contradictory
    # specific cutoffs are unresolved, not evidence to choose an automatic retry.
    codes = {code for key in observations if (code := _LIMIT_REASONS.get(key)) is not None}
    # Only the generic IPOPT callback exit may be refined by an explicit
    # specific reason; an explicit campaign interruption contradicts a cap.
    if len(codes) > 1 and 'campaign_interrupted' not in observations:
        codes.discard('interrupted')
    return next(iter(codes)) if len(codes) == 1 else (
        'ambiguous_stop' if codes else None)


def _observe_campaign_stop(state, incumbent_hash):
    """Describe legacy queue exhaustion without turning it into goal evidence.

    This summary is display/adapter telemetry only, not a phase-advance proof.
    A fully recognized producer status or replay rejection is still not
    authenticated evidence that the scoped search found no improvement.
    """
    attempts = [a for a in state['attempts'] if a.get('parent_sha256') == incumbent_hash]
    caps = {}
    for entry in attempts:
        reason = entry.get('producer_stop')
        if reason is not None:
            caps[reason] = caps.get(reason, 0) + 1
    predictor = state.get('time_predictions', {}).get(incumbent_hash)
    reason = _producer_stop(predictor)
    return dict(schema='sdu-legacy-search-stop-observation/v1',
                incumbent_sha256=incumbent_hash,
                scope='local-command-starts-and-parent-predictor',
                attempted_count=len(attempts), limited_counts=caps,
                predictor_stop=reason,
                disposition=('limited' if caps or reason is not None else 'unverified'),
                independent_goal_conclusion=False)


def reopen_budget_limited_attempts(state, previous, requested):
    """Retry stopped primals only for their increased cap or an eligible new objective."""
    # The caller must pass the existing campaign contract/migration checks first.
    # An equal-time policy-only edit does not alter this command OCP objective.
    migrated = (quality_search_update_only(previous, requested) and
                previous.get('command_objective_scaling') != requested.get('command_objective_scaling'))
    retained = []
    for attempt in state['attempts']:
        path = Path(attempt['report'])
        report = json.loads(path.read_text()) if path.exists() else {}
        stop = _producer_stop(report)
        budget_key = _RETRY_CAP.get(stop)
        if (not attempt['certified'] and budget_key is not None and
                (migrated or requested[budget_key] > previous.get(budget_key, 50))):
            seed = path.with_name('best_iterate.npz')
            if not seed.exists():
                seed = path.with_name('witness.npz')
            if seed.exists():
                state.setdefault('budget_limited_history', []).append(attempt)
                state.setdefault('retry_starts', {})[attempt['key']] = dict(
                    seed=str(seed), cuts=report.get('source_clearance_cuts', []))
                continue
        retained.append(attempt)
    state['attempts'] = retained


def predictor_resume_checkpoint(path, contract, incumbent_hash, count):
    """Reuse only a compatible, finite primal on the same incumbent/map/plant."""
    try:
        with np.load(path, allow_pickle=False) as saved:
            fraction = np.asarray(saved['fraction'])
            state, controls = saved['state'], saved['controls']
            sectors = contract['time_sectors']
            return (str(saved['schema'].item()) == 'source-time-predictor/v1' and
                    str(saved['seed_sha256'].item()) == incumbent_hash and
                    str(saved['source_sha256'].item()) == contract['source_sha256'] and
                    str(saved['map_sha256'].item()) == contract['map_sha256'] and
                    str(saved['map_metadata_sha256'].item()) ==
                        (contract['map_metadata_sha256'] or '') and
                    (int(saved['time_sectors'].item()) if 'time_sectors' in saved else 1) == sectors and
                    state.shape == (21, count+1) and controls.shape == (2, count) and
                    fraction.size == sectors and np.isfinite(state).all() and
                    np.isfinite(controls).all() and np.isfinite(fraction).all() and
                    np.all((0. <= fraction) & (fraction <= 1.)))
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
        return False


def reopen_budget_limited_predictor(state, previous, requested, output):
    """Queue one warm retry for the current incumbent when its limiting cap rose."""
    if (not state.get('best_witness') or state.get('active_predictor') or
            state.get('predictor_retry') or state['status'] in
            ('target_reached', 'search_domain_reached')):
        return False
    incumbent = Path(state['best_witness'])
    incumbent_hash = file_hash(incumbent)
    stored = state.get('time_predictions', {})
    report = stored.get(incumbent_hash) or {}
    # Do not replace a usable proposal or rerun a completed comparison that
    # already found the candidate worse than plain resampling.
    if (type(report) is not dict or report.get('status') != 'no_time_proposal'
            or report.get('retained_shorter_proposals', 0)):
        return False
    budget_key = _RETRY_CAP.get(_producer_stop(report))
    if not budget_key or requested[budget_key] <= previous.get(budget_key, 50):
        return False

    count = source_count(incumbent)
    location = state.get('time_prediction_outputs', {}).get(incumbent_hash)
    candidates = ([Path(location)] if location else
                  sorted((output/f'time_from{count:03d}').glob('solve*')))

    # v1 campaign files did not persist the predictor directory. Recover it
    # only if the saved report exactly matches a unique completed run.
    matching = []
    for candidate in candidates:
        try:
            if json.loads((candidate/'report.json').read_text()) == report:
                matching.append(candidate)
        except (OSError, ValueError):
            continue
    if len(matching) != 1:
        return False
    prior = matching[0]
    checkpoint = prior/'best_predictor.npz'
    if not predictor_resume_checkpoint(checkpoint, requested, incumbent_hash, count):
        return False

    state.setdefault('time_prediction_history', []).append(dict(
        incumbent_sha256=incumbent_hash, output=str(prior), report=report,
        previous_budget=previous[budget_key], requested_budget=requested[budget_key],
        limiting_budget=budget_key))
    state['predictor_retry'] = dict(incumbent_sha256=incumbent_hash,
                                    resume_checkpoint=str(checkpoint))
    del stored[incumbent_hash]
    return True


def run_campaign(*, repo, seed, map_path, output, target_seconds=4.7,
                 phases=8, workers=8, iterations=1500, stagnation_iterations=250,
                 refinements=6, resume=False, include_packet_starts=True,
                 solve=solve_witness, certify=certify_witness, digest=None,
                 cancel_requested=None, coarse_fraction=0., on_improvement=None,
                 hybrid_time=False, predict=solve_time_predictor,
                 elite_refinements=0, elite_polish=None, elite_first=False,
                 margin=.05, time_sectors=1, adaptive_regions=0,
                 attempt_slice=None, rear_slip_limit=None, scout_cpu_seconds=None):
    repo, seed, map_path, output = [Path(p).resolve() for p in (repo, seed, map_path, output)]
    margin = validate_margin(margin)
    rear_slip_limit = validate_rear_slip_limit(rear_slip_limit)
    if attempt_slice is not None and (type(attempt_slice) is not int or attempt_slice < 1):
        raise ValueError('attempt slice must be a positive integer')
    if scout_cpu_seconds is not None and (not math.isfinite(scout_cpu_seconds)
                                           or scout_cpu_seconds <= 0):
        raise ValueError('scout CPU seconds must be positive and finite')
    if scout_cpu_seconds is not None and (hybrid_time or elite_refinements):
        raise ValueError('breadth scouting excludes predictor and elite refinement passes')
    completed_this_visit = 0
    if not isinstance(time_sectors,int) or not 1 <= time_sectors <= 32:
        raise ValueError('invalid time predictor sector count')
    if ((target_seconds is not None and
            (not math.isfinite(target_seconds) or target_seconds < .75)) or phases < 1
            or not math.isfinite(coarse_fraction) or not 0. <= coarse_fraction < 1.
            or refinements < 0 or iterations < 1 or stagnation_iterations < 5
            or elite_refinements < 0 or elite_refinements > 3
            or not isinstance(adaptive_regions,int) or not 0 <= adaptive_regions <= 24):
        raise ValueError('invalid campaign target or search settings')
    if digest is None:
        _, digest = production_command_map(repo, repo/'build_task/command_ocp')
    contract = dict(seed_sha256=file_hash(seed), map_sha256=file_hash(map_path),
        source_sha256=digest, target_intervals=(None if target_seconds is None else
            math.floor(target_seconds/.025+1.e-9)),
        phases=phases, workers=workers, iterations=iterations,
        stagnation_iterations=stagnation_iterations, refinements=refinements,
        include_packet_starts=include_packet_starts, coarse_fraction=coarse_fraction,
        required_margin_m=margin,
        map_metadata_sha256=(file_hash(map_path.with_suffix('.yaml'))
                             if map_path.with_suffix('.yaml').exists() else None))
    contract['elite_refinements'] = elite_refinements
    if rear_slip_limit is not None:
        contract['rear_slip_limit'] = rear_slip_limit
    contract['adaptive_regions'] = adaptive_regions
    contract['elite_first'] = bool(elite_first)
    contract['start_order'] = ('duration-breadth-first-v1' if scout_cpu_seconds is not None
                               else 'near-time-before-coarse/drop-first-v2')
    if scout_cpu_seconds is not None:
        contract['scout_cpu_seconds'] = scout_cpu_seconds
    contract['command_objective_scaling'] = 'periodic-regularizer-v2'
    contract['equal_time_search'] = ('adaptive-regions-v5' if adaptive_regions else 'causal-control-basin-v4')
    if hybrid_time:
        contract['time_predictor'] = ('source-24-25ms-sector-chord/v2'
                                      if time_sectors>1 else 'source-24-25ms-chord/v1')
        contract['time_sectors']=time_sectors
    state_path = output/'campaign.json'
    if output.exists() and not resume:
        raise FileExistsError('campaign exists; use --resume, never overwrite it')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = None

    def save():
        state['updated_epoch_s'] = time.time()
        save_json_checkpoint(state_path, state)

    def event(name, **values):
        print(json.dumps(dict(event=name, **values)), flush=True)

    # Omit the default margin for injected callables that accept no margin
    # argument; pass a nondefault margin explicitly through every plant check.
    margin_kwargs = {} if margin == .05 else {'margin': margin}
    if rear_slip_limit is not None:
        margin_kwargs['rear_slip_limit'] = rear_slip_limit

    def certify_with_margin(*args, **kwargs):
        if margin != .05 or 'margin' in kwargs:
            kwargs['margin'] = max(margin, kwargs.get('margin', margin))
        if rear_slip_limit is not None:
            kwargs['rear_slip_limit'] = rear_slip_limit
        return certify(*args, **kwargs)

    def solve_with_margin(**kwargs):
        # Equal-time polishing may deliberately request MORE clearance. Never
        # overwrite that request with the campaign's smaller baseline margin.
        if margin != .05 or 'margin' in kwargs:
            kwargs['margin'] = max(margin, kwargs.get('margin', margin))
        if rear_slip_limit is not None:
            kwargs['rear_slip_limit'] = rear_slip_limit
        return solve(**kwargs)

    def time_prediction(incumbent, old_count):
        """Cache proposals per incumbent; warm retry only after an eligible budget increase."""
        ident = file_hash(incumbent)
        stored = state.setdefault('time_predictions', {})
        if ident in stored:
            return stored[ident]
        active = state.get('active_predictor')
        parent = output/f'time_from{old_count:03d}'
        destination = unused_directory(parent/'solve')
        retry = state.get('predictor_retry') or {}
        resume_checkpoint = (Path(retry['resume_checkpoint'])
                             if retry.get('incumbent_sha256') == ident else None)
        outputs = state.setdefault('time_prediction_outputs', {})
        if active and active['incumbent_sha256'] == ident:
            previous = Path(active['output'])
            if (previous/'report.json').exists():
                stored[ident] = json.loads((previous/'report.json').read_text())
                outputs[ident] = str(previous)
                state.pop('active_predictor', None)
                save()
                return stored[ident]
            if active.get('resume_checkpoint'):
                resume_checkpoint = Path(active['resume_checkpoint'])
            for name in ('best_time_candidate.npz', 'best_predictor.npz'):
                if (previous/name).exists():
                    resume_checkpoint = previous/name
                    break
        state['active_predictor'] = dict(incumbent_sha256=ident,
            output=str(destination), seed=str(incumbent))
        if resume_checkpoint is not None:
            state['active_predictor']['resume_checkpoint'] = str(resume_checkpoint)
        if retry.get('incumbent_sha256') == ident:
            state.pop('predictor_retry')
        save()
        event('minimum_time_prediction', source_lap_s=old_count*.025,
              output=str(destination), source_certified=False)
        report = predict(repo=repo, command_seed=incumbent, map_path=map_path,
            # Give the hybrid-time search the same per-solve budget as fixed 25 ms
            # and equal-time searches so each basin has time to converge.
            output=destination, workers=workers, iterations=iterations,
            stagnation_iterations=stagnation_iterations,
            cancel_requested=cancel_requested, resume_checkpoint=resume_checkpoint,
            time_sectors=time_sectors, **margin_kwargs)
        stored[ident] = report
        outputs[ident] = str(destination)
        state.pop('active_predictor', None)
        save()
        event('time_prediction_finished', status=report['status'],
              predicted_lap_s=report.get('predicted_lap_s'),
              trial_lap_s=report.get('trial_lap_s'),
              reason=report.get('proposal_selection_reason'), source_certified=False)
        return report

    def explore_elites(incumbent):
        """Run alternative same-time seed search from a certified incumbent."""
        improved=False
        if not elite_refinements:
            return False
        # Escape a single-basin plateau without weakening the primary
        # min-time objective. Equal-time candidates are only used as
        # independently certified alternative search seeds; they do
        # NOT silently replace the fastest published witness.
        from equal_time_refinement import polish_equal_time
        baseline_hash = file_hash(incumbent)
        exploration_key = baseline_hash+':'+contract['equal_time_search']
        explored = state.setdefault('elite_explored', [])
        if exploration_key not in explored:
            elite_dir = output/('elite_adaptive_v5' if adaptive_regions else 'elite_causal_v4')/baseline_hash[:16]
            state['active_elite_polish'] = dict(seed=str(incumbent),
                output=str(elite_dir), source_lap_s=source_count(incumbent)*.025)
            save()
            event('elite_polish_started', source_lap_s=source_count(incumbent)*.025,
                output=str(elite_dir))
            # Useful room before large, often rejected geometry changes. Keep
            # an existing archive's input budget intact when resuming it.
            margin_steps=(.002,.005,.010)[:elite_refinements]
            if (elite_dir/'elite.json').exists():
                saved_archive=json.loads((elite_dir/'elite.json').read_text())
                margin_steps=tuple(saved_archive['contract']['extra_margin_m'])
            archive = (elite_polish or polish_equal_time)(
                repo=repo, seed=incumbent, map_path=map_path,
                output=elite_dir, workers=workers,
                # Give equal-time feasibility repair the primary 25 ms solve budget.
                # Attempts run sequentially and require independent certification.
                iterations=iterations,
                margin_steps=margin_steps,
                quality_objectives=('clearance','smooth'),
                # Better-conditioned, source-propagated changes before XY-only
                # variations. Every candidate still needs original source
                # feasibility and independent 1 ms footprint certification.
                control_seeds=((.002,1),(-.002,1),(.004,2),(-.004,2),(.008,1)),
                adaptive_regions=adaptive_regions,
                margin=margin,
                on_candidate=on_improvement,
                # Explore other local geometry basins at exactly the
                # incumbent duration, in addition to improving clearance.
                # Both child minimizers run with EXACT 25 ms source maps
                # and with their own hybrid-time proposals.
                geometry_seeds=((.04, 1), (-.04, 1),
                                (.09, 2), (-.09, 2), (.14, 3)),
                max_elites=5, diversity_threshold_m=.015,
                stagnation_iterations=stagnation_iterations,
                cancel_requested=cancel_requested,
                solve=solve_with_margin, certify=certify_with_margin)
            state.setdefault('elite_archives', {})[baseline_hash] = str(
                elite_dir/'elite.json')
            state.pop('active_elite_polish',None)
            save()
            # Cooperative round-robin: finish each source repair/certification,
            # then yield after two duration starts. Iteration budgets inside a
            # useful solve are unchanged; no parallel optimizers are launched.
            queue = elite_branch_order(archive['accepted'])
            schedule = state.setdefault('elite_schedule', {})
            schedule.update(policy='clearance-first-round-robin/v1',
                            attempts_per_visit=2, queue=[c['sha256'] for c in queue])
            visits = schedule.setdefault('visits', {})
            save()
            while queue:
                candidate = queue.pop(0)
                if cancel_requested is not None and cancel_requested():
                    raise KeyboardInterrupt
                child_dir = output/'elite_campaigns'/candidate['sha256'][:16]
                state['active_elite'] = dict(
                    seed=candidate['witness'], sha256=candidate['sha256'],
                    lap_s=candidate['lap_s'], clearance_slack_m=candidate['clearance_slack_m'],
                    required_margin_m=margin,
                    output=str(child_dir))
                save()
                event('elite_branch_started', seed=candidate['witness'],
                      lap_s=candidate['lap_s'], output=str(child_dir),
                      clearance_slack_m=candidate['clearance_slack_m'])

                def child_improvement(path, lap_s):
                    # Persist the actual incumbent immediately, even if this
                    # child is interrupted or explores for many more hours.
                    if lap_s < state['best_lap_s']-1.e-9:
                        state.update(best_lap_s=lap_s, best_witness=str(path))
                        save()
                    if on_improvement is not None:
                        on_improvement(path, lap_s)

                prior_best = state['best_lap_s']
                child = run_campaign(
                    repo=repo, seed=Path(candidate['witness']),
                    map_path=map_path, output=child_dir,
                    target_seconds=target_seconds,
                    phases=phases, workers=workers,
                    iterations=iterations,
                    stagnation_iterations=stagnation_iterations,
                    refinements=refinements,
                    resume=(child_dir/'campaign.json').exists(),
                    include_packet_starts=include_packet_starts,
                    solve=solve, certify=certify, digest=digest,
                    cancel_requested=cancel_requested,
                    coarse_fraction=coarse_fraction,
                    on_improvement=child_improvement,
                    hybrid_time=hybrid_time, predict=predict,
                    elite_refinements=0, elite_first=False, margin=margin,
                    rear_slip_limit=rear_slip_limit,
                    time_sectors=time_sectors, adaptive_regions=0,
                    attempt_slice=2)
                if child['best_lap_s'] < prior_best-1.e-9:
                    state['best_lap_s'] = child['best_lap_s']
                    state['best_witness'] = child['best_witness']
                    improved = True
                    save()
                    event('elite_faster_source_witness',
                          lap_s=state['best_lap_s'],
                          seed=candidate['witness'],
                          witness=state['best_witness'])
                visits[candidate['sha256']] = visits.get(candidate['sha256'], 0)+1
                if child['status'] == 'yielded':
                    queue.append(candidate)
                schedule['queue'] = [c['sha256'] for c in queue]
                schedule['last_status'] = child['status']
                save()
            state.pop('active_elite',None)
            explored.append(exploration_key)
            save()
        return improved

    try:
        if resume:
            state = json.loads(state_path.read_text())
            previous_contract = dict(state['contract'])
            # A missing margin field denotes the 5 cm default.
            previous_contract.setdefault('required_margin_m', .05)
            if previous_contract != contract:
                objective_update = quality_search_update_only(previous_contract, contract)
                if not (budget_increase_only(previous_contract, contract) or objective_update):
                    raise ValueError('campaign source/map/settings changed; create a new campaign')
                if objective_update:
                    state.setdefault('search_updates', []).append(dict(
                        previous=state['contract'], requested=contract, epoch_s=time.time()))
                    state['elite_first_done'] = False
                    if state['status']=='plateau':
                        state['status']='running'
                state.setdefault('budget_updates', []).append(dict(
                    previous=state['contract'], requested=contract, epoch_s=time.time()))
                state['contract'] = contract
                reopen_budget_limited_attempts(state, previous_contract, contract)
                predictor_reopened = (hybrid_time and reopen_budget_limited_predictor(
                    state, previous_contract, contract, output))
                if (state.get('retry_starts') or predictor_reopened) and state['status'] == 'plateau':
                    state['status'] = 'running'
                if state['status'] != 'plateau':
                    state.pop('completion_observation', None)
                save()
                event('budgets_increased', iterations=iterations,
                      stagnation_iterations=stagnation_iterations,
                      reopened=len(state.get('retry_starts', {})),
                      predictor_reopened=predictor_reopened)
            elif state['contract'] != contract:
                # Record the default margin without invalidating a matching campaign.
                state['contract'] = contract
                save()
            if state['status'] in ('target_reached', 'plateau', 'search_domain_reached'):
                event('already_finished', status=state['status'], best_lap_s=state['best_lap_s'])
                return state
            state['status'] = 'running' if state['status'] != 'initializing' else 'initializing'
        else:
            # Baseline is rechecked by current code; a saved label is not a
            # certificate. No search starts from an unvalidated incumbent.
            state = dict(schema='sdu-apex-command-campaign/v1', contract=contract,
                status='initializing', best_witness=None, best_lap_s=None,
                attempts=[], active=None, source_only=True,
                unity_validated=False, runtime_promoted=False)
            save()
        if state['status'] == 'initializing':
            baseline_dir = unused_directory(output/'baseline')
            baseline = certify(repo, seed, map_path, baseline_dir, **margin_kwargs)
            if baseline['status'] != 'source_witness_passed':
                raise ValueError('initial witness fails current source gates')
            state.update(status='running', best_witness=str(baseline_dir/'witness.npz'),
                         best_lap_s=baseline['trial_lap_s'])
        save()
        if on_improvement is not None:
            on_improvement(Path(state['best_witness']), state['best_lap_s'])
        if elite_first and elite_refinements and not state.get('elite_first_done'):
            event('elite_first_search', best_lap_s=state['best_lap_s'])
            explore_elites(Path(state['best_witness']))
            state['elite_first_done']=True
            save()
        while True:
            if cancel_requested is not None and cancel_requested():
                raise KeyboardInterrupt
            incumbent = Path(state['best_witness'])
            incumbent_sha256 = file_hash(incumbent)
            old_count = source_count(incumbent)
            # 30 intervals is a numerical search-domain guard, not a physical
            # vehicle-time floor. No requested lap target stops an open search.
            minimum = contract['target_intervals'] or 30
            counts = trial_counts(old_count, coarse_fraction, minimum)
            if not counts:
                state.update(status=('target_reached' if target_seconds is not None
                                     else 'search_domain_reached'), active=None)
                save()
                break
            rotations = sorted(set(int(source_count(incumbent)*i/phases) for i in range(phases)))
            improved = False
            starts = search_starts(counts, rotations, old_count, include_packet_starts)
            if scout_cpu_seconds is not None:
                starts = breadth_scout_starts(starts)
            prediction = state.get('time_predictions', {}).get(incumbent_sha256)
            pending_retry = state.get('predictor_retry') or {}
            if hybrid_time and (state.get('active_predictor') or
                                pending_retry.get('incumbent_sha256') == incumbent_sha256):
                prediction = time_prediction(incumbent, old_count)
            if prediction and prediction.get('status') == 'uncertified_time_proposal':
                suggested = max(minimum, prediction['proposed_intervals'])
                if suggested < old_count:
                    starts.insert(0, (suggested, 0, 'time-predictor'))
            active_key = (state.get('active') or {}).get('key')
            if active_key:
                # Increasing budgets can reopen an EARLIER phase. Finish the
                # interrupted phase first, rather than overwrite its context.
                starts.sort(key=lambda item:
                    f'from{old_count:03d}_{item[0]:03d}_phase{item[1]:03d}_{item[2]}' != active_key)
            for start_index, (count, rotation, strategy) in enumerate(starts):
                key = f'from{old_count:03d}_{count:03d}_phase{rotation:03d}_{strategy}'
                if any(a['key'] == key for a in state['attempts']): continue
                directory = output/key
                directory.mkdir(exist_ok=True)
                active = state.get('active')
                if active is not None and active['key'] == key:
                    cuts = {tuple(c) for c in active['cuts']}
                    previous = Path(active['output'])
                    if (previous/'report.json').exists():
                        report = json.loads((previous/'report.json').read_text())
                        start = previous/'witness.npz'
                    elif (previous/'best_iterate.npz').exists():
                        report = None
                        start = previous/'best_iterate.npz'
                    else:
                        report, start = None, Path(active['seed'])
                    refinement = active['refinement']
                elif key in state.get('retry_starts', {}):
                    retry = state['retry_starts'][key]
                    start = Path(retry['seed'])
                    cuts = {tuple(c) for c in retry['cuts']}
                    report, refinement = None, 0
                else:
                    start = (Path(prediction['proposed_seed'])
                             if strategy == 'time-predictor' else incumbent)
                    if rotation:
                        start = phase_seed(incumbent, rotation, directory/'phase_seed.npz')
                    cuts, report, refinement = set(), None, 0
                producer_stop = None
                while True:
                    if report is None:
                        index = 0
                        while (directory/f'solve_{index:03d}').exists(): index += 1
                        destination = directory/f'solve_{index:03d}'
                        state['active'] = dict(key=key, output=str(destination), seed=str(start),
                            cuts=sorted(cuts), refinement=refinement)
                        save()
                        event('solve', key=key, refinement=refinement,
                              target_lap_s=count*.025, output=str(destination))
                        report = solve(repo=repo, checkpoint=None, mesh=None, audit=None,
                            map_path=map_path, output=destination, count=count,
                            iterations=iterations,
                            cpu_seconds=1.e20 if scout_cpu_seconds is None else scout_cpu_seconds,
                            command_seed=start,
                            workers=workers, clearance_cuts=sorted(cuts),
                            shorten_packet=strategy == 'drop-packet' and source_count(start) == count+1,
                            recondition_seed=hybrid_time and source_count(start) != count,
                            stagnation_iterations=stagnation_iterations,
                            cancel_requested=cancel_requested,
                            # Recover independently verified shortening
                            # checkpoints before IPOPT gets stuck minimizing
                            # objective dual residuals at the track wall.
                            early_clearance_target_m=0.,
                            **margin_kwargs)
                        start = destination/'witness.npz'
                    producer_stop = _producer_stop(report)
                    cuts.update(tuple(c) for c in report.get('source_clearance_cuts', []))
                    if report['status'] != 'source_witness_passed':
                        # A source-correct, single-picometre wall shortfall is
                        # a numerical boundary issue, NOT evidence of a
                        # physical collision. Try a rigid SE(2) perturbation,
                        # then independently rerun the unchanged source
                        # dynamics and 1ms perimeter validator.
                        from rigid_pose_polish import recover_numerical_near_miss
                        if (report.get('rollout') and
                                report.get('max_constraint_violation',float('inf'))<=1e-5 and
                                -1e-6 <= report['rollout'].get(
                                    'minimum_1ms_footprint_slack_m',-float('inf')) < 0.):
                            rigid_dir=unused_directory(directory/'rigid_recovery')
                            rigid=recover_numerical_near_miss(
                                repo,start,map_path,rigid_dir,margin=margin,certify=certify_with_margin)
                            if rigid is not None:
                                start=Path(rigid['witness'])
                                report=json.loads(Path(rigid['certificate']).read_text())
                                event('rigid_near_miss_certified',key=key,
                                      lap_s=report['trial_lap_s'],
                                      numerical_only=rigid['numerical_only'],
                                      shifted_slack_m=rigid['shifted_slack_m'])
                    if report['status'] == 'source_witness_passed':
                        destination = unused_directory(directory/'certified')
                        checked = certify(repo, start, map_path, destination,
                                          **margin_kwargs)
                        if checked['status'] == 'source_witness_passed':
                            state.update(best_witness=str(destination/'witness.npz'),
                                best_lap_s=checked['trial_lap_s'])
                            improved = True
                            save()
                            if on_improvement is not None:
                                on_improvement(Path(state['best_witness']), state['best_lap_s'])
                            event('faster_source_witness', lap_s=state['best_lap_s'],
                                  witness=state['best_witness'], unity_validated=False)
                        break
                    if scout_cpu_seconds is not None:
                        # Keep the primal/report, but don't repeat an expensive local
                        # solve before all configured duration starts have a turn.
                        break
                    discovered = reported_clearance_cuts(report)
                    if (report['max_constraint_violation'] <= 1.e-3 and
                            report['rollout']['full_lap_xy_max_m'] <= .05 and
                            refinement < refinements and discovered-cuts):
                        cuts.update(discovered)
                        refinement += 1
                        event('source_clearance_constraints_added', key=key,
                              new_cuts=sorted(discovered),total_cuts=len(cuts),
                              refinement=refinement,
                              reason=report.get('termination_reason'))
                        report = None
                        continue
                    # A close dynamic residual can need repair even when
                    # no wall cut is missing. Do not confuse "no new wall
                    # cuts" with full feasibility or numerical stagnation.
                    if (report.get('ipopt_status') in ('Maximum_Iterations_Exceeded', 'User_Requested_Stop')
                            and report['max_constraint_violation'] < report.get('initial_residual', 0.)*.5
                            and report['max_constraint_violation'] > 1.e-5):
                        report = None
                        event('continue_improving_primal', key=key)
                        continue
                    break
                state['attempts'].append(dict(key=key, status=report['status'],
                    report=str(start.with_name('report.json')),
                    parent_sha256=incumbent_sha256, producer_stop=producer_stop,
                    residual=report.get('max_constraint_violation'), certified=improved))
                state['active'] = None
                state.get('retry_starts', {}).pop(key, None)
                save()
                completed_this_visit += 1
                if attempt_slice is not None and completed_this_visit >= attempt_slice:
                    state.update(status='yielded', active=None)
                    save()
                    event('branch_yielded', completed_starts=completed_this_visit,
                          best_lap_s=state['best_lap_s'])
                    return state
                if improved: break
                if hybrid_time and prediction is None:
                    prediction = time_prediction(incumbent, old_count)
                    if prediction.get('status') == 'uncertified_time_proposal':
                        suggested = max(minimum, prediction['proposed_intervals'])
                        if suggested < old_count:
                            starts.insert(start_index+1, (suggested, 0, 'time-predictor'))
            if not improved:
                improved=explore_elites(incumbent)
            if not improved:
                observation = _observe_campaign_stop(state, incumbent_sha256)
                state.update(status='plateau', active=None, completion_observation=observation)
                save()
                event('plateau', best_lap_s=state['best_lap_s'],
                      completion_observation=observation,
                      note='All configured starts tried; not a physical/global lower bound.')
                break
        event('finished', status=state['status'], best_lap_s=state['best_lap_s'])
        return state
    except BaseException:
        if state is not None and state['status'] == 'running':
            state['status'] = 'interrupted'
            save()
        raise
    finally:
        lock.close()


def show_status(output):
    state = json.loads((output/'campaign.json').read_text())
    best = f"{state['best_lap_s']:.6f} s" if state['best_lap_s'] is not None else 'baseline validation pending'
    print(f"Campaign: {state['status']} | best source lap {best}")
    print(f"Completed starts: {len(state['attempts'])} | runtime changed: no")
    active = state.get('active')
    if active:
        print(f"Active: {active['key']} | clearance pass {active['refinement']}")
        checkpoint = Path(active['output'])/'best_iterate.npz'
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as data:
                print(f"Durable best: iteration {int(data['iteration'])} | residual "
                      f"{float(data['max_constraint_violation']):.6g}")
        print(f"Output: {active['output']}")
    print(f"Best witness: {state['best_witness']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', type=Path, help='Read-only campaign status; no solve')
    parser.add_argument('--seed', type=Path)
    parser.add_argument('--map', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--target-seconds', type=float, default=None,
                        help='Optional stop target; default searches until configured starts plateau')
    parser.add_argument('--coarse-fraction', type=float, default=.1,
                        help='Try coarse duration reductions before single-packet refinement')
    parser.add_argument('--scout-cpu-seconds', type=float,
                        help='Opt-in breadth pass: one capped exact solve per start, '
                             'different durations before alternate starts; no hybrid/elite passes')
    parser.add_argument('--phases', type=int, default=8)
    parser.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    parser.add_argument('--iterations', type=int, default=1500)
    parser.add_argument('--stagnation-iterations', type=int, default=250)
    parser.add_argument('--refinements', type=int, default=6)
    parser.add_argument('--margin', type=float, default=.05,
                        help='Additional clearance beyond perimeter-probe geometry, metres (default 0.050)')
    parser.add_argument('--rear-slip-limit', type=float, default=None,
                        help='Absolute rear WheelHit lateral slip at every 1 ms tick (default off)')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume-if-exists', action='store_true',
                        help='For unattended service restarts: resume a matching saved campaign')
    parser.add_argument('--no-packet-starts', action='store_true')
    parser.add_argument('--time-sectors', type=int, default=1,
                        help='cyclic timing degrees of freedom in the 24/25 ms predictor')
    parser.add_argument('--hybrid-time-search', action='store_true',
                        help='After a failed shortening, propose geometry/controls with a time objective')
    args = parser.parse_args()
    if args.status:
        show_status(args.status)
        return
    if not all((args.seed, args.map, args.output)):
        parser.error('--seed, --map and --output required')
    stop_requested = [False]
    def interrupted(signum, frame):
        stop_requested[0] = True
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        run_campaign(repo=Path(__file__).resolve().parents[1], seed=args.seed,
            map_path=args.map, output=args.output, target_seconds=args.target_seconds,
            phases=args.phases, workers=args.workers, iterations=args.iterations,
            stagnation_iterations=args.stagnation_iterations, refinements=args.refinements,
            resume=args.resume or (args.resume_if_exists and (args.output/'campaign.json').exists()),
            include_packet_starts=not args.no_packet_starts,
            coarse_fraction=args.coarse_fraction, scout_cpu_seconds=args.scout_cpu_seconds,
            hybrid_time=args.hybrid_time_search,time_sectors=args.time_sectors,
            margin=args.margin, rear_slip_limit=args.rear_slip_limit,
            cancel_requested=lambda: stop_requested[0])
    except KeyboardInterrupt:
        print('Interrupted; best witness and active primal retained. Use --resume.', flush=True)


if __name__ == '__main__':
    main()
