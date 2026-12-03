"""Deterministic routing for an independently certified offline Practice campaign.

This module schedules existing producers; it does not certify, promote, launch
a process, or mutate the journal. On resume the campaign must reconstruct all
events from the external anchor and recheck source evidence before passing them
here. A stopping decision is exhaustion of this policy, not a lower bound.
"""
from __future__ import annotations

import math
import re

VERSION = 'autonomous-fair-v1'
MAX_TURNS = 18
SOLVE_CPU_TOTAL = 112.0  # requested engine ceiling, not elapsed CPU or proof
PORTFOLIO_TOTAL = 3
PORTFOLIO_OPTIONS = dict(attempts=4, cpu_seconds=38.0, wall_seconds=55.0)
SHORTER_BUDGET = {
    'drop': (5.0, 10),
    'dense': (6.0, 12),
    'settled': (8.0, 14),
    'cuts': (10.0, 18),
}
DROP_PRIORITY = (1, 2, 4, 3, 6, 8)
CUT_LIMIT = 8
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def contract():
    """JSON-stable routing contract. Callers should also pin the code digest."""
    return dict(
        version=VERSION, max_turns=MAX_TURNS, solve_cpu_seconds=SOLVE_CPU_TOTAL,
        portfolio_max=PORTFOLIO_TOTAL, portfolio_options=dict(PORTFOLIO_OPTIONS),
        route_budgets={key: list(value) for key, value in SHORTER_BUDGET.items()},
        initial_drop_priority=list(DROP_PRIORITY),
        max_added_ticks=CUT_LIMIT, interrupted_producer_retries_per_route=1,
        replay_attempts_per_checkpoint=2, shorter_round_robin='least-visited-count-first',
        failure_policy='one-selected-independent-recovery-between-new-scouts',
        scope='verified-held-source-Practice-only', global_optimum_proven=False,
    )


def _sha(value):
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _number(value):
    if type(value) not in (int, float):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _budget(history, parent, minimum):
    count, parent_sha = parent.get('count'), parent.get('sha256')
    if (type(count) is not int or type(minimum) is not int or
            not 30 <= minimum <= count <= 512 or not _sha(parent_sha)):
        raise ValueError('invalid exact Practice routing parent or packet floor')
    if not isinstance(history, list) or len(history) > MAX_TURNS:
        raise ValueError('invalid committed Practice routing history length')
    own = []
    used = set()
    cpu = 0.0
    portfolios = 0
    cut_inputs = set()
    for i, row in enumerate(history):
        if not isinstance(row, dict) or not isinstance(row.get('turn'), dict):
            raise ValueError('routing requires a committed Practice turn')
        turn = row['turn']
        n, trail_count = turn.get('count'), row.get('parent_count')
        if (type(n) is not int or type(trail_count) is not int or
                not minimum <= n <= trail_count <= 512 or not _sha(row.get('parent_sha256'))):
            raise ValueError('committed Practice turn has invalid count or parent')
        kind = turn.get('kind')
        method = turn.get('method')
        if kind == 'portfolio':
            if n != trail_count or method is not None:
                raise ValueError('committed portfolio must retain exact duration')
            portfolios += 1
        elif kind == 'shorter':
            if (n >= trail_count or method not in SHORTER_BUDGET or
                    (method == 'drop' and trail_count != n+1) or
                    (turn.get('cpu_seconds'), turn.get('iterations')) != SHORTER_BUDGET[method]):
                raise ValueError('committed Practice solve route differs from its policy')
            cpu += SHORTER_BUDGET[method][0]
            if method == 'cuts':
                seed = turn.get('seed_event')
                ticks = _cuts(turn.get('cuts'), n)
                if type(seed) is not int or not 0 <= seed < i or ticks is None:
                    raise ValueError('committed Practice cut route has invalid seed or literal ticks')
                digest = history[seed].get('proposed_sha256')
                if not _sha(digest):
                    raise ValueError('committed Practice cut route has no exact candidate')
                cut_inputs.add((digest, n, tuple(sorted(ticks))))
        else:
            raise ValueError('unknown committed Practice routing method')
        if row.get('parent_sha256') == parent_sha:
            if trail_count != count:
                raise ValueError('a parent identity cannot have multiple durations')
            identity = (kind, method, n)
            if identity in used:
                raise ValueError('committed Practice route was dispatched twice')
            used.add(identity)
            own.append((i, row))
    if cpu > SOLVE_CPU_TOTAL or portfolios > PORTFOLIO_TOTAL:
        raise ValueError('committed Practice work exceeds its routing contract')
    return count, own, used, cpu, portfolios, cut_inputs


def _cuts(value, packets):
    if not isinstance(value, list) or not 1 <= len(value) <= CUT_LIMIT:
        return None
    result = []
    for cut in value:
        if (not isinstance(cut, list) or len(cut) != 2 or
                any(type(i) is not int for i in cut) or
                not 0 <= cut[0] < packets or not 1 <= cut[1] <= 25):
            return None
        item = tuple(cut)
        if item in result:
            return None
        result.append(item)
    return result


def _recovery(own, route, cut_inputs):
    """Choose measured replay evidence, never unverified solver flags."""
    ranked = []
    for i, row in own:
        turn, diagnosis = row['turn'], row.get('diagnosis')
        if (turn['kind'] != 'shorter' or turn.get('method') == 'cuts' or
                row.get('accepted') is not None or not isinstance(diagnosis, dict) or
                not _sha(row.get('outer_report_sha256')) or not _sha(row.get('proposed_sha256'))):
            continue
        count = turn['count']
        defect, periodic, drift, slack = (
            _number(diagnosis.get(key)) for key in
            ('local_defect', 'periodicity', 'recursive_xy_m', 'clearance_m')
        )
        if (any(x is None for x in (defect, periodic, drift, slack)) or
                min(defect, periodic, drift) < 0.0):
            continue
        label = diagnosis.get('label')
        ticks = _cuts(diagnosis.get('cuts'), count)
        if (label == 'wall-cut-ready' and ticks is not None and slack < 0.0
                and max(defect, periodic) <= 1.e-5 and drift <= .05
                and (row['proposed_sha256'], count, tuple(sorted(ticks))) not in cut_inputs):
            trial = route(count, 'cuts', 'repair-independent-wall-only-replay',
                          seed_event=i, cuts=[list(x) for x in ticks])
            if trial is not None:
                ranked.append(((0, -slack, drift, defect, count, i), trial))
        elif (label == 'dynamics-limited' and drift <= .30 and
                -0.02 <= slack and max(defect, periodic) <= .005):
            trial = route(count, 'settled', 'recondition-nearby-independent-dynamics-reject')
            if trial is not None:
                ranked.append(((1, drift, max(defect, periodic), max(0.0, -slack), count, i), trial))
        elif (label == 'slip-limited' and drift <= .05 and slack >= -.02
                and max(defect, periodic) <= 1.e-5):
            trial = route(count, 'dense', 'reseed-independent-slip-reject-under-unchanged-cap')
            if trial is not None:
                ranked.append(((2, drift, max(defect, periodic), max(0.0, -slack), count, i), trial))
    return min(ranked, key=lambda entry: entry[0])[1] if ranked else None


def next_turn(history, parent, minimum):
    """One stable JSON operation from a completed, externally anchored prefix.

    A cancelled or yielded slice that did not append an event does not spend
    this turn. Promotion is performed only by the independent campaign.
    """
    base, own, used, spent, portfolios, cut_inputs = _budget(history, parent, minimum)
    if len(history) >= MAX_TURNS or base == minimum:
        return None

    def route(count, method, rationale, **extra):
        seconds, iterations = SHORTER_BUDGET[method]
        if (not minimum <= count < base or spent+seconds > SOLVE_CPU_TOTAL or
                ('shorter', method, count) in used):
            return None
        return dict(kind='shorter', method=method, count=count, rationale=rationale,
                    cpu_seconds=seconds, iterations=iterations, **extra)

    geometry = None
    if portfolios < PORTFOLIO_TOTAL and ('portfolio', None, base) not in used:
        geometry = dict(kind='portfolio', count=base, rationale='change-certified-geometry-before-more-cuts',
                        **PORTFOLIO_OPTIONS)
    if geometry is not None and len(history) >= 2 and all(
            event['turn']['kind'] == 'shorter' for event in history[-2:]):
        return geometry
    if not own:
        first = route(base-1, 'drop', 'cheap-first-shorter-from-certified-parent')
        if first is not None:
            return first
    if geometry is not None and (own or spent+min(v[0] for v in SHORTER_BUDGET.values()) > SOLVE_CPU_TOTAL):
        return geometry

    # A completed failed route is evidence for scheduling only. In particular
    # a solver hitting wall/CPU time is not evidence that a duration cannot fit.
    last_reason = own[-1][1]['turn'].get('rationale') if own else None
    is_recovery = last_reason in ('repair-independent-wall-only-replay',
                                  'recondition-nearby-independent-dynamics-reject',
                                  'reseed-independent-slip-reject-under-unchanged-cap')
    if not is_recovery:
        recovery = _recovery(own, route, cut_inputs)
        if recovery is not None:
            return recovery

    # Round robin over unspent duration lanes, so a difficult first count
    # cannot starve alternate shorter counts and initializers.
    deltas = list(DROP_PRIORITY)
    deltas.extend(n for n in range(1, base-minimum+1) if n not in DROP_PRIORITY)
    rows = []
    for index, delta in enumerate(deltas):
        n = base-delta
        comparisons = sum(1 for k, _, sample in used if k == 'shorter' and sample == n)
        methods = ('dense', 'settled') if index % 3 != 1 else ('settled', 'dense')
        for method_index, method in enumerate(methods):
            job = route(n, method, 'open-unspent-duration-or-initializer')
            if job is not None:
                rows.append(((comparisons, index, method_index), job))
    if rows:
        return min(rows, key=lambda entry: entry[0])[1]
    # When all generic lanes have been exhausted, a remaining independently
    # warranted cut may still be useful even after a prior recovery.
    recovery = _recovery(own, route, cut_inputs)
    return recovery or geometry


def stop_explanation(history, parent, minimum):
    """Explain policy state without asserting physical exclusion or optimality."""
    base, own, used, _, portfolios, cut_inputs = _budget(history, parent, minimum)
    if len(history) >= MAX_TURNS:
        return 'campaign-turn-budget'
    if base == minimum:
        return 'requested-count-floor'
    if next_turn(history, parent, minimum) is not None:
        return 'yield-quota'

    # Compare against genuinely unspent work, not the cheapest method in the
    # table (its route may already be spent). This is explanatory only.
    def without_work_ceiling(count, method, rationale, **extra):
        if minimum <= count < base and ('shorter', method, count) not in used:
            return dict(kind='shorter', method=method, count=count, rationale=rationale, **extra)
        return None

    has_generic = any(
        without_work_ceiling(count, method, 'unused') is not None
        for count in range(minimum, base) for method in ('dense', 'settled')
    )
    if (has_generic or without_work_ceiling(base-1, 'drop', 'unused') is not None
            or _recovery(own, without_work_ceiling, cut_inputs) is not None):
        return 'configured-solver-work-ceiling'
    if portfolios >= PORTFOLIO_TOTAL and ('portfolio', None, base) not in used:
        return 'configured-portfolio-work-ceiling'
    return 'all-authorized-remaining-routes-spent'
