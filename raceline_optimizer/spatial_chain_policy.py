"""Finite routing policy for exact Practice source search. Not an optimality bound."""
from __future__ import annotations

import math

VERSION = 'failure-aware-v1'
MAX_TURNS = 6
SOLVE_CPU_TOTAL = 32.
PORTFOLIO_TOTAL = 2
PORTFOLIO_OPTIONS = dict(attempts=4, cpu_seconds=38., wall_seconds=55.)
SHORTER_BUDGET = {'drop': (5., 10), 'dense': (6., 12), 'settled': (8., 14), 'cuts': (10., 18)}
DROPS = (1, 2, 4, 8)
TICK_LIMIT = 8


def contract():
    return dict(version=VERSION,max_turns=MAX_TURNS,solve_cpu_seconds=SOLVE_CPU_TOTAL,
                portfolio_max=PORTFOLIO_TOTAL,portfolio_options=PORTFOLIO_OPTIONS,
                route_budgets={k:list(v) for k,v in SHORTER_BUDGET.items()},
                drops=list(DROPS),max_added_ticks=TICK_LIMIT,
                interrupted_producer_retries_per_route=1,replay_attempts_per_checkpoint=2)


def _metric(value):
    if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
        return float(value)
    return None


def classify(report, count, *, accepted, cut_builder):
    """Treat fresh replay as routing evidence, never as promotion permission."""
    if report is None:
        return dict(label='no-proposal',cuts=[])
    if report['status']=='source_witness_passed':
        return dict(label='accepted' if accepted else 'no-gain',cuts=[])
    if report['status']!='no_validated_witness':
        raise ValueError('invalid Practice routing report status')
    roll=report['rollout']
    defect=_metric(report.get('max_local_dynamic_defect'))
    periodic=_metric(report.get('max_periodicity_defect'))
    drift=_metric(roll.get('full_lap_xy_max_m'))
    slack=_metric(roll.get('minimum_1ms_footprint_slack_m'))
    data=dict(local_defect=defect,periodicity=periodic,recursive_xy_m=drift,clearance_m=slack,cuts=[])
    # A rejected dynamics reconstruction is not evidence that local map cuts
    # will move the full replay closer. Try the less defective initialization.
    if defect is None or periodic is None or drift is None:
        return dict(label='unknown-reject',**data)
    if max(defect,periodic)>1.e-5 or drift>.05:
        return dict(label='dynamics-limited',**data)
    if report.get('rear_slip_limit') is not None and roll.get('source_tick_rear_slip_validated') is not True:
        return dict(label='slip-limited',**data)
    if slack is None or slack>=0:
        return dict(label='unknown-reject',**data)
    raw=cut_builder(roll,report.get('source_clearance_cuts',[]),count)
    severity={(r['interval'],r['tick']):r['slack_m'] for r in roll.get(
        'violating_source_samples',roll.get('violating_source_ticks',[]))}
    cuts=sorted(set(raw),key=lambda p:(severity.get(p,0.),p))[:TICK_LIMIT]
    data['cuts']=[list(p) for p in cuts]
    return dict(label='wall-cut-ready' if cuts else 'wall-limited',**data)


def next_adaptive_turn(history,parent,minimum):
    """Return one deterministic, admissible, previously unspent action."""
    if len(history)>=MAX_TURNS or parent['count']<=minimum:
        return None
    own=[(i,e) for i,e in enumerate(history) if e['parent_sha256']==parent['sha256']]
    used={(e['turn']['kind'],e['turn'].get('method'),e['turn']['count']) for _,e in own}
    cpu=sum(e['turn'].get('cpu_seconds',0.) for e in history if e['turn']['kind']=='shorter')
    base=parent['count']
    def route(count,method,rationale,**details):
        seconds,iterations=SHORTER_BUDGET[method]
        if (count<minimum or count>=base or cpu+seconds>SOLVE_CPU_TOTAL
                or ('shorter',method,count) in used):
            return None
        return dict(kind='shorter',method=method,count=count,rationale=rationale,
                    cpu_seconds=seconds,iterations=iterations,**details)
    def geometry(rationale):
        if (sum(e['turn']['kind']=='portfolio' for e in history)>=PORTFOLIO_TOTAL
                or ('portfolio',None,base) in used):
            return None
        return dict(kind='portfolio',count=base,rationale=rationale,**PORTFOLIO_OPTIONS)
    if not own:
        turn=route(base-1,'drop','cheap-first-shorter')
        if turn:return turn
    if own:
        index,last=own[-1]
        reason=last['diagnosis']['label']
        target=last['turn']['count']
        if last['turn']['kind']=='shorter' and reason=='wall-cut-ready':
            cuts=last['diagnosis']['cuts']
            turn=route(target,'cuts','repair-confirmed-wall-only',seed_event=index,cuts=cuts) if cuts else None
            if turn:return turn
        if last['turn']['kind']=='shorter' and reason=='dynamics-limited':
            turn=route(target,'settled','recondition-dynamics-failure')
            if turn:return turn
        if last['turn']['kind']=='shorter' and reason=='slip-limited':
            turn=route(target,'dense','reseed-under-same-slip-cap')
            if turn:return turn
        if last['turn']['kind']=='shorter':
            turn=geometry('change-certified-geometry-after-local-failure')
            if turn:return turn
    for delta in DROPS:
        for method in ('dense','settled'):
            turn=route(base-delta,method,'expand-untried-time-and-method')
            if turn:return turn
    return geometry('explore-geometry-after-shorter-budget')


def stop_explanation(history,parent,minimum):
    if parent['count']<=minimum:return 'requested-count-floor'
    if len(history)>=MAX_TURNS:return 'turn-budget'
    if next_adaptive_turn(history,parent,minimum) is None:return 'route-or-component-budget'
    return 'yield-quota'
