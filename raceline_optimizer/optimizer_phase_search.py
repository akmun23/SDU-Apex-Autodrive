"""Autonomous fixed-clock margin exploration and one-tick speed retries."""
import hashlib
import time

import casadi as ca
import numpy as np

from optimizer_alternative_timing import alternative_one_tick
from optimizer_literal_kernel import LiteralPrefixKernel
from optimizer_margin_search import rigid_margin_candidate
from optimizer_periodic_replay import SCALES
from optimizer_variable_shooting import admissible, condition, cycle, projection
from optimizer_variable_witness import make_fixture
from speed_margin_policy import Attempt, Frontier, Proof


def fingerprint(ticks):
    return hashlib.sha256(np.asarray(ticks,dtype='<i8').tobytes()).hexdigest()


def polish_margin(reference,verified,plant,authority,road,poll,budget,emit,store,workers):
    """Use a distinct fixed-clock budget, growing the verified margin frontier.

    Keeps the original command clock unchanged, promotes only fresh physical
    proof, and saves each real improvement before starting the next attempt.
    """
    end=time.monotonic()+max(0.,budget)
    anchor,check=reference,verified
    best=None
    gain=.50
    for attempt in range(6):
        started=time.monotonic()
        left=end-started
        if left<5.:
            break
        family='rigid' if attempt==0 else 'dynamic-clearance'
        deadline=min(end,started+(8. if attempt==0 else 23.))
        def margin_poll():
            poll()
            if time.monotonic()>=deadline:
                raise TimeoutError('fixed-clock margin reserve')
        goal=check['extra_mm']+gain
        outcome='resolved'
        try:
            if family=='rigid':
                witness=rigid_margin_candidate(anchor,check,road.footprint,road.gates,margin_poll,
                                               time_left=lambda:deadline-time.monotonic()-1.6)
            else:
                q=np.column_stack((anchor.knots[:-1],anchor.commands))
                kernel=LiteralPrefixKernel(ca,plant.library,anchor.ticks,SCALES,
                                           admissible,workers=workers)
                q,info=projection(q,kernel,road,margin_poll,
                                  lambda:time.monotonic()>=deadline-2.,
                                  clearance_goal=.05+goal*.001)
                witness=None
                if info['log'][-1]['max_scaled']<=1.e-5:
                    witness=make_fixture(anchor.ticks,q[:,21:],cycle(q,road.winding),
                                        winding=anchor.winding,map_sha256=anchor.map_sha256,
                                        route_sha256=anchor.route_sha256,
                                        model_sha256=anchor.model_sha256,scales=SCALES)
                elif info['stop']=='proof reserve':
                    outcome='censored'
            if witness is not None:
                if tuple(witness.ticks)!=tuple(reference.ticks):
                    raise ValueError('margin candidate changed the literal clock')
                candidate=plant.prove(witness,authority,poll=margin_poll)
                margin_poll()
                if candidate['extra_mm']>=check['extra_mm']+.10:
                    store(witness,candidate)
                    anchor,check=witness,candidate
                    best=(anchor,check)
                    outcome='proved'
        except TimeoutError:
            outcome='censored'
        except (ValueError,RuntimeError) as err:
            outcome='invalid'
            emit('candidate_refusal',dict(target_ms=sum(reference.ticks),reason=str(err)))
        emit('margin_retry',dict(outcome=outcome,seconds=time.monotonic()-started,
                                 family=family,guide_extra_mm=goal))
        if family=='dynamic-clearance':
            if outcome=='proved':
                gain=min(2.,gain*1.35)
            else:
                if gain<=.125:
                    break
                gain=max(.125,gain*.5)
    return best


def search_floor(reference, verified, seed_row, ordinary_clock, ordinary_paid, censored,
                 plant, authority, road, poll, remaining, emit, store_margin, store_speed, workers):
    """Keep the original witness, try a distinct speed schedule, then trade phases.

    Outcomes from the two margin/speed phases are proposals until independently
    checked. A local stall or this budget ending is not an optimality claim.
    """
    fastest=Proof(sum(reference.ticks),verified['extra_mm'],seed_row)
    policy=Frontier(fastest)
    parents={fastest.digest:(reference,verified)}
    target=fastest.ms-1
    used={ordinary_clock} if ordinary_clock is not None else set()
    if ordinary_clock is not None:
        policy.update(Attempt('speed',fastest.digest,target,'weighted',ordinary_clock,
                              ordinary_paid,'censored' if censored else 'resolved'))

    def attempt(parent, excluded, cap):
        started=time.monotonic()
        stop=min(started+cap,started+remaining()-1.)
        def arm_poll():
            poll()
            if time.monotonic()>=stop:
                raise TimeoutError('speed attempt reserve')
        def solve_poll():
            poll()
            if time.monotonic()>=stop-1.:
                raise TimeoutError('speed projection reserve')
        old,_=parents[parent.digest]
        q=np.column_stack((old.knots[:-1],old.commands))
        raw=ca.external('sdu_command_prefix',str(plant.library))
        proposal=alternative_one_tick(q,old.ticks,raw,excluded,arm_poll)
        if proposal is None:
            emit('speed_retry',dict(target_ms=target,parent=parent.digest,outcome='no new schedule'))
            return None
        z,N,meta=proposal
        key=meta['fingerprint']
        excluded.add(key)
        kernel=LiteralPrefixKernel(ca,plant.library,N,SCALES,admissible,workers=workers)
        z,_=condition(z,N,kernel.raw,arm_poll)
        z,info=projection(z,kernel,road,solve_poll,
                            lambda:remaining()<=2 or time.monotonic()>=stop-1.)
        defect=info['log'][-1]['max_scaled']
        checked=None
        outcome='censored' if info['stop']=='proof reserve' else 'resolved'
        if defect<=1.e-5 and time.monotonic()<stop and remaining()>1.:
            trial=make_fixture(N,z[:,21:],cycle(z,road.winding),winding=old.winding,
                              map_sha256=old.map_sha256,route_sha256=old.route_sha256,
                              model_sha256=old.model_sha256,scales=SCALES)
            try:
                checked=plant.prove(trial,authority,poll=arm_poll)
                arm_poll()
            except (ValueError,RuntimeError) as err:
                emit('candidate_refusal',dict(parent=parent.digest,target_ms=target,reason=str(err)))
            else:
                outcome='proved'
        cost=max(1.e-6,time.monotonic()-started)
        emit('speed_retry',dict(target_ms=target,parent=parent.digest,outcome=outcome,
                               seconds=cost,defect=defect,**meta))
        if checked is None:
            policy.update(Attempt('speed',parent.digest,target,'one-hold',key,cost,outcome))
            return None
        store_speed(trial,checked)
        return trial,checked

    def safe_attempt(parent, excluded, cap):
        try:
            return attempt(parent,excluded,cap)
        except TimeoutError:
            emit('speed_retry',dict(target_ms=target,parent=parent.digest,outcome='censored'))
            return None

    if remaining()<12:
        return None,None
    trial=safe_attempt(fastest,used,min(22.,max(5.,remaining()*.23)))
    if trial is not None:
        return trial,None
    if policy.phase=='speed':
        policy.explore_margin_after_floor()
    emit('phase',dict(phase=policy.phase,reason=policy.reason,lap_ms=fastest.ms))
    if remaining()<12:
        return None,None
    began=time.monotonic()
    margin=polish_margin(reference,verified,plant,authority,road,poll,
                         min(65.,max(12.,remaining()-26.)),emit,store_margin,workers)
    if margin is not None:
        witness,check=margin
        candidate_proof=Proof(fastest.ms,check['extra_mm'],
            hashlib.sha256(np.asarray(check['trace'],dtype='<f8').tobytes()).hexdigest())
        parents[candidate_proof.digest]=margin
        policy.update(Attempt('margin',fastest.digest,fastest.ms,'continued-margin',
                              candidate_proof.digest,max(1.e-6,time.monotonic()-began),
                              'proved',candidate_proof))
    if margin is None:
        # Keep exploring speed via another family/schedule; never report a
        # lower bound merely because this fixed-clock move did not pay.
        emit('phase',dict(phase='speed',reason='no verified wall gain in this margin neighborhood'))
        policy.phase='speed'
        for _ in range(3):
            if remaining()<8:
                break
            before=len(used)
            trial=safe_attempt(fastest,used,min(25.,remaining()-3.))
            if trial is not None:
                return trial,None
            if len(used)==before:
                break
        return None,None
    emit('phase',dict(phase=policy.phase,reason=policy.reason,lap_ms=fastest.ms,
                      extra_mm=margin[1]['extra_mm']))
    # Alternate the parents so neither monopolizes the remaining time.
    # This matches requested time and per-arm effort; candidate schedules
    # are ranked independently and may differ between the two parents.
    parents_now=policy.choices()
    excluded={p.digest:set(used) for p in parents_now}
    results=[]
    for round_no in range(3):
        cap=min(35.,(remaining()-5.)/2.)
        if cap<5:
            break
        progress=False
        for parent in parents_now[::1 if round_no%2==0 else -1]:
            seen=excluded[parent.digest]
            count=len(seen)
            trial=safe_attempt(parent,seen,cap)
            progress|=(len(seen)>count)
            if trial is not None:
                results.append(trial)
        if results or not progress:
            break
    if results:
        trial=max(results,key=lambda t:t[1]['extra_mm'])
        return trial,margin
    return None,margin
