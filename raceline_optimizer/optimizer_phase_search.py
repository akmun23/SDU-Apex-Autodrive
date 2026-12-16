"""Autonomous fixed-clock margin exploration and one-tick speed retries."""
import hashlib
import math
import time

import casadi as ca
import numpy as np

from optimizer_alternative_timing import alternative_one_tick
from optimizer_literal_kernel import LiteralPrefixKernel
from optimizer_margin_search import rigid_margin_candidate
from optimizer_periodic_replay import SCALES
from optimizer_variable_shooting import admissible, condition, cycle, projection
from optimizer_variable_witness import make_fixture


def fingerprint(ticks):
    return hashlib.sha256(np.asarray(ticks,dtype='<i8').tobytes()).hexdigest()


def polish_margin(reference,verified,plant,authority,road,poll,budget,emit,store,workers):
    """Use a distinct fixed-clock budget, growing the verified margin frontier.

    Keeps the original command clock unchanged, promotes only fresh physical
    proof, and saves each real improvement before starting the next attempt.
    """
    if not math.isfinite(budget):
        raise ValueError('finite fixed-clock margin budget required')
    end=time.monotonic()+max(0.,budget)
    anchor,check=reference,verified
    best=None
    gain=.50
    family='rigid'
    retry=None
    while True:
        started=time.monotonic()
        left=end-started
        if left<5.:
            return best,'budget exhausted'
        deadline=min(end,started+(8. if family=='rigid' else 35.))
        def margin_poll():
            poll()
            if time.monotonic()>=deadline:
                raise TimeoutError('fixed-clock margin reserve')
        goal=check['extra_mm']+gain
        outcome='resolved'
        resume_q=None
        try:
            if family=='rigid':
                witness=rigid_margin_candidate(anchor,check,road.footprint,road.gates,margin_poll,
                                               time_left=lambda:deadline-time.monotonic()-1.6)
            else:
                q=retry if retry is not None else np.column_stack((anchor.knots[:-1],anchor.commands))
                kernel=LiteralPrefixKernel(ca,plant.library,anchor.ticks,SCALES,
                                           admissible,workers=workers)
                start_q=q
                q,info=projection(q,kernel,road,margin_poll,
                                  lambda:time.monotonic()>=deadline-2.,
                                  clearance_goal=.05+goal*.001)
                witness=None
                if info['stop']=='proof reserve':
                    outcome='censored'
                    if not np.array_equal(q,start_q):
                        resume_q=q
                if info['log'][-1]['max_scaled']<=1.e-5:
                    witness=make_fixture(anchor.ticks,q[:,21:],cycle(q,road.winding),
                                        winding=anchor.winding,map_sha256=anchor.map_sha256,
                                        route_sha256=anchor.route_sha256,
                                        model_sha256=anchor.model_sha256,scales=SCALES)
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
            if outcome!='censored':
                outcome='invalid'
            emit('candidate_refusal',dict(target_ms=sum(reference.ticks),reason=str(err)))
        emit('margin_retry',dict(outcome=outcome,seconds=time.monotonic()-started,
                                 family=family,guide_extra_mm=goal,extra_mm=check['extra_mm'],
                                 continued=retry is not None))
        if family=='dynamic-clearance':
            if outcome=='proved':
                retry=None
                gain=min(2.,gain*1.35)
            elif gain>.125:
                retry=None
                gain=max(.125,gain*.5)
            elif outcome=='resolved':
                return best,'smallest tested margin goal returned no verified gain'
            elif outcome=='invalid':
                return best,'margin attempt invalid'
            elif retry is None and resume_q is not None and end-time.monotonic()>=5.:
                retry=resume_q
            else:
                return best,'margin attempt censored'
        family='dynamic-clearance'


def search_floor(reference, verified, seed_row, ordinary_clock, ordinary_paid, censored,
                 plant, authority, road, poll, remaining, emit, store_margin, store_speed, workers):
    """Work on margin first; probe speed once only after the tested plateau."""
    fastest_ms=sum(reference.ticks)
    target=fastest_ms-1
    used={ordinary_clock} if ordinary_clock is not None else set()
    parents={seed_row:(reference,verified)}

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
        old,_=parents[parent]
        q=np.column_stack((old.knots[:-1],old.commands))
        raw=ca.external('sdu_command_prefix',str(plant.library))
        proposal=alternative_one_tick(q,old.ticks,raw,excluded,arm_poll)
        if proposal is None:
            emit('speed_retry',dict(target_ms=target,parent=parent,outcome='no new schedule'))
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
                emit('candidate_refusal',dict(parent=parent,target_ms=target,reason=str(err)))
            else:
                outcome='proved'
        cost=max(1.e-6,time.monotonic()-started)
        emit('speed_retry',dict(target_ms=target,parent=parent,outcome=outcome,
                               seconds=cost,defect=defect,**meta))
        if checked is None:
            return None
        store_speed(trial,checked)
        return trial,checked

    def safe_attempt(parent, excluded, cap):
        try:
            return attempt(parent,excluded,cap)
        except TimeoutError:
            emit('speed_retry',dict(target_ms=target,parent=parent,outcome='censored'))
            return None

    left=remaining()
    if left<6.:
        return None,None
    emit('phase',dict(phase='margin',reason='one-tick speed attempt stalled',lap_ms=fastest_ms,
                      speed_attempt_seconds=ordinary_paid,speed_attempt_censored=censored))
    margin,stop=polish_margin(reference,verified,plant,authority,road,poll,
                              left,emit,store_margin,workers)
    emit('margin_stop',dict(reason=stop,lap_ms=fastest_ms))
    if stop!='smallest tested margin goal returned no verified gain':
        return None,margin

    choices=[seed_row]
    if margin is not None:
        digest=hashlib.sha256(np.asarray(margin[1]['trace'],dtype='<f8').tobytes()).hexdigest()
        parents[digest]=margin
        if digest!=seed_row:
            choices.append(digest)
    cap=min(35.,(remaining()-5.)/len(choices))
    if cap<5.:
        return None,margin
    emit('phase',dict(phase='speed',reason=stop,lap_ms=fastest_ms,arms=len(choices)))
    # Exactly one probe per parent with equal per-arm budget. Keep both verified
    # parent witnesses and pick the stronger margin if both faster trials pass.
    results=[]
    for parent in choices:
        trial=safe_attempt(parent,set(used),cap)
        if trial is not None:
            results.append(trial)
    return (max(results,key=lambda t:t[1]['extra_mm']) if results else None),margin

