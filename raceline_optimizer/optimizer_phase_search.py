"""Autonomous fixed-clock margin exploration and one-tick speed retries."""
import hashlib
import math
import time

import casadi as ca
import numpy as np

from optimizer_alternative_timing import alternative_one_tick
from optimizer_literal_kernel import LiteralPrefixKernel
from optimizer_margin_search import rigid_margin_candidate
from optimizer_variable_shooting import condition, cycle, projection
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
    while True:
        started=time.monotonic()
        left=end-started
        if left<=2.:
            return best,'budget exhausted'
        def margin_poll():
            poll()
            if time.monotonic()>=end:
                raise TimeoutError('fixed-clock margin reserve')
        goal=check['extra_mm']+gain
        outcome='resolved'
        solver_stop=None
        try:
            if family=='rigid':
                witness=rigid_margin_candidate(anchor,check,road.footprint,road.gates,margin_poll,
                                               time_left=lambda:end-time.monotonic()-1.6)
            else:
                q=np.column_stack((anchor.knots[:-1],anchor.commands))
                kernel=LiteralPrefixKernel(plant.library,anchor.ticks,workers=workers)
                q,info=projection(q,kernel,road,margin_poll,
                                  lambda:time.monotonic()>=end-2.,
                                  clearance_goal=.05+goal*.001)
                witness=None
                solver_stop=info['solver']
                if solver_stop=='proof reserve':
                    outcome='censored'
                if info['last_defect']<=1.e-5:
                    witness=make_fixture(anchor.ticks,q[:,21:],cycle(q,road.winding),
                                        winding=anchor.winding,map_sha256=anchor.map_sha256,
                                        route_sha256=anchor.route_sha256,
                                        model_sha256=anchor.model_sha256)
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
            solver_stop='outer margin deadline'
        except (ValueError,RuntimeError) as err:
            if outcome!='censored':
                outcome='invalid'
            emit('candidate_refusal',dict(target_ms=sum(reference.ticks),reason=str(err)))
        emit('margin_retry',dict(outcome=outcome,seconds=time.monotonic()-started,
                                 family=family,guide_extra_mm=goal,extra_mm=check['extra_mm'],
                                 solver_stop=solver_stop))
        if family=='dynamic-clearance':
            if outcome=='proved':
                gain=min(2.,gain*1.35)
            elif outcome=='censored':
                return best,'outer budget censored margin attempt'
            elif gain>.125:
                gain=max(.125,gain*.5)
            elif outcome=='resolved':
                return best,'smallest tested margin goal returned no verified gain'
            elif outcome=='invalid':
                return best,'margin attempt invalid'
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

    def attempt(parent, excluded):
        started=time.monotonic()

        def arm_poll():
            poll()
            if remaining()<=0.:
                raise TimeoutError('speed attempt reserve')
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
        kernel=LiteralPrefixKernel(plant.library,N,workers=workers)
        z=condition(z,N,kernel.raw,arm_poll)
        z,info=projection(z,kernel,road,arm_poll,lambda:remaining()<=2.)
        defect=info['last_defect']
        checked=None
        outcome='censored' if info['solver']=='proof reserve' else 'resolved'
        if defect<=1.e-5 and remaining()>0.:
            trial=make_fixture(N,z[:,21:],cycle(z,road.winding),winding=old.winding,
                              map_sha256=old.map_sha256,route_sha256=old.route_sha256,
                              model_sha256=old.model_sha256)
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

    def safe_attempt(parent, excluded):
        try:
            return attempt(parent,excluded)
        except TimeoutError:
            emit('speed_retry',dict(target_ms=target,parent=parent,outcome='censored'))
            return None

    left=remaining()
    if left<=2.:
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
            choices.insert(0,digest)
    if remaining()<=2.:
        return None,margin
    emit('phase',dict(phase='speed',reason=stop,lap_ms=fastest_ms,arms=len(choices)))
    # Try the wider parent first, then the original only if time remains.
    # Neither live solve is cut short to reserve time for the other.
    for parent in choices:
        if remaining()<=2.:
            break
        trial=safe_attempt(parent,set(used))
        if trial is not None:
            return trial,margin
    return None,margin
