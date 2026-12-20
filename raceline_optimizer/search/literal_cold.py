"""Signed map-only cold search using production plant and exact certification."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from raceline_optimizer.proposals.seam_repair import rescue_joint_seam, rescue_recursive_seam
from raceline_optimizer.search import seed as tire_seed
from raceline_optimizer.search.drafts import (direct_draft_spec, matching_direct_drafts,
                                              matching_margin_drafts, matching_speed_drafts, save_draft)
from raceline_optimizer.search.phase_search import (ParallelFloor, fixture_like, prove_witness, fingerprint,
                                                    search_floor, trace_identity)
from raceline_optimizer.search.seed import propose
from raceline_optimizer.search.shooting import LiteralPrefixKernel, admissible, condition, cycle, projection
from raceline_optimizer.track.authority import BODY_LIMITS, prepare_authority
from raceline_optimizer.track.footprint import IndexedRoad, geos_footprint_session
from raceline_optimizer.track.ros_map_io import resolve_ros_map
from raceline_optimizer.verify.native import NativeOrbit
from raceline_optimizer.verify.replay import STEER_MAX, TOL, load_fixture, make_fixture, publish_new, save_fixture


def seed(profile,target,dynamics,lim,winding=-1):
    X=profile[:,:2]
    assert np.array_equal(X[0],X[-1]) and len(X)>1000
    S=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(X,axis=0),axis=1))]
    spline=CubicSpline(S,X,bc_type='periodic')
    nod=np.arange(320)*S[-1]/320
    xy,d,dd=(spline(nod,k) for k in range(3))
    course=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    k=(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/np.linalg.norm(d,axis=1)**3
    k=gaussian_filter1d(k,1.3,mode='wrap')
    ds=np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)
    if np.isfinite(profile[:,3]).all():
        curve_speed=CubicSpline(S,profile[:,3],bc_type='periodic')
        v=np.clip(curve_speed(nod),1.2,9.3)
    else:
        w=np.minimum(9.3**2,8.5/np.maximum(abs(k),1.e-7))
        for _ in range(3):
            for i in range(len(nod)):w[(i+1)%len(nod)]=min(w[(i+1)%len(nod)],w[i]+10*ds[i])
            for i in reversed(range(len(nod))):w[i]=min(w[i],w[(i+1)%len(nod)]+14*ds[i])
        v=np.sqrt(w)
    un=2*ds/(v+np.roll(v,-1)); factor=un.sum()/(target*.001)
    ns=tuple(map(int,np.diff(np.rint(np.r_[0.,np.cumsum(un)]*target/un.sum()).astype(int))))
    assert sum(ns)==target and min(ns)>=1
    v*=factor
    beta=-.01*k*v*v/8.5
    yaw=course-beta
    dt=np.asarray(ns)*.001
    heading_rate=np.diff(np.r_[yaw,yaw[0]+winding*2*np.pi])/dt
    r=.5*(heading_rate+np.roll(heading_rate,1))
    u=v*np.cos(beta)
    vc=v*np.sin(beta)+.15532*r
    k_mid=.5*(k+np.roll(k,-1))
    steer=np.clip(np.arctan(.33*k_mid),-STEER_MAX,STEER_MAX)
    accel=(np.roll(u,-1)-u)/dt
    g=np.array([tire_seed.positive_throttle(lim,V,V/lim.radius,acc,h,d)
        for V,acc,h,d in zip(u,accel,k_mid,dt,strict=True)])
    z=np.array([(*dynamics.initial_state(float(V),float(steer[i-1]),lim.radius),steer[i],g[i]) for i,V in enumerate(u)])
    z[:,:6]=np.column_stack([xy,yaw,u,vc,r])
    assert admissible(z)
    return z,ns


def advance(previous,N,target,lim):
    n=np.asarray(N,dtype=float); dt=n*.001
    u,v,r=previous[:,3:6].T
    mean=lambda f:.5*(f+np.roll(f,-1))
    diff=lambda f:(np.roll(f,-1)-f)/dt
    dx=diff(u)-mean(v)*mean(r)+lim.drag*mean(u)
    dy=diff(v)+mean(u)*mean(r)
    head=.33+.67*np.maximum(0.,1.-np.hypot(dx/lim.ax,dy/lim.ay))
    head=gaussian_filter1d(head,1.3,mode='wrap')
    capacity=(n-1)*head
    ideal=n-(sum(N)-target)*capacity/capacity.sum()
    if min(ideal)<1.:return None
    ns=tuple(map(int,np.diff(np.rint(np.r_[0.,np.cumsum(ideal)]).astype(int))))
    assert sum(ns)==target and min(ns)>=1
    rate=(n+np.roll(n,1))/(ideal+np.roll(ideal,1))
    z=previous.copy()
    z[:,3:10]*=np.minimum(rate,16./z[:,3])[:,None]
    def tf(x,h):
        a=(np.roll(x[:,3],-1)-x[:,3])/h
        return np.array([tire_seed.positive_throttle(lim,U,H,A,K,T)
             for U,H,A,K,T in zip(x[:,3],np.mean(x[:,6:10],axis=1),a,x[:,5]/x[:,3],h,strict=True)])
    z[:,22]=np.clip(z[:,22]+tf(z,np.asarray(ns)*.001)-tf(previous,dt),.001,1.)
    return (z,ns) if admissible(z) else None

def resume_first_cut(lap_ms, remaining_s):
    """In shorter resumed runs, spend the first solve on a one-tick cut.

    Allow time for a distinct schedule or the margin branch instead of
    exhausting the short speed window on successive large-cut retries.
    Runs with more time keep the usual cut.
    """
    return 1 if remaining_s<145. else max(1,min(10,lap_ms//1000))


def save_durable_witness(dst, witness):
    """Publish a complete file exclusively; interruption cannot expose a partial witness."""
    publish_new(dst, lambda path: save_fixture(path, witness))


def joint_repair_eligible(info, remaining_s):
    # A numerical near-closure rule for one extra proposal family, not a
    # replacement for the existing convergence test or physical proof.
    return (info['solver']=='bounded local stall' and remaining_s>7.
            and TOL<info['last_defect']<=8.*TOL)


def should_branch_after_stall(info, cut, accepted_proof):
    """A tight verified trajectory with a fully stalled local cut needs diversity."""
    return (cut>1 and accepted_proof is not None and accepted_proof['extra_mm']<3.
            and info['solver']=='bounded local stall' and info['last_defect']>8.*TOL)


def verified_direct_cut(cut, lap_ms, margin, elapsed, clean, streak):
    """Grow only across consecutive clean proofs; never time-limit an attempt."""
    ceiling=80 if margin<3. else 150 if margin<8. else 250
    if margin<8.:next_cut=min(cut,ceiling)
    elif elapsed<6.:next_cut=min(ceiling,max(cut,int(.035*lap_ms)))
    elif elapsed>20.:next_cut=max(1,int(.75*cut))
    else:next_cut=cut
    if not clean or next_cut!=cut or cut>=ceiling:
        return next_cut,0,False
    streak+=1
    if streak<3:
        return next_cut,streak,False
    return min(ceiling,2*cut),0,True


def run(repo,image,metadata,output,direction,selected_route_id,budget_s,resume_witness=None,workers=1):
    start=time.monotonic()
    if not math.isfinite(budget_s) or budget_s<1:
        raise ValueError('invalid wall clock budget')
    if type(workers) is not int or not 1<=workers<=16:
        raise ValueError('workers must be an integer in [1,16]')
    output=Path(output)
    output.mkdir(mode=0o700,parents=False,exist_ok=False)
    paid=lambda:time.monotonic()-start
    floor_lane=None
    def poll():
        if floor_lane is not None:floor_lane.observe()
        if paid()>=budget_s:
            raise TimeoutError('search budget exhausted')

    best=None
    best_margin=None
    distributed_margin={}
    distributed_files={}
    accepted_witness=None
    accepted_proof=None
    resumed_direct=None
    side_verified=None
    floor_clock=None
    floor_paid=1.e-6
    floor_censored=False
    deferred_cut=0
    direct_streak=0
    tested_portfolio=False
    last_margin_stop=None
    failure=None
    stop='search exhausted'
    log_path=output/'run.jsonl'
    def record(event,value):
        nonlocal last_margin_stop
        if event=='margin_stop':
            last_margin_stop=value['reason']
        line=json.dumps(dict(event=event,**value),allow_nan=False)
        with log_path.open('a',encoding='utf-8') as stream:
            stream.write(line+'\n')
            stream.flush()
        print(line,flush=True)
    def save_proof(witness, checked, kind='orbit'):
        proof_paid=paid()
        track='competition' if direction=='counterclockwise' else 'practice'
        dst=output/f'{track}-{kind}-{sum(witness.ticks)}.npz'
        save_durable_witness(dst,witness)
        return dict(lap_s=checked['lap_s'], extra_mm=checked['extra_mm'],
                    trace_sha=hashlib.sha256(np.asarray(checked['trace'],dtype='<f8').tobytes()).hexdigest(),
                    witness=dst.name,witness_sha=hashlib.sha256(dst.read_bytes()).hexdigest(),
                    clearance_profile=checked['clearance_profile'],
                    proof_paid_s=proof_paid,paid_s=paid())

    def save_margin(witness, checked):
        nonlocal best_margin
        if best_margin is not None and checked['extra_mm']<=best_margin['extra_mm']:
            return
        identity=hashlib.sha256(np.asarray(checked['trace'],dtype='<f8').tobytes()).hexdigest()[:16]
        best_margin=save_proof(witness,checked,f'margin-{identity}')
        record('verified_margin',best_margin)

    if workers>1:
        from raceline_optimizer.proposals.portfolio_lane import PortfolioLane
        floor_lane=ParallelFloor(PortfolioLane(),record,workers,start+budget_s)

    def save_previous_margin(witness,checked):
        key=trace_identity(checked)[:16]
        result=save_proof(witness,checked,f'previous-margin-{key}')
        record('verified_previous_clock_margin',result)

    def save_distributed(witness, checked, sectors):
        sha=hashlib.sha256(np.asarray(checked['trace'],dtype='<f8').tobytes()).hexdigest()
        if sha not in distributed_files:
            distributed_files[sha]=(best_margin if best_margin is not None
                                    and best_margin['trace_sha']==sha else
                                    save_proof(witness,checked,f'profile-{sha[:16]}'))
        saved=distributed_files[sha]
        for sector in sectors:
            distributed_margin[sector]=saved
        record('verified_distributed_margin',dict(sectors=sectors,**saved))

    def save_speed(witness, checked):
        nonlocal best,best_margin
        ms=sum(witness.ticks)
        if best is not None and (ms>round(best['lap_s']*1000)
                or (ms==round(best['lap_s']*1000) and checked['extra_mm']<=best['extra_mm'])):
            return
        suffix=f"adaptive-{hashlib.sha256(np.asarray(checked['trace'],dtype='<f8').tobytes()).hexdigest()[:16]}"
        best=save_proof(witness,checked,suffix)
        best_margin=None
        distributed_margin.clear()
        distributed_files.clear()
        record('verified_speed',best)

    def adopt_speed(witness,checked,saved):
        nonlocal best,best_margin,accepted_witness,accepted_proof,parent,ns
        nonlocal tested_portfolio,deferred_cut,floor_clock
        best=saved;best_margin=None
        distributed_margin.clear()
        distributed_files.clear()
        accepted_witness,accepted_proof=witness,checked
        ns=witness.ticks
        parent=np.column_stack((witness.knots[:-1],witness.commands))
        tested_portfolio=False
        deferred_cut=0
        floor_clock=None

    def adopt_sidecar():
        nonlocal side_verified
        if side_verified is None:return False
        witness,checked,saved=side_verified
        side_verified=None
        if sum(witness.ticks)>=sum(accepted_witness.ticks):return False
        adopt_speed(witness,checked,saved)
        record('direct_sidecar_promoted',saved)
        return True

    def start_sidecar(old,proof,road,wide_target,*,depth=0,fallback=False,initial_cut=40):
        from raceline_optimizer.proposals.margin_lane import FloorLaneRequest
        step=(1 if fallback else 2) if depth else initial_cut
        goal=sum(old.ticks)-step
        warm=advance(np.column_stack((old.knots[:-1],old.commands)),old.ticks,goal,lim)
        if warm is None:return
        seed_q,ticks=warm
        ticks=tuple(ticks)
        if sum(ticks)!=goal:raise ValueError('direct sidecar changed requested clock')
        origin=trace_identity(proof)
        identity,name=direct_draft_spec(plant.digest,authority.map_digest,authority.route.sha256,origin,ticks)
        context=dict(family='direct-sidecar',parent=origin,cut_ms=step,target_ms=goal,
                     foreground_target_ms=wide_target,fingerprint=identity.fingerprint,
                     chain_depth=depth,fallback=fallback)

        def persist(q):
            if q is None:return
            try:
                folder=output/'pending'
                folder.mkdir(mode=0o700,parents=False,exist_ok=True)
                save_draft(folder/name,identity,q,ticks)
                record('direct_pending_saved',dict(context,file=name))
            except (ValueError,OSError) as exc:
                record('direct_pending_refusal',dict(context,reason=str(exc)))

        def finish(result,qualify):
            nonlocal side_verified
            kind=result['event']
            q=result.get('q',result.get('draft'))
            info=result.get('info',{})
            status=kind if kind!='result' else info['solver']
            next_parent=None
            terminal_nonproof=False
            proof_started=False
            try:
                actual=result.get('ticks')
                if kind=='result' and (not isinstance(actual,tuple) or actual!=ticks):
                    raise ValueError('missing or different direct sidecar clock')
                if qualify and kind=='result':
                    started=paid()
                    candidate=None
                    if info['last_defect']<=TOL and budget_s-paid()>0.:
                        proof_started=True
                        candidate=prove_witness(fixture_like(q,ticks,old,road),plant,authority,road,poll,
                                         lambda:budget_s-paid(),record)
                    elif joint_repair_eligible(info,budget_s-paid()):
                        proof_started=True
                        candidate=rescue_joint_seam(plant,authority,road,fixture_like(q,ticks,old,road),
                                                    poll,lambda:budget_s-paid(),record)
                    if candidate is not None:
                        witness,checked=candidate
                        if (sum(witness.ticks)!=goal or round(1000*checked['lap_s'])!=goal
                                or witness.model_sha256!=identity.model or witness.map_sha256!=identity.map
                                or witness.route_sha256!=identity.route or witness.winding!=old.winding):
                            raise ValueError('independent sidecar witness identity differs')
                        poll()
                        saved=save_proof(witness,checked,f'sidecar-{trace_identity(checked)[:16]}')
                        if side_verified is None or sum(side_verified[0].ticks)>goal:
                            side_verified=(witness,checked,saved)
                        status='verified'
                        next_parent=(witness,checked)
                        record('verified_direct_sidecar',dict(context,proof_seconds=paid()-started,**saved))
                    else:
                        # A missing proof is ambiguous if replay or repair was
                        # attempted, or this defect was near enough for repair
                        # but the reserve kept it from running. Only a clear
                        # numerical stall can dispatch a smaller cut here.
                        terminal_nonproof=(not proof_started and info['solver']=='bounded local stall'
                                           and info['last_defect']>8.*TOL and budget_s-paid()>2.)
                        if proof_started:status='proof inconclusive'
                        if depth or proof_started or info['solver']=='proof reserve' or paid()>=budget_s:
                            # Keep each width under its own literal vector and
                            # verified parent, including a failed wider probe.
                            persist(q)
                else:
                    persist(q)
            except TimeoutError:
                persist(q)
                status='censored'
            except (ValueError,RuntimeError) as exc:
                if proof_started:persist(q)
                status='refused'
                record('direct_sidecar_refused',dict(context,reason=str(exc)))
            record('direct_sidecar_terminal',dict(context,outcome=status,seconds=result.get('seconds'),
                                                   reason=result.get('error')))
            # collect() already released the lane. Continue a winning chain
            # across foreground handoffs, but not after a faster primary proof.
            # close() passes qualify=False and must never start new work.
            if qualify and budget_s-paid()>2.:
                incumbent_ms=sum(accepted_witness.ticks)
                if next_parent is not None and goal<incumbent_ms:
                    try:start_sidecar(*next_parent,road,wide_target,depth=depth+1)
                    except (ValueError,RuntimeError,OSError) as exc:
                        record('direct_sidecar_refused',dict(context,next_target_ms=goal-2,reason=str(exc)))
                elif step==2 and terminal_nonproof and sum(old.ticks)<=incumbent_ms:
                    record('direct_sidecar_fallback',dict(context,next_target_ms=sum(old.ticks)-1))
                    # No seed is taken from the failed 2 ms projection. The
                    # fallback regenerates advance from the same proved parent.
                    try:start_sidecar(old,proof,road,wide_target,depth=depth,fallback=True)
                    except (ValueError,RuntimeError,OSError) as exc:
                        record('direct_sidecar_refused',dict(context,next_target_ms=sum(old.ticks)-1,
                                                             reason=str(exc)))

        request=FloorLaneRequest(str(plant.library),ticks,seed_q,grid.free,grid.resolution,
                                 grid.origin,grid.yaw,BODY_LIMITS,authority.route.gates,road.winding,
                                 1,floor_lane.deadline,proof_reserve_s=2.,condition_seed=True,direct=True)
        floor_lane.start(request,context,finish)
        return True

    try:
        poll()
        authority=prepare_authority(image,metadata,direction=direction,selected_route_id=selected_route_id, racing=True)
        plant=NativeOrbit(repo,output/'native-cache')
        lim=tire_seed.limits(repo)
        grid=authority.grid
        with geos_footprint_session(grid.free,grid.resolution,grid.origin,grid.yaw,BODY_LIMITS,binary_candidates=True) as wall:
            road=SimpleNamespace(winding=authority.route.winding,gates=authority.route.gates,footprint=wall)
            if resume_witness is None:
                sat=IndexedRoad(grid,BODY_LIMITS)
                profile,score,signature=propose(authority.route,wall,sat,lim,poll,lambda:budget_s-paid())
                record('proposal',dict(score=score,profile_sha=signature,paid_s=paid()))
                proxy_ms=1000.*score
                target=int(np.ceil(1.32*proxy_ms/50.))*50
                cut=max(10,int(np.rint(target*.04/10.))*10)
                parent=None;ns=None
            else:
                resume=Path(resume_witness)
                rec=load_fixture(resume,expected_map=authority.map_digest,
                    expected_route=authority.route.sha256,expected_model=plant.digest,
                    expected_winding=authority.route.winding)
                # Filename, tick count, and any prior log are never sufficient.
                # Treat as a candidate until fresh replay succeeds.
                proof=plant.prove(rec,authority,poll=poll)
                proof_paid=paid()
                poll()
                ns=rec.ticks
                parent=np.column_stack((np.asarray(rec.knots)[:-1],rec.commands))
                accepted_witness,accepted_proof=rec,proof
                best=save_proof(rec,proof)
                best['proof_paid_s']=proof_paid
                cut=resume_first_cut(sum(ns),budget_s-paid())
                old_identity=trace_identity(proof)
                for draft_target,draft_q,draft_n,draft_path in matching_direct_drafts(
                        resume.parent/'pending',model=plant.digest,map_sha=authority.map_digest,
                        route=authority.route.sha256,parent=old_identity,parent_ms=sum(ns),poll=poll):
                    # Reject even a structurally valid draft if current advance
                    # cannot reproduce the exact hold sequence from this proof.
                    try:fresh=advance(parent,ns,draft_target,lim)
                    except (ValueError,RuntimeError,AssertionError) as exc:
                        record('direct_pending_refusal',dict(parent=old_identity,target_ms=draft_target,reason=str(exc)))
                        continue
                    if fresh is None or tuple(fresh[1])!=draft_n:
                        record('direct_pending_refusal',dict(parent=old_identity,target_ms=draft_target,
                               reason='draft does not match the direct advance schedule'))
                        continue
                    resumed_direct=(draft_q,draft_n,draft_path.name)
                    cut=sum(ns)-draft_target
                    break
                drafted=None if resumed_direct is not None else next(matching_speed_drafts(resume.parent/'pending',
                    model=plant.digest,map_sha=authority.map_digest,route=authority.route.sha256,
                    parent=trace_identity(proof),target_ms=sum(ns)-1),None)
                if drafted is None and resumed_direct is None:
                    drafted=next(matching_margin_drafts(resume.parent/'pending',
                        model=plant.digest,map_sha=authority.map_digest,route=authority.route.sha256,
                        parent=trace_identity(proof),ticks=ns),None)
                if drafted is not None:cut=0
                target=sum(ns)-max(1,cut)
                record('resume',dict(baseline=best,target_ms=target))
            while True:
                if floor_lane is not None:floor_lane.collect()
                if adopt_sidecar():
                    direct_streak=0
                    cut=40;target=sum(ns)-cut
                begin=paid()
                if begin>=budget_s-2.:
                    stop='search budget reserve'
                    break
                if cut<1:
                    direct_streak=0
                    if floor_lane is not None and floor_lane.direct_busy:
                        # The alternate clock is live. Do not start a dynamic
                        # margin solve or truncate it at this phase boundary.
                        poll()
                        time.sleep(min(.05,max(0.,budget_s-paid()-2.)))
                        continue
                    if tested_portfolio:
                        stop='tested portfolio and smaller cuts exhausted'
                        break
                    if accepted_witness is None:
                        stop='smallest literal cut exhausted'
                        break
                    target=sum(accepted_witness.ticks)-1
                    last_margin_stop=None
                    improved,_=search_floor(accepted_witness,accepted_proof,best['trace_sha'],
                                            floor_clock,floor_paid,floor_censored,
                                            plant,authority,road,poll,lambda:budget_s-paid(),
                                            record,save_margin,save_speed,workers,
                                            store_distributed=save_distributed,pending_dir=output/'pending',
                                            floor_lane=floor_lane,store_previous_margin=save_previous_margin,
                                            current_clock=lambda:round(best['lap_s']*1000),
                                            previous_log=Path(resume_witness).parent/'run.jsonl'
                                            if resume_witness is not None else None)
                    if improved is None:
                        stop=last_margin_stop or 'tested portfolio exhausted'
                        if deferred_cut>0 and stop=='tested portfolio exhausted':
                            cut,deferred_cut=deferred_cut,0
                            tested_portfolio=True
                            target=sum(ns)-cut
                            continue
                        break
                    tested_portfolio=False
                    deferred_cut=0
                    accepted_witness,accepted_proof=improved
                    ns=accepted_witness.ticks
                    parent=np.column_stack((accepted_witness.knots[:-1],accepted_witness.commands))
                    cut=1;target=sum(ns)-cut;floor_clock=None
                    continue
                init_start=paid()
                resumed=resumed_direct is not None
                had_parent=parent is not None
                if resumed:
                    direct_streak=0
                    draft_q,draft_n,draft_filename=resumed_direct
                    warm=(draft_q,draft_n)
                    resumed_direct=None
                    record('direct_pending_resume',dict(parent=trace_identity(accepted_proof),
                           target_ms=target,fingerprint=fingerprint(draft_n),file=draft_filename))
                else:
                    warm=advance(parent,ns,target,lim) if parent is not None else None
                if warm is None and parent is not None:
                    direct_streak=0
                    cut//=2
                    target=sum(ns)-cut
                    continue
                z,N=warm if warm is not None else seed(profile,target,plant,lim,road.winding)
                sidecar_eligible=(floor_lane is not None and not floor_lane.disabled
                                  and not resumed and cut==80 and accepted_proof is not None
                                  and accepted_proof['extra_mm']<3.)
                inherited_direct=bool(sidecar_eligible and floor_lane.direct_busy)
                # Reuse a worker already reserved for a previous direct sidecar;
                # a full-width foreground kernel cannot be shrunk mid-solve.
                native_workers=workers if floor_lane is None else floor_lane.foreground_workers
                if sidecar_eligible and not floor_lane.busy:
                    native_workers=min(native_workers,workers-1)
                can_sidecar=sidecar_eligible and native_workers<workers and (not floor_lane.busy or inherited_direct)
                attempt=dict(target_ms=target,cut_ms=cut,
                             parent=trace_identity(accepted_proof) if accepted_proof is not None else None)
                status_stage='preparing'
                last_status=paid()
                record('direct_attempt_start',dict(attempt,stage=status_stage,paid_s=last_status))

                def direct_status(stage,iteration=None,defect=None):
                    nonlocal status_stage,last_status
                    now=paid()
                    if stage==status_stage and now-last_status<30.:
                        return
                    status_stage,last_status=stage,now
                    record('direct_attempt_progress',dict(attempt,stage=stage,paid_s=now,
                           seconds=now-init_start,projection_iteration=iteration,projection_defect=defect))

                k=LiteralPrefixKernel(plant.library,N,workers=native_workers)
                if not resumed:z=condition(z,N,k.raw,poll)
                draft_spec=None
                last_accepted=None
                if accepted_witness is not None:
                    draft_spec=direct_draft_spec(plant.digest,authority.map_digest,
                                                 authority.route.sha256,trace_identity(accepted_proof),N)
                def remember_direct(q):
                    nonlocal last_accepted
                    last_accepted=q.copy()
                def keep_direct(q):
                    if q is None or draft_spec is None:return
                    identity,name=draft_spec
                    try:
                        folder=output/'pending'
                        folder.mkdir(mode=0o700,parents=False,exist_ok=True)
                        # This always saves the originally scheduled literal
                        # clock, never a later cyclic repair's rotated vector.
                        save_draft(folder/name,identity,q,draft_ticks)
                        record('direct_pending_saved',dict(parent=identity.parent,target_ms=identity.target_ms,
                                                           fingerprint=identity.fingerprint,file=name))
                    except (ValueError,OSError) as exc:
                        record('direct_pending_refusal',dict(parent=identity.parent,target_ms=identity.target_ms,
                                                              reason=str(exc)))
                draft_ticks=tuple(N)
                solve_start=paid()
                checkpoint=None
                tried_early=False
                early_seconds=0.
                def check_direct(z,defect):
                    nonlocal checkpoint,tried_early,early_seconds
                    # An extra qualification attempt, not a local stop or a new
                    # physical tolerance. Resume the same projection if refused.
                    # A paid direct draft can be near closure even though a
                    # restarted damping state would otherwise stall immediately.
                    # Only widen the search for a repair proposal; it still
                    # needs the original independent physical qualification.
                    upper=(16. if resumed else 12.)*TOL
                    if tried_early or not (8.*TOL<defect<=upper and budget_s-paid()>7.):
                        return False
                    tried_early=True
                    early_start=paid()
                    direct_status('verifying')
                    record('direct_joint_probe',dict(target_ms=target,defect=defect,cut_ms=cut))
                    try:
                        draft=make_fixture(N,z[:,21:],cycle(z,road.winding),winding=road.winding,
                                           map_sha256=authority.map_digest,route_sha256=authority.route.sha256,
                                           model_sha256=plant.digest)
                        checkpoint=rescue_joint_seam(plant,authority,road,draft,poll,
                                                      lambda:budget_s-paid(),record,max_origins=1)
                    except (ValueError,RuntimeError) as err:
                        record('candidate_refusal',dict(target_ms=target,reason=str(err)))
                    finally:
                        early_seconds=paid()-early_start
                    return checkpoint is not None
                opts=dict(try_qualify=check_direct) if parent is not None and cut==1 else {}
                if draft_spec is not None:opts['remember']=remember_direct
                sidecar_dispatched=False
                def observe_direct(iteration,defect,_clearance):
                    nonlocal can_sidecar,sidecar_dispatched
                    direct_status('projecting',iteration,defect)
                    if floor_lane is None:return False
                    if floor_lane.direct_busy:floor_lane.collect()
                    if side_verified is not None and sum(side_verified[0].ticks)<sum(ns):
                        # Yield before another tangent solve. The caller still
                        # immediately proves this iterate if its defect <= TOL.
                        return True
                    if (can_sidecar and not floor_lane.disabled and not floor_lane.busy
                            and iteration>=128 and defect>16.*TOL and budget_s-paid()>2.):
                        can_sidecar=False
                        # The preceding larger cut proved faster than its side
                        # attempt. Explore a distinct, smaller clock now rather
                        # than leaving the freed evaluator idle.
                        width=1 if inherited_direct else 40
                        try:sidecar_dispatched=bool(start_sidecar(accepted_witness,accepted_proof,road,target,
                                                               initial_cut=width))
                        except (ValueError,RuntimeError,OSError) as exc:
                            record('direct_sidecar_refused',dict(target_ms=sum(accepted_witness.ticks)-width,
                                                                reason=str(exc)))
                    return False
                try:
                    q,info=projection(z,k,road,poll,reserve=lambda:budget_s-paid()<=2.,
                                      observe=observe_direct,**opts)
                    proof_start=paid()
                    row=dict(target_ms=target,cut_ms=cut,**info)
                    if tried_early:row['early_joint_seconds']=early_seconds
                    checked=None
                    if checkpoint is not None:
                        witness,checked=checkpoint
                        N=witness.ticks
                        if sum(N)!=target:
                            raise ValueError('early joint proof changed lap clock')
                        q=np.column_stack((witness.knots[:-1],witness.commands))
                        row['early_joint_seam']=True
                    if checked is None and row['last_defect']<=TOL:
                        direct_status('verifying')
                        witness=make_fixture(N,q[:,21:],cycle(q,road.winding),winding=road.winding,
                            map_sha256=authority.map_digest,route_sha256=authority.route.sha256,
                            model_sha256=plant.digest)
                        try:
                            checked=plant.prove(witness,authority,poll=poll)
                        except (ValueError,RuntimeError) as err:
                            row['refused']=str(err)
                            if (isinstance(err,ValueError)
                                    and str(err)=='recursive seam' and budget_s-paid()>=5.):
                                rescued=rescue_recursive_seam(plant,authority,road,witness,poll,
                                                              record,seconds=budget_s-paid())
                                if rescued is not None:
                                    witness,checked=rescued
                                    q=np.column_stack((witness.knots[:-1],witness.commands))
                                    row['initial_proof_refusal']=row.pop('refused')
                                    row['repaired_recursive_seam']=True
                    if checked is None and parent is not None and joint_repair_eligible(info,budget_s-paid()):
                        direct_status('verifying')
                        rescue_start=paid()
                        try:
                            draft=make_fixture(N,q[:,21:],cycle(q,road.winding),winding=road.winding,
                                               map_sha256=authority.map_digest,route_sha256=authority.route.sha256,
                                               model_sha256=plant.digest)
                            rescued=rescue_joint_seam(plant,authority,road,draft,poll,lambda:budget_s-paid(),record)
                        except (ValueError,RuntimeError) as err:
                            row['joint_repair_refused']=str(err)
                            rescued=None
                        row['joint_repair_seconds']=paid()-rescue_start
                        if rescued is not None:
                            witness,checked=rescued
                            N=witness.ticks
                            if sum(N)!=target:
                                raise ValueError('joint seam recovery changed lap clock')
                            q=np.column_stack((witness.knots[:-1],witness.commands))
                            row['repaired_joint_seam_and_wall']=True
                    proof_paid=paid()
                except TimeoutError:
                    keep_direct(last_accepted)
                    raise
                # A dispatched sibling may prove after a natural foreground
                # refusal and select a new parent (even at the next loop top).
                # Keep the original 80 ms accepted draft under its original
                # parent/schedule before consuming any such pending promotion.
                if ((checked is None and (info['solver'] in ('proof reserve','sidecar handoff') or sidecar_dispatched))
                        or proof_paid>budget_s):
                    keep_direct(last_accepted)
                if checked is not None and proof_paid<=budget_s:
                    saved=save_proof(witness,checked)
                    adopt_speed(witness,checked,saved)
                    row['verified']={k:v for k,v in saved.items() if k not in ('proof_paid_s','paid_s')}
                elif parent is not None and cut==1:
                    floor_clock=fingerprint(N)
                    floor_paid=max(1.e-6,proof_paid-begin)
                    floor_censored=info['solver']=='proof reserve'
                row['timing_s']=dict(initialize=solve_start-init_start,
                                     project=max(0.,proof_start-solve_start-early_seconds),
                                     proof=proof_paid-proof_start+early_seconds)
                row['paid_s']=paid()
                record('candidate',row)
                if floor_lane is not None and floor_lane.direct_busy:floor_lane.collect()
                if adopt_sidecar():
                    direct_streak=0
                    cut=40;target=sum(ns)-cut
                    continue
                if parent is None:
                    target+=max(20,cut)
                    if target>1.8*proxy_ms:
                        stop='no admissible initial lap'
                        break
                elif 'verified' in row:
                    clean=(had_parent and not resumed and info['solver']=='target local residual'
                           and info['last_defect']<=TOL and 'initial_proof_refusal' not in row
                           and not row.get('repaired_joint_seam_and_wall') and not row.get('early_joint_seam'))
                    previous=cut
                    next_cut,streak,grew=verified_direct_cut(cut,sum(ns),checked['extra_mm'],
                                                            paid()-begin,clean,direct_streak)
                    if grew:
                        record('direct_cut_growth',dict(from_ms=previous,to_ms=next_cut,
                               parent_ms=sum(ns),parent=saved['trace_sha']))
                    cut,direct_streak=next_cut,streak
                    target=sum(ns)-cut
                elif (not tested_portfolio and should_branch_after_stall(info,cut,accepted_proof)):
                    direct_streak=0
                    deferred_cut=cut//2
                    floor_clock=None
                    floor_paid=max(1.e-6,proof_paid-begin)
                    floor_censored=False
                    record('search_redirect',dict(failed_cut_ms=cut,smaller_cut_deferred=deferred_cut,
                        scaled_defect=info['last_defect'],lap_ms=sum(ns),reason='natural stall on tight parent'))
                    cut=0
                    target=sum(ns)-1
                else:
                    direct_streak=0
                    cut//=2
                    target=sum(ns)-cut
    except KeyboardInterrupt:
        stop='user interrupted'
    except TimeoutError:
        stop='search budget'
    except (ValueError,RuntimeError,AssertionError,OSError,BadZipFile,EOFError,subprocess.SubprocessError) as exc:
        # Keep prior durable verified witnesses; distinguish unexpected errors
        # from a valid search result in both terminal JSON and exit status.
        failure=str(exc)
        stop='search error'
    finally:
        if floor_lane is not None:floor_lane.close()
        adopt_sidecar()
    result=dict(best=preferred_result(best,best_margin),paid_s=paid(),stop=stop,failure=failure,
                budget_s=budget_s,workers=workers,best_same_time_margin=best_margin,
                best_distributed_margin=distributed_margin,last_target_ms=target if 'target' in locals() else None)
    tmp=output/'run-summary.json.tmp'
    with tmp.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,output/'run-summary.json')
    fd=os.open(output,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    record('complete',result)
    if failure is not None:return 2
    return 0 if best is not None else 1


def preferred_result(speed,margin):
    """Report the widest independently proved witness at the fastest clock."""
    if (speed is not None and margin is not None
            and round(speed['lap_s']*1000)==round(margin['lap_s']*1000)
            and margin['extra_mm']>speed['extra_mm']):
        return margin
    return speed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--map',type=Path,required=True,help='ROS map YAML path')
    parser.add_argument('--output-dir',type=Path,required=True,help='unused output directory')
    parser.add_argument('--direction',choices=('clockwise','counterclockwise'),required=True)
    parser.add_argument('--route-id')
    parser.add_argument('--budget-s',type=float,default=600.)
    parser.add_argument('--workers',type=int,default=1,help='total native evaluation workers (shared by active candidates, not BLAS threads)')
    parser.add_argument('--resume-witness',type=Path,help='freshly verify and continue a saved orbit from this map and native model')
    args=parser.parse_args()
    image,md=resolve_ros_map(args.map)
    return run(args.repo_root.resolve(strict=True),image,md,args.output_dir,
               args.direction,args.route_id,args.budget_s,args.resume_witness,args.workers)


if __name__=='__main__':raise SystemExit(main())
