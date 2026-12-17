"""Rotating fixed-clock geometry, regional clearance and literal speed search."""
import hashlib
import json
import time
from zipfile import BadZipFile

import casadi as ca
import numpy as np

from optimizer_alternative_timing import alternative_one_tick, alternative_transfer, wider_transfer
from optimizer_exact_seam import rescue_recursive_seam
from optimizer_joint_seam import rescue_joint_seam
from optimizer_literal_kernel import LiteralPrefixKernel
from optimizer_margin_search import rigid_margin_candidate
from optimizer_periodic_replay import TOL
from optimizer_pending_candidate import (CandidateID,margin_draft_spec,matching_margin_drafts,
                                         matching_speed_drafts,save_draft)
from optimizer_variable_shooting import condition, cycle, projection
from optimizer_variable_witness import make_fixture
from optimizer_wall_refinement import refine_literal_wall


class MarginProgress:
    """Rate-limited reporting, never an attempt deadline or a proof."""
    def __init__(self,emit,poll,identity,*,clock=None):
        self.emit=emit
        self.check=poll
        self.identity=identity
        self.clock=time.monotonic if clock is None else clock
        self.started=self.last=self.clock()
        self.stage='preparing'
        self.stats={}
        self.emit('margin_attempt_start',dict(identity,stage=self.stage))

    def observe(self,iteration,defect,clearance):
        self.stats=dict(projection_iteration=iteration,projection_defect=defect,
                        projection_extra_mm=(clearance-.05)*1000.)

    def poll(self):
        self.check()
        now=self.clock()
        if now-self.last>=30.:
            self.last=now
            self.emit('margin_attempt_progress',dict(self.identity,stage=self.stage,
                      seconds=now-self.started,**self.stats))


def fingerprint(ticks):
    return hashlib.sha256(np.asarray(ticks,dtype='<i8').tobytes()).hexdigest()


def trace_identity(verified):
    return hashlib.sha256(np.asarray(verified['trace'],dtype='<f8').tobytes()).hexdigest()


def hold_sectors(ticks, events):
    clock=int(sum(ticks))
    when=np.empty(4)
    if sorted(index for _,index in events)!=list(range(4)):
        raise ValueError('missing verified route sectors')
    for tick,index in events:
        when[index]=tick
    middle=np.cumsum(ticks)-.5*np.asarray(ticks)
    width=(np.roll(when,-1)-when)%clock
    out=np.full(len(ticks),-1)
    for i in range(4):
        out[(middle-when[i])%clock<width[i]]=i
    if np.any(out<0):raise ValueError('undefined hold sector')
    return out


def _fixture(q,ticks,old,road):
    return make_fixture(ticks,q[:,21:],cycle(q,road.winding),winding=old.winding,
                        map_sha256=old.map_sha256,route_sha256=old.route_sha256,
                        model_sha256=old.model_sha256)


def _prove(witness,plant,authority,road,poll,remaining,emit,*,workers=None,wall_guide_by_hold=None):
    try:
        return witness,plant.prove(witness,authority,poll=poll)
    except (ValueError,RuntimeError) as err:
        emit('candidate_refusal',dict(target_ms=sum(witness.ticks),reason=str(err)))
        if isinstance(err,ValueError) and str(err)=='recursive seam' and remaining()>=5.:
            return rescue_recursive_seam(plant,authority,road,witness,poll,emit,seconds=remaining())
        if (isinstance(err,ValueError) and str(err)=='literal 50 mm proof required'
                and workers is not None and remaining()>4.):
            try:
                return refine_literal_wall(plant,authority,road,witness,poll,remaining,emit,
                                           workers=workers,wall_guide_by_hold=wall_guide_by_hold)
            except (ValueError,RuntimeError) as failure:
                emit('candidate_refusal',dict(target_ms=sum(witness.ticks),reason=str(failure)))
        return None


def regional_guide(ticks, proof, sector, gain_mm):
    """Ask the solver to improve lower-tail clearance in one signed sector."""
    indices=hold_sectors(ticks,proof['gate_events'])
    soft=np.full(len(ticks),.05)
    if not 0<=sector<4 or not np.isfinite(gain_mm) or gain_mm<=0:
        raise ValueError('invalid regional margin request')
    floor=proof['clearance_profile']['sectors'][sector]['p10_mm']
    soft[indices==sector]=.05+.001*(floor+gain_mm)
    return soft


def tail_margin_guide(ticks, proof, gain_mm):
    """Ask the locally tight parts of the two weakest sectors for more room.

    Derive each request from its own verified window, not a sector-wide
    floor. The request is soft; independent replay decides validity.
    """
    starts=np.r_[0,np.cumsum(ticks)]
    extra=np.asarray(proof['clearance_extra_mm'],dtype=float)
    if (extra.shape!=(int(starts[-1])+1,) or not np.isfinite(extra).all()
            or np.any(extra<0.) or not np.isfinite(gain_mm) or gain_mm<=0.):
        raise ValueError('invalid verified margin profile')
    selected=hold_sectors(ticks,proof['gate_events'])
    profile=proof['clearance_profile']['sectors']
    if len(profile)!=4 or not np.all(np.isfinite([p['p10_mm'] for p in profile])):
        raise ValueError('invalid verified sector margin')
    own=np.array([np.quantile(extra[lo:hi+1],.2) for lo,hi in zip(starts[:-1],starts[1:])])
    guide=np.full(len(ticks),.05)
    for sector in sorted(range(4),key=lambda i:profile[i]['p10_mm'])[:2]:
        distance=own-profile[sector]['p10_mm']
        gain=gain_mm*np.exp(-np.maximum(distance,0.)/2.5)
        active=(selected==sector)&(distance<=7.)
        guide[active]=.05+.001*(own[active]+gain[active])
    return guide


def restored_attempts(log_path, identity, clock, signed_pairs=None):
    """Reuse completed probes for this independently re-proved resume seed.

    The log is only a scheduling hint: no proof, margin or route claim is read
    from it. Censored work remains eligible when the user gives it more time.
    """
    clocks=set()
    margins=set()
    if log_path is None:return clocks,margins
    try:
        with log_path.open(encoding='utf-8',errors='replace') as stream:
            for line in stream:
                try:record=json.loads(line)
                except (ValueError,TypeError):continue
                if not isinstance(record,dict) or record.get('parent')!=identity:continue
                # A proved child is not loaded by this helper. Do not mask
                # rediscovery if the operator deliberately resumes its parent.
                if record.get('outcome')!='resolved':continue
                fp=record.get('fingerprint')
                if (record.get('event')=='speed_retry' and record.get('target_ms')==clock-1
                        and isinstance(fp,str) and len(fp)==64 and all(c in '0123456789abcdef' for c in fp)):
                    clocks.add(fp)
                    pair=record.get('signed_sectors')
                    if (signed_pairs is not None and isinstance(pair,list) and len(pair)==2
                            and all(type(i) is int and 0<=i<4 for i in pair) and pair[0]!=pair[1]):
                        signed_pairs.add(tuple(pair))
                gain=record.get('goal_gain_mm');family=record.get('family');sector=record.get('sector')
                if (record.get('event')=='margin_retry' and record.get('lap_ms')==clock
                        and family in ('rigid','floor','regional','regional-tail') and
                        (sector is None or type(sector) is int and 0<=sector<4) and
                        type(gain) in (float,int) and gain in (0.,.2,.5,1.5,2.8,2.1)):
                    margins.add((identity,family,sector,float(gain)))
    except OSError:
        pass
    return clocks,margins


def search_floor(reference, verified, seed_row, ordinary_clock, ordinary_paid, censored,
                 plant, authority, road, poll, remaining, emit, store_margin, store_speed,
                 workers, *, store_distributed=None, previous_log=None, pending_dir=None):
    """Explore a portfolio after a one-tick stall, not one pass per policy.

    Only independent proof can update the portfolio. A duplicate clock is
    ignored for the same parent but not for physically different geometries.
    A budget censor is distinguished from exhausting the available candidates.
    """
    fastest_ms=sum(reference.ticks)
    target=fastest_ms-1
    root=(reference,verified)
    safest=root
    regional=[root]*4
    parents={seed_row:root}
    wide_pairs={seed_row:set()}
    prior_clocks,seen_margin=restored_attempts(previous_log,seed_row,fastest_ms,wide_pairs[seed_row])
    if ordinary_clock is not None:prior_clocks.add(ordinary_clock)
    seen_speed={seed_row:prior_clocks}
    drained=set()
    raw=None
    def archive(candidate,sector):
        nonlocal safest
        w,p=candidate
        ident=trace_identity(p)
        if p['extra_mm']>safest[1]['extra_mm']+.10:
            store_margin(w,p)
            safest=(w,p)
            parents[ident]=(w,p)
        promoted=[]
        for i,incumbent in enumerate(regional):
            v=p['clearance_profile']['sectors'][i]['p10_mm']
            top=incumbent[1]['clearance_profile']['sectors'][i]['p10_mm']
            if v>top+.10:
                regional[i]=(w,p)
                promoted.append(i)
        if promoted:
            parents[ident]=(w,p)
            if store_distributed is not None:store_distributed(w,p,promoted)
        return bool(promoted or safest[0] is w)

    def geometry(key,draft=None):
        ident,family,sector,gain=key
        seen_margin.add(key)
        started=time.monotonic()
        old,p=parents[ident]
        outcome='resolved'
        candidate=None
        progress=MarginProgress(emit,poll,dict(family=family,parent=ident,lap_ms=fastest_ms,
                                               sector=sector,goal_gain_mm=gain))
        attempt_poll=progress.poll
        if family=='rigid':
            proposal=rigid_margin_candidate(old,p,road.footprint,road.gates,attempt_poll,
                                             time_left=lambda:remaining()-1.6)
            if proposal is not None:
                progress.stage='proof'
                candidate=_prove(proposal,plant,authority,road,attempt_poll,remaining,emit)
        else:
            q=np.column_stack((old.knots[:-1],old.commands)) if draft is None else draft
            kernel=LiteralPrefixKernel(plant.library,old.ticks,workers=workers)
            pending=None
            if pending_dir is not None:
                pending=margin_draft_spec(plant.digest,authority.map_digest,authority.route.sha256,
                                          trace_identity(p),old.ticks,family,sector,gain)
            if draft is not None:
                emit('margin_pending_resume',dict(parent=ident,family=family,sector=sector,
                                                 goal_gain_mm=gain,lap_ms=fastest_ms))
            if family=='regional-tail':
                if gain==2.1 and draft is None:
                    q=condition(q,old.ticks,kernel.raw,attempt_poll)
                options=dict(wall_guide_by_hold=tail_margin_guide(old.ticks,p,gain))
            elif sector is not None:
                options=dict(wall_guide_by_hold=regional_guide(old.ticks,p,sector,gain))
            else:
                options=dict(clearance_goal=.05+.001*(p['extra_mm']+gain))
            accepted=None
            def remember(z):
                nonlocal accepted
                accepted=z.copy()
            def persist(z):
                if z is None or pending is None:return
                key,name=pending
                try:
                    pending_dir.mkdir(mode=0o700,parents=False,exist_ok=True)
                    save_draft(pending_dir/name,key,z,old.ticks)
                    emit('margin_pending_saved',dict(parent=ident,family=family,sector=sector,
                              goal_gain_mm=gain,lap_ms=fastest_ms,file=name))
                except (ValueError,OSError) as err:
                    emit('pending_refusal',dict(parent=ident,family=family,reason=str(err)))
            if pending is not None:options['remember']=remember
            try:
                progress.stage='projection'
                q,info=projection(q,kernel,road,attempt_poll,lambda:remaining()<=2.,
                                  observe=progress.observe,**options)
                if info['last_defect']<=TOL and remaining()>0.:
                    progress.stage='proof'
                    candidate=_prove(_fixture(q,old.ticks,old,road),plant,authority,road,attempt_poll,remaining,emit,
                                     workers=workers if family=='regional-tail' else None,
                                     wall_guide_by_hold=options.get('wall_guide_by_hold'))
            except TimeoutError:
                persist(accepted)
                raise
            if info['solver']=='proof reserve':
                outcome='censored'
                if candidate is None:persist(q)
        if candidate is not None:
            if tuple(candidate[0].ticks)!=tuple(reference.ticks):
                raise ValueError('margin candidate changed the literal clock')
            if archive(candidate,sector):outcome='proved'
        emit('margin_retry',dict(outcome=outcome,seconds=time.monotonic()-started,
                                 family=family,parent=ident,lap_ms=fastest_ms,
                                 sector=sector,goal_gain_mm=gain,
                                 extra_mm=safest[1]['extra_mm']))
        return outcome

    def speed(parent,family,draft=None):
        nonlocal raw
        started=time.monotonic()
        old,p=parents[parent]
        q=np.column_stack((old.knots[:-1],old.commands))
        if raw is None:raw=ca.external('sdu_command_prefix',str(plant.library))
        excluded=seen_speed.setdefault(parent,set())
        if draft is not None:
            shaped,N,fp=draft
            changed=np.asarray(N)-np.asarray(old.ticks)
            ids=np.flatnonzero(changed)
            desired={'wide-transfer-2':[-3,2],'sector-transfer':[-2,1],
                     'wide-transfer-3':[-4,3],'single-hold':[-1]}[family]
            if sorted(map(int,changed[ids]))!=desired:
                raise ValueError('pending draft does not match timing family')
            ranked=sorted(ids,key=lambda i:changed[i])
            meta=dict(fingerprint=fp,resumed=True,holds=list(map(int,ranked)),
                      changes_ms=[int(changed[i]) for i in ranked])
            if len(ids)>1:
                sector=hold_sectors(old.ticks,p['gate_events'])
                pair=[int(sector[i]) for i in ranked]
                if pair[0]==pair[1]:raise ValueError('pending draft does not cross two sectors')
                if family.startswith('wide-'):meta['signed_sectors']=pair
            proposal=shaped,N,meta
        elif family=='sector-transfer':
            proposal=alternative_transfer(q,old.ticks,hold_sectors(old.ticks,p['gate_events']),raw,excluded,poll)
        elif family in ('wide-transfer-2','wide-transfer-3'):
            proposal=wider_transfer(q,old.ticks,hold_sectors(old.ticks,p['gate_events']),raw,excluded,poll,
                                    give=2 if family=='wide-transfer-2' else 3,
                                    used_pairs=wide_pairs.setdefault(parent,set()))
        else:
            proposal=alternative_one_tick(q,old.ticks,raw,excluded,poll)
        if proposal is None:
            drained.add((parent,family))
            return None
        z,N,meta=proposal
        if sum(N)!=target:raise ValueError('speed proposal changed the target clock')
        excluded.add(meta['fingerprint'])
        if 'signed_sectors' in meta:wide_pairs[parent].add(tuple(meta['signed_sectors']))
        kernel=LiteralPrefixKernel(plant.library,N,workers=workers)
        identity=None;draft_name=None
        if pending_dir is not None:
            identity=CandidateID(plant.digest,authority.map_digest,authority.route.sha256,
                                 trace_identity(p),meta['fingerprint'],target,'literal-native-phase-v2/'+family)
            draft_name=f"speed-{identity.parent[:16]}-{identity.fingerprint}.pending.npz"
        if draft is None:z=condition(z,N,kernel.raw,poll)
        else:emit('pending_resume',dict(target_ms=target,parent=parent,family=family,**meta))
        trial=None
        last_probe_defect=float('inf')
        last_probe=None
        early_probed=False
        def try_joint(z,defect,*,progress):
            nonlocal trial,last_probe_defect,last_probe,early_probed
            if not (TOL<defect<=12.*TOL and remaining()>7.):return False
            early=progress and 8.*TOL<defect<=12.*TOL
            if early:
                if early_probed:return False
                early_probed=True
            else:
                if defect>8.*TOL:return False
                if progress and defect>.5*last_probe_defect:return False
                if not progress and last_probe is not None and np.array_equal(last_probe,z):return False
                last_probe_defect=defect
                last_probe=z.copy()
            # Try one promising cyclic origin in the wider numeric band,
            # without changing projection or suppressing later usual probes.
            extra=dict(early=True) if early else {}
            emit('speed_joint_probe',dict(target_ms=target,parent=parent,family=family,
                                          defect=defect,progress=progress,**extra,**meta))
            try:
                opts=dict(max_origins=1) if early else {}
                trial=rescue_joint_seam(plant,authority,road,_fixture(z,N,old,road),poll,remaining,emit,**opts)
            except (ValueError,RuntimeError) as err:
                emit('candidate_refusal',dict(target_ms=target,parent=parent,family=family,reason=str(err)))
            if trial is not None:
                meta['repaired_joint_seam']=True
                if early:meta['early_joint_seam']=True
            return trial is not None

        # Use the checkpoint only on the new wider speed candidates.
        options=dict(try_qualify=lambda z,err:try_joint(z,err,progress=True)) if 'signed_sectors' in meta else {}
        last_accepted=None
        def remember(q):
            nonlocal last_accepted
            last_accepted=q.copy()
        def persist(q):
            if q is None or draft_name is None:return
            try:
                pending_dir.mkdir(mode=0o700,parents=False,exist_ok=True)
                save_draft(pending_dir/draft_name,identity,q,N)
                emit('pending_saved',dict(target_ms=target,parent=parent,family=family,file=draft_name))
            except (ValueError,OSError) as err:
                emit('pending_refusal',dict(target_ms=target,parent=parent,family=family,reason=str(err)))
        if draft_name is not None:options['remember']=remember
        try:
            z,info=projection(z,kernel,road,poll,lambda:remaining()<=2.,**options)
        except TimeoutError:
            persist(last_accepted)
            raise
        try:
            outcome='censored' if info['solver']=='proof reserve' else 'resolved'
            if trial is None and info['last_defect']<=TOL and remaining()>0.:
                trial=_prove(_fixture(z,N,old,road),plant,authority,road,poll,remaining,emit)
            if trial is None and info['solver']=='bounded local stall':
                try_joint(z,info['last_defect'],progress=False)
            if trial is not None:
                if sum(trial[0].ticks)!=target:raise ValueError('speed proof changed the target clock')
                store_speed(*trial);outcome='proved'
        except TimeoutError:
            persist(z)
            raise
        if outcome=='censored':persist(z)
        emit('speed_retry',dict(target_ms=target,parent=parent,family=family,
             outcome=outcome,seconds=time.monotonic()-started,defect=info['last_defect'],**meta))
        return trial

    emit('phase',dict(phase='portfolio',reason='direct speed attempt ended',lap_ms=fastest_ms,
                      speed_attempt_seconds=ordinary_paid,speed_attempt_censored=censored))
    speed_cursor=margin_cursor=family_cursor=0
    speed_turns={}
    stop='tested portfolio exhausted'
    for_turn=0
    try:
        # A paid, validated warm restart gets a turn before fresh families,
        # even if its fingerprint would no longer win normal shortlist rank.
        if pending_dir is not None and previous_log is not None:
            for _,family,z,N,fp in matching_speed_drafts(previous_log.parent/'pending',
                    model=plant.digest,map_sha=authority.map_digest,route=authority.route.sha256,
                    parent=trace_identity(verified),target_ms=target):
                if remaining()<=2.:break
                if fp in seen_speed[seed_row]:continue
                try:trial=speed(seed_row,family,draft=(z,N,fp))
                except (ValueError,RuntimeError) as err:
                    emit('pending_refusal',dict(target_ms=target,parent=seed_row,family=family,reason=str(err)))
                    continue
                if trial is not None:return trial,None
        if pending_dir is not None and previous_log is not None:
            for family,sector,gain,z in matching_margin_drafts(previous_log.parent/'pending',
                    model=plant.digest,map_sha=authority.map_digest,route=authority.route.sha256,
                    parent=trace_identity(verified),ticks=reference.ticks):
                if remaining()<=2.:break
                key=(seed_row,family,sector,gain)
                if key in seen_margin:continue
                try:geometry(key,draft=z)
                except (ValueError,RuntimeError) as err:
                    emit('pending_refusal',dict(lap_ms=fastest_ms,parent=seed_row,family=family,reason=str(err)))
        def all_margin():
            nonlocal margin_cursor,family_cursor
            # Recompute after each proof so the best regional parents get a
            # turn. Rotate the first inspected region rather than privileging
            # the global minimum. No duplicate (parent, family, sector, goal).
            priority=sorted(range(4),key=lambda i:
                regional[i][1]['clearance_profile']['sectors'][i]['p10_mm'])
            k=margin_cursor%4
            order=priority[k:]+priority[:k]
            groups=[
                [('rigid',root,None,(0.,))],
                [('floor',safest,None,(.5,1.5,.2))],
                [('regional',regional[i],i,(.5,1.5,.2)) for i in order],
                [('regional-tail',pair,None,(2.8,2.1)) for pair in [root,safest,*regional]
                 if 'clearance_extra_mm' in pair[1]],
            ]
            root_identity=trace_identity(verified)
            for offset in range(len(groups)):
                slot=(family_cursor+offset)%len(groups)
                for family,pair,sector,gains in groups[slot]:
                    ident=trace_identity(pair[1])
                    if ident==root_identity:ident=seed_row
                    parents[ident]=pair
                    for gain in gains:
                        key=(ident,family,sector,gain)
                        if key not in seen_margin:
                            family_cursor=(slot+1)%len(groups)
                            if sector is not None:margin_cursor=priority.index(sector)+1
                            return key
            return None
        while remaining()>2.:
            moved=False
            key=all_margin()
            if key is not None:
                moved=True
                try:
                    if geometry(key)=='censored' and remaining()<=2.:
                        stop='outer budget censored margin attempt';break
                except (ValueError,RuntimeError) as err:
                    emit('candidate_refusal',dict(target_ms=fastest_ms,family=key[1],reason=str(err)))
            choices=[]
            for pair in [root,safest,*regional]:
                ident=trace_identity(pair[1])
                if ident==trace_identity(verified):ident=seed_row
                parents[ident]=pair
                if ident not in choices:choices.append(ident)
            families=('wide-transfer-2','sector-transfer','wide-transfer-3','single-hold')
            for offset in range(len(families)):
                slot=(speed_cursor+offset)%len(families)
                family=families[slot]
                eligible=[p for p in choices if (p,family) not in drained]
                if not eligible:continue
                parent=min(eligible,key=lambda p:speed_turns.get((p,family),-1))
                speed_cursor=(slot+1)%len(families)
                speed_turns[parent,family]=for_turn
                moved=True
                before=len(seen_speed.get(parent,()))
                try:trial=speed(parent,family)
                except (ValueError,RuntimeError) as err:
                    # A refused candidate consumes only its fingerprint. If
                    # the provider failed before generating one, retire it.
                    if len(seen_speed.get(parent,()))==before:drained.add((parent,family))
                    trial=None
                    emit('candidate_refusal',dict(target_ms=target,parent=parent,family=family,reason=str(err)))
                if trial is not None:return trial,safest if safest is not root else None
                break
            if not moved:break
            for_turn+=1
        else:stop='search budget reserve'
    except TimeoutError:
        stop='search budget exhausted during portfolio'
    emit('margin_stop',dict(reason=stop,lap_ms=fastest_ms,portfolio_turns=for_turn))
    return None,safest if safest is not root else None
