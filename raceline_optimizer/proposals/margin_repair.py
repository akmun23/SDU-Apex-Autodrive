"""Raise the wall clearance of a fixed-clock candidate: rigid-body pose shifts, then dense replayed-tick probes.

The authoritative native proof still checks every proposal.
"""
import itertools
import math

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from raceline_optimizer.search.shooting import (LiteralPrefixKernel, UNIT, clearance, correction, cycle, hi, lo,
                                                operator, residual, residual_vector, wall_rows)
from raceline_optimizer.track.authority import check_crossings
from raceline_optimizer.track.footprint import PoseDomainError
from raceline_optimizer.verify.replay import SCALES, TOL, audit, make_fixture


def _transform(x,v,pivot):
    cos,sin=math.cos(v[2]),math.sin(v[2])
    z=x.copy()
    z[:,:2]=pivot+(x[:,:2]-pivot)@np.array([[cos,sin],[-sin,cos]])+v[:2]
    z[:,2]+=v[2]
    return z


def _refine_pose(trace, wall, gates, pivot, center, clear, poll, time_left):
    """Refine the coarse shortlist on the worst full-replay wall poses."""
    def distances(v, poses):
        shifted=_transform(poses,v,pivot)
        return wall(shifted[:,:2],shifted[:,2])

    # A local pose step can balance opposite walls between grid samples.
    # Only use the LP to propose; every accepted pose is scored intact.
    for _ in range(8):
        poll()
        if time_left()<=.05:
            break
        worst=float(np.min(clear))
        active=clear<=worst+.001
        poses=trace[active]
        step=np.eye(3)*1.e-6
        grad=np.array([(distances(center+h,poses)-distances(center-h,poses))/2.e-6
                       for h in step]).T
        if not np.isfinite(grad).all():
            break
        found=False
        for radius in (.0004,.0001,.000025):
            poll()
            remaining=time_left()
            if remaining<=.05:
                break
            fit=linprog((0.,0.,0.,-1.),A_ub=np.c_[-grad,np.ones(len(poses))],
                b_ub=clear[active]-worst,bounds=((-radius,radius),(-radius,radius),
                (-radius/4,radius/4),(None,None)),method='highs',
                options={'time_limit':remaining})
            poll()
            if time_left()<=.05:
                break
            if not fit.success or not np.isfinite(fit.x).all() or fit.x[-1]<=1.e-8:
                continue
            v=center+fit.x[:3]
            if np.linalg.norm(v[:2])>.036 or abs(v[2])>.008:
                continue
            shifted=_transform(trace,v,pivot)
            trial=wall(shifted[:,:2],shifted[:,2])
            if float(np.min(trial))<=worst+1.e-8:
                continue
            try:
                check_crossings(shifted[:,:2],gates)
            except ValueError:
                continue
            center,clear=v,trial
            found=True
            break
        if not found:
            break
    return center,float(np.min(clear))


def rigid_margin_candidate(reference, proof, wall, gates, poll, *, time_left):
    """Propose one improved same-time witness, or return None.

    Rigid pose changes leave the command tape and knot clock untouched. The
    shortlist is heuristic; final acceptance must replay all 1 ms native
    states independently under the original route and clearance requirements.
    """
    trace=np.asarray(proof['trace'],dtype=float)
    if trace.shape!=(1+sum(reference.ticks),21) or not np.isfinite(trace).all():
        raise ValueError('invalid native reference trajectory')
    chart=np.asarray(reference.knots,dtype=float)
    baseline=wall(trace[:,:2],trace[:,2])
    center=np.zeros(3);best=float(np.min(baseline));prior=best;clear=baseline
    pivot=trace[:,:2].mean(axis=0)
    # Include the weakest sampled regions and the full baseline's global phase.
    sample=np.unique(np.r_[np.argsort(baseline)[:180],np.arange(0,len(trace),16)])
    thin=trace[sample]
    visited=set()
    for metres,radians in ((.012,.003),(.006,.0015),(.003,.00075),(.0015,.000375),(.00075,.0001875)):
        poll()
        if time_left()<=.05:
            break
        candidates=[]
        for a,b,c in itertools.product((-1,0,1),repeat=3):
            poll()
            if time_left()<=.05:
                break
            off=center+np.array((a*metres,b*metres,c*radians))
            key=tuple(np.round(off,12))
            if key in visited or np.linalg.norm(off[:2])>.036 or abs(off[2])>.008:
                continue
            visited.add(key)
            small=_transform(thin,off,pivot)
            candidates.append((float(np.min(wall(small[:,:2],small[:,2]))),key,off))
        for _,_,off in sorted(candidates,key=lambda x:(-x[0],x[1]))[:8]:
            poll()
            if time_left()<=.05:
                break
            shifted=_transform(trace,off,pivot)
            try:
                check_crossings(shifted[:,:2],gates)
            except ValueError:
                continue
            trial=wall(shifted[:,:2],shifted[:,2])
            exact=float(np.min(trial))
            if exact>best+1.e-10:
                center,best,clear=off,exact,trial
    center,best=_refine_pose(trace,wall,gates,pivot,center,clear,poll,time_left)
    if best-prior<.0001:
        return None
    moved=_transform(chart,center,pivot)
    return make_fixture(reference.ticks,reference.commands,moved,winding=reference.winding,
                        map_sha256=reference.map_sha256,route_sha256=reference.route_sha256,
                        model_sha256=reference.model_sha256)


def add_wall_probes(probes, ticks, clearance_m, *, target_m=.05075):
    """Keep distinct high-value samples without weakening the physical floor."""
    c=np.asarray(clearance_m,dtype=float)
    ends=np.r_[0,np.cumsum(ticks)]
    if c.shape!=(ends[-1]+1,) or not np.isfinite(c).all():
        raise ValueError('invalid dense wall trace')
    selected=[]
    for t in np.argsort(c,kind='stable'):
        if c[t]>=target_m-.00005:break
        # The unreset endpoint can differ slightly from tick zero within
        # replay tolerances. Retain the last full-hold endpoint if needed.
        row=min(len(ticks)-1,int(np.searchsorted(ends,t,side='right')-1))
        key=(row,int(t-ends[row]))
        if key in probes or any(abs(t-old)<=1 for old in selected):continue
        probes[key]=target_m
        selected.append(int(t))
        if len(selected)>=25:break
    return selected


def refine_literal_wall(plant, authority, road, witness, poll, remaining, emit,
                        *, workers, wall_guide_by_hold):
    """Repair a failed wall proof by restoring omitted 1 ms trajectory samples.

    This only proposes a new candidate at the original literal time. A passed
    exact independent proof is required before anything is returned.
    """
    N=witness.ticks
    if remaining()<=4.:return None
    K=LiteralPrefixKernel(plant.library,N,workers=workers)
    q=np.c_[witness.knots[:-1],witness.commands]
    default=.051
    if wall_guide_by_hold is None:
        guide=np.full(5*len(N),default)
    else:
        guide=np.repeat(np.asarray(wall_guide_by_hold,dtype=float),5)
        if (guide.shape!=(5*len(N),) or not np.isfinite(guide).all()
                or np.any(guide<.05)):raise ValueError('invalid wall repair guide')
    probes={}

    def value(q):
        y=K.run(q);e=residual(q,y,road.winding);C=clearance(road,y)
        f=residual_vector(e,C,guide)
        P=np.empty((len(probes),3))
        for k,(i,d) in enumerate(probes):
            P[k]=q[i,:3] if d==0 else np.asarray(K.raw([*q[i],d*.001])).ravel()[:3]
        c=np.asarray(road.footprint(P[:,:2],P[:,2])).reshape(-1)
        aim=np.asarray(list(probes.values()))
        act=np.flatnonzero(c<aim)
        return y,e,C,np.r_[f,(c[act]-aim[act])/.01],P,act

    def rows(q,y,C,P,active):
        D=K.tangent(q,y);A=operator(D)
        B=wall_rows(D,y,C,road,guide)
        nd=np.asarray(list(probes),dtype=int).reshape(-1,2)[active]
        J=K.raw.jacobian();R=[]
        if len(nd):
            X=P[active]
            G=np.stack([(road.footprint((X+h)[:,:2],(X+h)[:,2])-road.footprint((X-h)[:,:2],(X-h)[:,2]))/2.e-5
                       for h in np.eye(3)*1.e-5],axis=1)
            for (i,d),gradient in zip(nd,G,strict=True):
                if d==0:
                    row=np.zeros(23);row[:3]=gradient
                else:
                    z=np.r_[q[i],d*.001]
                    row=gradient@np.asarray(J(z,K.raw(z)))[:3,:23]
                R.append(row*UNIT/.01)
            X=sparse.csr_matrix((np.asarray(R).ravel(),
                 (np.repeat(np.arange(len(nd)),23),(23*nd[:,0,None]+np.arange(23)[None,:]).ravel())),
                  shape=(len(nd),23*len(q)))
        else:X=sparse.csr_matrix((0,23*len(q)))
        return sparse.vstack((A,X) if B is None else (A,B,X),format='csr')

    while remaining()>4.:
        poll()
        t=np.asarray(audit(cycle(q,road.winding),q[:,21:],N,road.winding,plant._spawn,poll=poll))
        c=road.footprint(t[:,:2],t[:,2])
        worst=float(np.min(c))
        if worst>.050+1.e-9:
            fixed=make_fixture(N,q[:,21:],cycle(q,road.winding),winding=witness.winding,
                               map_sha256=witness.map_sha256,route_sha256=witness.route_sha256,
                               model_sha256=witness.model_sha256)
            return fixed,plant.prove(fixed,authority,poll=poll)
        added=add_wall_probes(probes,N,c)
        emit('dense_wall_refinement',dict(lap_ms=sum(N),shortfall_mm=(.05-worst)*1000,
                                          added=len(added),total=len(probes)))
        if not added:return None
        while remaining()>4.:
            poll()
            y,e,C,f,P,active=value(q)
            if np.max(abs(e)/SCALES)<1.e-10 and not len(active):break
            A=rows(q,y,C,P,active)
            cost=float(f@f);success=False
            for damping in (1.e-7,1.e-4,.01):
                step=correction(A,f,damping,q,poll)
                for k in range(8):
                    poll()
                    v=np.clip(q+step/(2**k),lo,hi)
                    try:r=value(v)[3]
                    except (PoseDomainError,ValueError,RuntimeError):continue
                    if float(r@r)<cost*(1.-1.e-5/2**k):
                        q=v;success=True;break
                if success:break
            if not success:break
        if remaining()<=4. or np.max(abs(value(q)[1])/SCALES)>TOL:return None
    return None
