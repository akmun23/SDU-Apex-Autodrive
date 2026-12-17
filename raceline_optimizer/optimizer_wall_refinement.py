"""Refine optimizer wall samples using independently replayed near-floor ticks."""
import numpy as np
from scipy import sparse
from optimizer_periodic_replay import audit,TOL,SCALES
from optimizer_literal_kernel import LiteralPrefixKernel
from optimizer_variable_witness import make_fixture
from optimizer_geos_footprint import PoseDomainError
from optimizer_variable_shooting import (UNIT, cycle, residual, clearance, residual_vector,
                                          operator, wall_rows, correction, lo, hi)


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
