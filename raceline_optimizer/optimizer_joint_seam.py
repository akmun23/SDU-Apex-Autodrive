"""Repair recursive closure and missed wall constraints together.

The authoritative native proof still checks the exact literal tape. The
directional wall rows here only propose corrections.
"""
import math
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
from optimizer_exact_seam import propagate, seam, adjust, variables
from optimizer_periodic_replay import TOL
from optimizer_route_contract import check_crossings
from optimizer_variable_witness import make_fixture


def _rotate_candidate(q,ticks,index,winding):
    n=len(ticks)
    if not 0<=index<n or q.shape!=(n,23):
        raise ValueError('invalid cyclic waypoint rotation')
    rotated=np.roll(q,-index,axis=0).copy()
    if index:rotated[n-index:,2]+=math.tau*winding
    return rotated,tuple(int(x) for x in np.roll(ticks,-index))


def _priority_ticks(clearance):
    selected=[]
    for tick in np.argsort(clearance,kind='stable'):
        if clearance[tick]>.053 and selected:break
        if any(abs(tick-i)<6 for i in selected):continue
        selected.append(int(tick))
        if len(selected)>=45:break
    return selected


def _cost(e,c):
    slack=max(0.,(.0501-float(np.min(c)))/.05)
    return float(np.sum(e**2)+1.4*slack**2)


def _search(plant,authority,road,witness,z,N,poll,remaining,emit):
    x=z[0,:21].copy(); u=z[:,21:].copy()
    # Planar frame placement can recover wall slack without changing pace.
    slots=[(0,0,.03),(0,1,.03),(0,2,.014)]+variables(z)
    eye=np.eye(len(slots))
    def once(x,u):
        end,trace=propagate(plant,x,u,N,True,poll)
        return seam(end,x,witness.winding),trace
    def output(e,trace,C):
        if float(np.max(np.abs(e)))>TOL or float(np.min(C))<=.050+1.e-9:
            return None
        check_crossings(trace[:,:2],authority.route.gates)
        q=trace[np.r_[0,np.cumsum(N)]].copy()
        q[-1]=q[0]
        q[-1,2]+=math.tau*witness.winding
        v=make_fixture(N,u,q,winding=witness.winding,map_sha256=witness.map_sha256,
                       route_sha256=witness.route_sha256,model_sha256=witness.model_sha256)
        return v,plant.prove(v,authority,poll=poll)
    while remaining()>5.:
        poll()
        e,tr=once(x,u);C=road.footprint(tr[:,:2],tr[:,2])
        result=output(e,tr,C)
        if result is not None:return result
        ids=_priority_ticks(C)
        known=C[ids]
        dstate=np.zeros((len(e),len(slots)))
        dwall=np.zeros((len(ids),len(slots)))
        for j in range(len(slots)):
            if remaining()<=4.:return None
            for h in (2.e-6,-2.e-6):
                xx,uu=adjust(x,u,slots,eye[j]*h)
                try:ee,tt=once(xx,uu)
                except (ValueError,RuntimeError):continue
                cc=road.footprint(tt[ids,:2],tt[ids,2])
                dstate[:,j]=(ee-e)/h
                dwall[:,j]=(cc-known)/h
                break
        success=False
        for radius in (.008,.003,.001,.0004):
            bound=Bounds(np.r_[np.full(len(slots),-radius),0.],np.r_[np.full(len(slots),radius),1.])
            con=LinearConstraint(np.c_[dwall/.05,np.ones(len(ids))],(.05012-known)/.05,np.inf)
            def value(v):
                q=e+dstate@v[:-1]
                return float(q@q+1.4*v[-1]**2+1.e-5*(v[:-1]@v[:-1]))
            def tangent(v):
                return np.r_[2*dstate.T@(e+dstate@v[:-1])+2.e-5*v[:-1],2.8*v[-1]]
            result=minimize(value,np.r_[np.zeros(len(slots)),max(0.,(.05012-min(known))/.05)],
                jac=tangent,bounds=bound,constraints=[con],method='SLSQP',
                options=dict(maxiter=70,ftol=2.e-13))
            if not np.isfinite(result.x).all():continue
            base=_cost(e,C)
            for frac in (1.,.5,.25,.125):
                if remaining()<=4.:return None
                xx,uu=adjust(x,u,slots,result.x[:-1]*frac)
                try:ee,tt=once(xx,uu)
                except (RuntimeError,ValueError):continue
                cc=road.footprint(tt[:,:2],tt[:,2])
                if _cost(ee,cc)<base*(1.-1.e-5):
                    x,u=xx,uu
                    emit('joint_seam_progress',dict(lap_ms=sum(N),defect=float(np.max(np.abs(ee))),
                           extra_mm=(float(min(cc))-.05)*1000.))
                    success=True
                    break
            if success:break
        if not success:break
    return None


def rescue_joint_seam(plant,authority,road,witness,poll,remaining,emit,*,max_origins=3):
    """Try independent cyclic origins without changing hold lengths or rules."""
    if type(max_origins) is not int or not 1<=max_origins<=3:
        raise ValueError('invalid cyclic-origin scope')
    if remaining()<=7.:return None
    if (witness.model_sha256!=plant.digest or witness.map_sha256!=authority.map_digest
            or witness.route_sha256!=authority.route.sha256
            or witness.winding!=authority.route.winding):return None
    q=np.c_[witness.knots[:-1],witness.commands]
    ticks=witness.ticks
    bank=[]
    for index in np.linspace(0,len(q),min(16,len(q)),endpoint=False,dtype=int):
        if remaining()<=6.:break
        z,N=_rotate_candidate(q,ticks,int(index),witness.winding)
        try:
            last,tr=propagate(plant,z[0,:21],z[:,21:],N,True,poll)
            check_crossings(tr[:,:2],authority.route.gates)
            C=road.footprint(tr[:,:2],tr[:,2])
            err=seam(last,z[0,:21],witness.winding)
            # Favor feasible wall side and closable endpoint, but never reject
            # any stored verified parent or declare a route impossible.
            bank.append((max(0.,(.0501-float(min(C)))*4)+float(np.max(np.abs(err))),int(index),z,N))
        except (ValueError,RuntimeError):
            continue
    for _,index,z,N in sorted(bank,key=lambda x:(x[0],x[1]))[:max_origins]:
        if remaining()<=6.:return None
        emit('joint_seam_rebase',dict(lap_ms=sum(N),pivot=index))
        try:
            attempt=_search(plant,authority,road,witness,z,N,poll,remaining,emit)
            if attempt is not None:return attempt
        except (ValueError,RuntimeError) as err:
            emit('joint_seam_refusal',dict(lap_ms=sum(N),reason=str(err)))
    return None
