"""Rescue a near-closed or wall-failing candidate by correcting its seam.

The unchanged independent verifier is authoritative. These helpers may
propose a different command tape but they may not admit an unproved lap.
"""
import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from raceline_optimizer.track.authority import check_crossings
from raceline_optimizer.verify.replay import SCALES, STEER_MAX, TOL, command, make_fixture, state


scales=np.asarray(SCALES)

def propagate(plant,x,u,N,full,poll):
    x=state(x)
    step=plant._spawn(x)
    trace=[x] if full else None
    for j,(row,n) in enumerate(zip(u,N,strict=True)):
        if j%16==0:poll()
        row=command(row)
        for _ in range(n):
            sm=step(row)
            if sm.suspension_initialized!=1 or sm.sticky!=(0.,)*8:
                raise ValueError('history channel changed')
            if full:trace.append(sm.x)
    return (np.asarray(sm.x),np.asarray(trace) if full else None)

def seam(end,start,winding):
    rel=end-start
    rel[2]-=math.tau*winding
    return rel/scales

def maxerr(e):return float(np.max(np.abs(e)))

def variables(q):
    n=len(q)
    # Condition initial physical states but leave planar frame and heading fixed.
    xx=[(0,j,scales[j]) for j in range(3,21)]
    # Select separated controls with both headroom and meaningful steering.
    uu=[]
    for group in np.array_split(np.arange(n),min(16,n)):
        for j,lo,hi in ((21,-STEER_MAX,STEER_MAX),(22,.001,1.)):
            vals=q[group,j]
            ok=np.minimum(vals-lo,hi-vals)
            k=int(group[np.argmax(ok)])
            if ok.max()>1.e-4:uu.append((k+1,j-21,.25))
    return xx+uu

def adjust(a,u0,vars,vec):
    x=a.copy();u=u0.copy()
    for (row,j,s),v in zip(vars,vec,strict=True):
        if row:x0=u[row-1]
        else:x0=x
        x0[j]+=s*v
    return x,u

def finite_jac(plant,x,u,N,w,e,vars,poll):
    Z=np.zeros(len(vars))
    cols=[]
    for i in range(len(Z)):
        Z[i]=2.e-6
        xx,uu=adjust(x,u,vars,Z)
        try:
            last,_=propagate(plant,xx,uu,N,False,poll)
            col=(seam(last,xx,w)-e)/Z[i]
        except (ValueError,RuntimeError):
            Z[i]=-2.e-6
            xx,uu=adjust(x,u,vars,Z)
            try:
                last,_=propagate(plant,xx,uu,N,False,poll)
                col=(seam(last,xx,w)-e)/Z[i]
            except (ValueError,RuntimeError):
                col=np.zeros_like(e)
        cols.append(col)
        Z[i]=0.
    return np.column_stack(cols)

def improve(plant,q,N,wall,w,poll,emit,remaining):
    x=q[0,:21].copy();u=q[:,21:].copy()
    end,tr=propagate(plant,x,u,N,True,poll)
    e=seam(end,x,w)
    cut=np.r_[0,np.cumsum(N)]
    preview=float(wall(tr[:,:2],tr[:,2]).min())
    emit('initial_exact_seam',components=e.tolist(),peak_coordinate=int(np.argmax(abs(e))),
         max_scaled=maxerr(e),extra_mm=(preview-.05)*1000.,
         xy_disagreement_max_m=float(np.max(np.linalg.norm(tr[cut[:-1],:2]-q[:,:2],axis=1))))
    vs=variables(q)
    for it in range(2):
        poll()
        if maxerr(e)<=.8*TOL and preview>.05+1.e-9:
            break
        if remaining()<3.0:
            break
        J=finite_jac(plant,x,u,N,w,e,vs,poll)
        if not np.isfinite(J).all():break
        singular=np.linalg.svd(J,compute_uv=False)
        U,s,V=np.linalg.svd(J,full_matrices=False)
        ridge=.001
        delta=-(V.T@(s/(s*s+ridge*ridge)*(U.T@e)))
        dm=maxerr(delta)
        if dm>.003:delta*=.003/dm
        accepted=False
        for frac in (1.,.5,.25,.125):
            xx,uu=adjust(x,u,vs,frac*delta)
            try:
                last,tt=propagate(plant,xx,uu,N,True,poll)
                ee=seam(last,xx,w)
                clear=float(wall(tt[:,:2],tt[:,2]).min())
            except (ValueError,RuntimeError):
                continue
            emit('correct_trial',iteration=it,frac=frac,predicted_scaled=maxerr(e+J@(frac*delta)),
                 max_scaled=maxerr(ee),extra_mm=(clear-.05)*1000,smallest_sv=float(singular[-1]))
            if maxerr(ee)<.95*maxerr(e) and clear>.05+1.e-9:
                x,u,tr,e,preview=xx,uu,tt,ee,clear
                accepted=True
                break
        if not accepted:break
    return x,u,tr,e,preview


def rescue_recursive_seam(plant,authority,road,witness,poll,emit,*,seconds):
    if not math.isfinite(seconds) or seconds<5.:
        return None
    stop=time.monotonic()+seconds
    def remaining():
        return stop-time.monotonic()
    def within():
        poll()
        if remaining()<=0.:
            raise TimeoutError('recursive seam repair budget')
    def repair_log(event,**fields):
        emit('seam_repair_'+event,fields)
    q=np.column_stack((witness.knots[:-1],witness.commands))
    try:
        # Keep some arm time for the unchanged independent acceptance pass.
        def correction_poll():
            within()
            if remaining()<1.25:
                raise TimeoutError('recursive seam proof reserve')
        x,u,tr,e,preview=improve(plant,q,witness.ticks,road.footprint,witness.winding,
                                correction_poll,repair_log,remaining)
        if maxerr(e)>TOL or preview<=.05+1.e-9:
            return None
        knots=tr[np.r_[0,np.cumsum(witness.ticks)]].copy()
        knots[-1]=x
        knots[-1,2]+=math.tau*witness.winding
        candidate=make_fixture(witness.ticks,u,knots,winding=witness.winding,
            map_sha256=witness.map_sha256,route_sha256=witness.route_sha256,
            model_sha256=witness.model_sha256)
        checked=plant.prove(candidate,authority,poll=within)
        within()
        return candidate,checked
    except (RuntimeError, ValueError, TimeoutError) as err:
        emit('seam_repair_refused',dict(reason=str(err)))
        return None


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
