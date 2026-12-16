"""Exact endpoint rescue of a near-closed speed candidate.

The unchanged independent verifier is authoritative. This helper may
propose a different command tape but it may not admit an unproved lap.
"""
import math
import time
import numpy as np
from optimizer_periodic_replay import SCALES, STEER_MAX, TOL, state, command
from optimizer_variable_witness import make_fixture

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
