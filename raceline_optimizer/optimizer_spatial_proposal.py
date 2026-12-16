"""Clockwise closed-course geometric and tire-effort proposal, not a proof."""
from dataclasses import dataclass
import hashlib
import io
import math
import time

import casadi as ca
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

@dataclass(frozen=True)
class PathMetric:
    xy: np.ndarray
    yaw: np.ndarray
    length: float
    pace: float
    k95: float
    kmax: float
    gate_ticks: tuple

def safe_metric(q, crossings, coupling=0.):
    """Check clockwise spline winding, signed gate topology, and compute a proposal proxy."""
    n = len(q)
    flat = np.vstack((q, q[:1]))
    intervals = np.linalg.norm(np.diff(flat, axis=0), axis=1)
    if np.min(intervals) < .02 or np.max(intervals) > .40:
        return None
    s = np.r_[0., np.cumsum(intervals)]
    spline = CubicSpline(s, flat, bc_type='periodic')
    ticks = np.linspace(0., s[-1], int(math.ceil(s[-1]/.02))+1)
    xy, d, dd = (spline(ticks, nu=i) for i in range(3))
    speed2 = np.sum(d*d,axis=1)
    if np.min(speed2)<.09 or np.max(speed2)>4.:
        return None
    yaw=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    if abs(yaw[-1]-yaw[0]+2*np.pi)>1.e-9:
        return None
    try:
        g=tuple(crossings(xy))
    except ValueError:
        return None
    k=np.abs(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/speed2**1.5
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    # Tire-bicycle-shaped proxy only. These constants do not constrain an
    # actual car solve and surrogate time is never admitted as physical time.
    v2=np.minimum(9.3**2, 8.5/np.maximum(k[:-1],1.e-7))
    m=len(v2)
    # Start at the slowest allowed point, so one periodic fwd/back sweep
    # propagates acc/dec caps through the seam. Inputs are metres and m/s^2.
    j=int(np.argmin(v2))
    order=(np.arange(m)+j)%m
    step=ds[order]
    v2=v2[order]
    v2=np.minimum.accumulate(v2-np.r_[0.,10.*np.cumsum(step[:-1])])+np.r_[0.,10.*np.cumsum(step[:-1])]
    # Seed backward sweep with reachable braking speed from the seam.
    v2[-1]=min(v2[-1],v2[0]+14.*step[-1])
    distance_left=np.r_[np.cumsum(step[-2::-1])[::-1],0.]
    v2=np.minimum.accumulate((v2-14.*distance_left)[::-1])[::-1]+14.*distance_left
    change=np.roll(v2,-1)-v2
    if np.min(v2)<=0. or np.any(change>10.*step+1.e-10) or np.any(change<-14.*step-1.e-10):
        return None
    v=np.sqrt(v2)
    pace=float(np.sum(2.*step/(v+np.roll(v,-1))))
    # Search penalty only: longitudinal speed changes in curvature consume
    # tire reserve; use a continuous nonlinear friction-use score, not a gate.
    v_at_end=np.roll(v,-1)
    k_order=k[:-1][order]
    lat=.5*(v*v+v_at_end*v_at_end)*k_order/8.5
    long=np.abs(change)/(2.*step)/np.where(change>=0,5.,7.)
    effort=np.hypot(lat,long)
    pace+=coupling*float(np.sum(2.*step/(v+v_at_end)*np.maximum(0.,effort-.8)**2))
    return PathMetric(xy,yaw,float(ds.sum()),pace,float(np.quantile(k,.95)),float(k.max()),g)

def proposals(q, start, span):
    idx=(start+np.arange(span+1))%len(q)
    u=np.linspace(0.,1.,span+1)
    chord=q[idx[0]]+(q[idx[-1]]-q[idx[0]])*u[:,None]
    direction=chord[-1]-chord[0]
    normal=np.array((-direction[1],direction[0]))/max(1.e-10,np.linalg.norm(direction))
    # Endpoint derivatives vanish for a smooth compactly supported blend.
    window=np.sin(np.pi*u)**2
    cart=window[:,None]*(chord-q[idx])
    lateral=(window*np.sin(2.*np.pi*u))[:,None]*normal
    # Cartesian tension need not follow original normals. Positive and
    # negative late/early apex perturb different parts of the SAME sector.
    for tension,shift in ((.75,0.),(.42,0.),(.22,0.),(.40,.16),(.40,-.16)):
        r=q.copy()
        r[idx]=q[idx]+tension*cart+shift*lateral
        yield r

def derive(q, wall, gates, mode, sweeps, poll):
    # Soft/hysteretic proposal floor only; no physical conditions relaxed.
    floor=.068
    def score(p):
        return p.pace + (.82 if mode in ('compact','smoothed','coupled') else .008)*p.length + .045*p.k95 + 1.5*max(0.,p.kmax-1.6)**2
    coefficient=0.36 if mode=='coupled' else 0.
    base=safe_metric(q,gates,coefficient)
    if base is None or min(wall(base.xy,base.yaw))<floor:
        raise ValueError('map origin would not pass geometry preflight')
    p=base
    stats=dict(draws=0,unsafe_wall=0,proxy_pruned=0,rejected_geometry=0,adopted=0)
    for k in range(sweeps):
        poll()
        # Alternating phase and sectors of different size prevent one bad
        # bend from reverting geometry of an unrelated sector.
        span=(44,36,18,30,50,24,16,26)[k%8]
        starts=list(range(k*(span//7),len(q)+k*(span//7),max(3,span//2)))
        if k%2: starts.reverse()
        for start in starts:
            poll()
            best=(score(p),q,p)
            for r in proposals(q,start,span):
                stats['draws']+=1
                c=safe_metric(r,gates,coefficient)
                if c is None:
                    stats['rejected_geometry']+=1
                    continue
                rank=score(c)
                if rank>=best[0]-1.e-5:
                    stats['proxy_pruned']+=1
                    continue
                if min(wall(c.xy,c.yaw))<floor:
                    stats['unsafe_wall']+=1
                    continue
                best=(rank,r,c)
            if best[1] is not q:
                stats['adopted']+=1
                _,q,p=best
    return base,p,q,stats

def resample(raw,N):
    if np.linalg.norm(raw[-1]-raw[0])<1e-9:raw=raw[:-1]
    loop=np.vstack((raw,raw[:1]))
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(loop,axis=0),axis=1))]
    aa=np.linspace(0.,s[-1],N,endpoint=False)
    return np.column_stack([np.interp(aa,s,loop[:,i]) for i in (0,1)])

def propose(a, wall, road, lim, cross, poll, remaining):
    if a.route.winding!=-1:
        raise ValueError('this pilot supports a declared clockwise route only')
    poll()
    raw=np.array(a.route.xy,float)
    L=float(np.sum(np.linalg.norm(np.diff(np.vstack((raw,raw[:1])),axis=0),axis=1)))
    base=gaussian_filter1d(resample(raw,int(round(L/.135))),1.7,axis=0,mode='wrap')
    if remaining()>0:
        _,chart,_,_=derive(base,wall,cross,'smoothed',8,poll)
        n=128
        anchor=resample(chart.xy,n)
        tangent=np.roll(anchor,-1,axis=0)-np.roll(anchor,1,axis=0)
        course=np.arctan2(tangent[:,1],tangent[:,0])
        normal=np.column_stack((-tangent[:,1],tangent[:,0]))
        normal/=np.linalg.norm(normal,axis=1)[:,None]
        offsets=np.linspace(-.48,.48,49)
        p=anchor[:,None,:]+offsets[None,:,None]*normal[:,None,:]
        wg=wall(p.reshape(-1,2),np.repeat(course,len(offsets))).reshape(n,-1)
        lo=np.zeros(n);hi=lo.copy();middle=24
        for i,r in enumerate(wg):
            if r[middle]<.066:continue
            up=dn=middle
            while up+1<len(offsets) and r[up+1]>=.066:up+=1
            while dn>0 and r[dn-1]>=.066:dn-=1
            lo[i]=offsets[dn];hi[i]=offsets[up]
        op=ca.Opti()
        d=op.variable(n);w=op.variable(n)
        ix_f=list(np.roll(np.arange(n),-1));ix_b=list(np.roll(np.arange(n),1))
        x=ca.DM(anchor[:,0])+d*ca.DM(normal[:,0])
        y=ca.DM(anchor[:,1])+d*ca.DM(normal[:,1])
        dx=x[ix_f]-x;dy=y[ix_f]-y
        bx=x-x[ix_b];by=y-y[ix_b]
        ds=ca.sqrt(dx*dx+dy*dy+1.e-10)
        pb=ca.sqrt(bx*bx+by*by+1.e-10)
        d2=ca.sqrt((dx+bx)**2+(dy+by)**2+1.e-10)
        kurv=2*(bx*dy-by*dx)/(ds*pb*d2)
        ux=(w[ix_f]-w)/(2*ds)
        uy=kurv*w
        uy_f=uy[ix_f]
        time_lap=ca.sum1(2*ds/(ca.sqrt(w)+ca.sqrt(w[ix_f])))
        op.subject_to(op.bounded(1.,w,9.3**2))
        op.subject_to(op.bounded(.09,ds,.40))
        op.subject_to(dx*ca.DM(np.cos(course))+dy*ca.DM(np.sin(course))>=.11)
        op.subject_to(op.bounded(-.16,d[ix_f]-d,.16))
        op.subject_to(op.bounded(-.095,d[ix_f]-2*d+d[ix_b],.095))
        for j in range(n):
            if lo[j]==hi[j]:op.subject_to(d[j]==0.)
            else:op.subject_to(op.bounded(float(lo[j]),d[j],float(hi[j])))
        # Proposal only. Positive-drive branch: estimate the wheel torque
        # implied by speed under rolling-radius approximation. No service brake.
        vmean=ca.sqrt(.5*(w+w[ix_f]))
        effort=ux+lim.drag*vmean
        motor=(lim.mass*lim.radius*effort+
               4.*(lim.damping*vmean+lim.inertia*ux)/lim.radius)
        op.subject_to(op.bounded(.001*lim.torque,motor,lim.torque))
        for side in (uy,uy_f):
            op.subject_to((effort/lim.ax)**2+(side/lim.ay)**2<=1.)
        op.minimize(time_lap+.018*ca.sumsqr(d[ix_f]-2*d+d[ix_b]))
        op.set_initial(d,0.)
        op.set_initial(w,8.)
        op.solver('ipopt',{'print_time':False},{'print_level':0,'sb':'yes','max_iter':500,'max_cpu_time':max(.25,min(18.,remaining())),'tol':1.e-7})
        sol=op.solve()
        vals=np.asarray(sol.value(d)).reshape(n)
        vv=np.sqrt(np.asarray(sol.value(w)).reshape(n))
        kmp=np.asarray(sol.value(kurv)).reshape(n)
        assert np.isfinite(np.r_[vals,vv,kmp]).all()
        for alpha in (1.,.8,.6,.4,.2,0.):
            poll()
            xy=anchor+alpha*vals[:,None]*normal
            ext=np.vstack((xy,xy[:1]))
            s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ext,axis=0),axis=1))]
            curve=CubicSpline(s,ext,bc_type='periodic')
            tick=np.linspace(0.,s[-1],int(np.ceil(s[-1]/.012))+1)
            pp,dd=curve(tick),curve(tick,1)
            hd=np.unwrap(np.arctan2(dd[:,1],dd[:,0]))
            if abs(hd[-1]-hd[0]+2*np.pi)>1.e-8:continue
            try:g=cross(pp)
            except ValueError:continue
            c=wall(pp,hd)
            if min(c)<.055:continue
            other=np.asarray([road.single(x,y) for x,y in zip(pp,hd,strict=True)])
            if max(abs(other-c))>1.e-10 or len(g)!=4:continue
            # Reject the paired speed profile when a geometry alpha changes materially;
            # recompute speed later rather than silently pairing incompatible values.
            speed0=(CubicSpline(s,np.r_[vv,vv[0]],bc_type='periodic')(tick) if alpha==1. else np.full(len(pp),np.nan))
            # Canonical proposal precision preserves the experimentally replayed
            # input convention, not a physical certification.
            stream=io.BytesIO()
            np.savetxt(stream,np.column_stack((pp,hd,speed0)),delimiter=',',fmt='%.12f')
            raw=stream.getvalue()
            return np.loadtxt(io.BytesIO(raw),delimiter=','),float(sol.value(time_lap)),hashlib.sha256(raw).hexdigest()
        raise RuntimeError('no admissible spatial proposal before deadline')
