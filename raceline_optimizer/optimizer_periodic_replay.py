"""Arithmetic of nonuniform whole-tick shooting and full periodicity.
No map, plant, acceptance/rejection of a race line or 40 Hz conversion here.
"""
import math
from dataclasses import dataclass

def need(ok,message):
    if not ok: raise ValueError(message)

SCALES=(1.,1.,1.,2.,1.,2.,150.,150.,150.,150.,.02,1.,.12,2.,.1,2.,.35,.04,.04,.04,.04)
MAX=.52359877559829887308
TOL=1.e-5

def cols(n,marks=None):
    """Fixed literals only; repeated marks cost no additional transitions."""
    need(type(n) is int and 1<=n<=250,'duration')
    q=tuple(marks) if marks is not None else tuple(max(1,((n-1)*j+3)//4) for j in range(1,5))
    need(len(q)==4 and all(type(i) is int and 1<=i<=n for i in q)
         and tuple(sorted(q))==q,'literal probes')
    return (*q,n)

def state(x):
    x=tuple(map(float,x))
    need(len(x)==21 and all(map(math.isfinite,x)),'state')
    need(.35<=x[3]<=16. and abs(x[10])<=.1 and abs(x[12])<=math.pi/3 and
         abs(x[14])<=math.pi/3 and abs(x[16])<=MAX,'physical or numerical domain')
    return x

def command(u):
    v=tuple(map(float,u))
    need(len(v)==2 and abs(v[0])<=MAX and .001<=v[1]<=1.,'command')
    return v

def defect(x,z,winding=0):
    return max(abs(a-b-(math.tau*winding if i==2 else 0.))/s
               for i,(a,b,s) in enumerate(zip(x,z,SCALES,strict=True)))

@dataclass(frozen=True)
class Sample:
    x:tuple
    sticky:tuple
    history:int
    wheels:tuple
    rear:tuple

def audit(states,commands,ticks,winding,spawn,*,rear_slip_limit=None,poll=lambda:None):
    """Observe all 21 evolving coordinates and timer invariants.
    spawn(x0) returns a callable step(u) advancing one source millisecond.
    It is created ONCE for the unreset trajectory; the other calls are
    separate local defect checks. No certifiable map result from this API.
    """
    X=tuple(map(state,states))
    U=tuple(map(command,commands))
    N=tuple(cols(n)[-1] for n in ticks)
    need(type(winding) is int and winding in (-1,1) and len(X)==len(U)+1
         and len(U)==len(N)>=2,'orbit')
    if rear_slip_limit is not None:
        need(math.isfinite(rear_slip_limit) and rear_slip_limit>0.,'rear limit')
    seam=defect(X[-1],X[0],winding)
    need(seam<=TOL and sum(N)<=100_000,'shooting seam or timing domain')
    peak=0.
    def sample(step,u):
        nonlocal peak
        v=step(u)
        need(v.history==1 and tuple(v.sticky)==(0.,)*8 and len(v.wheels)==4 and
             len(v.rear)==2 and all(map(math.isfinite,(*v.wheels,*v.rear))),'invalid history')
        peak=max(peak,*(abs(z) for z in v.rear))
        need(rear_slip_limit is None or peak<=rear_slip_limit,'rear slip')
        return state(v.x)
    local=motion=drift=0.
    for j,(u,n) in enumerate(zip(U,N,strict=True)):
        if j%16==0:poll()
        F=spawn(X[j])
        for _ in range(n):last=sample(F,u)
        local=max(local,defect(last,X[j+1]))
    need(local<=TOL,'local defect')
    F=spawn(X[0])
    trace=[X[0]]
    for j,(u,n) in enumerate(zip(U,N,strict=True)):
        if j%16==0:poll()
        for _ in range(n):trace.append(sample(F,u))
        here=trace[-1]
        motion=max(motion,math.dist(here[:2],X[j+1][:2]))
        drift=max(drift,defect(here,X[j+1]))
    need(motion<=.05,'recursive XY')
    unreset=defect(trace[-1],X[0],winding)
    need(unreset<=TOL,'recursive seam')
    need(len(trace)==1+sum(N),'wrong clock')
    return dict(local_scaled=local,shooting_seam_scaled=seam,recursive_seam_scaled=unreset,
        recursive_xy_max_m=motion,maximum_knot_difference_scaled=drift,peak_rear_slip=peak,
        rear_slip_limit=rear_slip_limit,ticks=sum(N),winding=winding,trace_start_tick=0,
        map_checked=False,rankable=False),trace
