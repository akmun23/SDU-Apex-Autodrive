"""Arithmetic of nonuniform whole-tick shooting and full periodicity.
No map, plant, acceptance/rejection of a race line or 40 Hz conversion here.
"""
import math
from dataclasses import dataclass

import numpy as np

def need(ok,message):
    if not ok: raise ValueError(message)

SCALES=(1.,1.,1.,2.,1.,2.,150.,150.,150.,150.,.02,1.,.12,2.,.1,2.,.35,.04,.04,.04,.04)
STEER_MAX=.52359877559829887308
TOL=1.e-5

def literal_ticks(ticks):
    ticks = tuple(ticks)
    if not 2 <= len(ticks) <= 4096 or not all(isinstance(n, (int, np.integer))
            and not isinstance(n, (bool, np.bool_)) and 1 <= n <= 250 for n in ticks):
        raise ValueError("holds must be integer milliseconds in [1,250]")
    ticks = tuple(map(int, ticks))
    if sum(ticks) > 100_000:
        raise ValueError("too many replay ticks")
    return ticks


def state(x):
    x=tuple(map(float,x))
    need(len(x)==21 and all(map(math.isfinite,x)),'state')
    need(.35<=x[3]<=16. and abs(x[10])<=.1 and abs(x[12])<=math.pi/3 and
         abs(x[14])<=math.pi/3 and abs(x[16])<=STEER_MAX,'physical or numerical domain')
    return x

def command(u):
    v=tuple(map(float,u))
    need(len(v)==2 and abs(v[0])<=STEER_MAX and .001<=v[1]<=1.,'command')
    return v

def defect(x,z,winding=0):
    return max(abs(a-b-(math.tau*winding if i==2 else 0.))/s
               for i,(a,b,s) in enumerate(zip(x,z,SCALES,strict=True)))

@dataclass(frozen=True)
class Sample:
    x:tuple
    sticky:tuple
    suspension_initialized:int
    wheels:tuple
    rear:tuple

def audit(states,commands,ticks,winding,spawn,*,poll):
    """Observe all 21 evolving coordinates and timer invariants.
    spawn(x0) returns a callable step(u) advancing one source millisecond.
    It is created ONCE for the unreset trajectory; the other calls are
    separate local defect checks. No certifiable map result from this API.
    """
    X=tuple(map(state,states))
    U=tuple(map(command,commands))
    N=tuple(ticks)
    need(all(type(n) is int and 1<=n<=250 for n in N), "duration")
    need(type(winding) is int and winding in (-1,1) and len(X)==len(U)+1
         and len(U)==len(N)>=2,'orbit')
    seam=defect(X[-1],X[0],winding)
    need(seam<=TOL and sum(N)<=100_000,'shooting seam or timing domain')
    def sample(step,u):
        v=step(u)
        need(v.suspension_initialized==1 and tuple(v.sticky)==(0.,)*8 and len(v.wheels)==4 and
             len(v.rear)==2 and all(map(math.isfinite,(*v.wheels,*v.rear))),'invalid suspension, wheel or slip state')
        return state(v.x)
    local=motion=0.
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
    need(motion<=.05,'recursive XY')
    unreset=defect(trace[-1],X[0],winding)
    need(unreset<=TOL,'recursive seam')
    need(len(trace)==1+sum(N),'wrong clock')
    return trace
