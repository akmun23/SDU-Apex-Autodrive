"""Projected full-state shooting for fixed literal-duration knots, and its native prefix kernel."""
from collections import defaultdict
import math

import casadi as ca
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from raceline_optimizer.track.footprint import PoseDomainError
from raceline_optimizer.verify.replay import SCALES, STEER_MAX, literal_ticks, need


UNIT=np.array([.018,.018,.018,.22,.025,.32, *([6.]*4), .002,.13,.025,.9,.025,.9,
               .044,*([.004]*4),.065,.025])

def finite(v):
    a=np.asarray(v,dtype=float)
    need(np.isfinite(a).all(),'nonfinite array')
    return a

def condition(z,ns,raw,poll):
    # The first six coordinates are prescribed *only for this initializer*.
    z=z.copy()
    carry=z[0,6:21].copy()
    for _ in range(3):
        start=carry.copy()
        for i,n in enumerate(ns):
            if not i%64:poll()
            z[i,6:21]=carry
            x=finite(raw([*z[i],n*.001])).reshape(21)
            carry=x[6:]
        if max(abs(carry-start)/UNIT[6:21])<1.e-7:break
    return z

def cycle(z,winding):
    x=z[:,:21]
    y=np.vstack((x,x[:1]));y[-1,2]=y[0,2]+math.tau*winding
    return y

def admissible(z):
    return bool(z.ndim==2 and z.shape[1]==23 and np.isfinite(z).all()
                and (z>=lo).all() and (z<=hi).all())

def residual(z,y,winding):
    # Last block targets first knot + exactly one negative yaw revolution.
    return y[:,:21]-cycle(z,winding)[1:]

def operator(d):
    # One row block per knot, with -I in the cyclic successor block.
    n=len(d)
    need(d.shape==(n,33,23),'block shape')
    b=d[:,:21,:]*(UNIT[None,None,:]/UNIT[None,:21,None])
    a=sparse.bsr_matrix((b,np.arange(n),np.arange(n+1)),shape=(21*n,23*n)).tocsr()
    row=np.arange(21*n)
    col=(row//21+1)%n*23+row%21
    return a-sparse.csr_matrix((np.ones(len(row)),(row,col)),shape=a.shape)

def anchors(y):
    # Row (i,j): endpoint or one of four literal prefix poses of hold i.
    return np.concatenate((y[:,None,:3],y[:,21:].reshape(len(y),4,3)),axis=1).reshape(-1,3)
GUIDE=.051
def clearance(road,y):
    a=anchors(y)
    return finite(road.footprint(a[:,:2],a[:,2])).reshape(len(a))

def wall_rows(d,y,c,road,guide=GUIDE):
    ids=np.flatnonzero(c<guide)
    if not len(ids):return None
    a=anchors(y)[ids]
    grad=[]
    for h in np.eye(3)*1.e-5:
        g=a+h;f=a-h
        grad.append((road.footprint(g[:,:2],g[:,2])-road.footprint(f[:,:2],f[:,2]))/2.e-5)
    g=finite(np.array(grad).T)
    ii,j=ids//5,ids%5
    k=np.where(j==0,0,21+3*(j-1))
    block=d[ii[:,None],k[:,None]+np.arange(3)[None,:],:]
    val=np.einsum('ij,ijk->ik',g,block)*UNIT/.01
    rows=np.repeat(np.arange(len(ids)),23)
    cols=(23*ii[:,None]+np.arange(23)).ravel()
    return sparse.csr_matrix((val.ravel(),(rows,cols)),shape=(len(ids),23*len(d)))

def residual_vector(e,c,guide=GUIDE):
    delta=c-guide
    return np.r_[(e/UNIT[:21]).ravel(),delta[delta<0]/.01]

lo=np.full(23,-np.inf);hi=np.full(23,np.inf)
levels={3:(.35,16.),10:(-.1,.1),12:(-math.pi/3,math.pi/3),14:(-math.pi/3,math.pi/3),
        16:(-STEER_MAX,STEER_MAX),21:(-STEER_MAX,STEER_MAX),22:(.001,1.)}
for i,(a,b) in levels.items():lo[i],hi[i]=a,b

def correction(A,f,lam,z,poll):
    lower=((lo-z)/UNIT).ravel()
    upper=((hi-z)/UNIT).ravel()
    active=np.zeros(len(lower),np.int8)
    fixed=np.zeros_like(lower)
    for _ in range(8):
        poll()
        F=A.multiply((active==0)[None,:]).tocsr()
        normal=(F@F.T).tocsc()
        normal.setdiag(normal.diagonal()+lam)
        dual=splu(normal,permc_spec='NATURAL').solve(f+A@fixed)
        d=fixed-F.T@dual
        if not np.isfinite(d).all():raise ValueError('nonfinite active bound direction')
        left=(d<lower)&(active==0)
        right=(d>upper)&(active==0)
        if np.any(left|right):
            active[left]=-1;active[right]=1
            fixed[left]=lower[left];fixed[right]=upper[right]
            continue
        if not np.any(active):
            break
        g=(A.T@(f+A@d))+lam*d
        release=((active==-1)&(g < -1e-8))|((active==1)&(g > 1e-8))
        if not np.any(release):
            break
        active[release]=0;fixed[release]=0.
    # A finite best trial is guarded by the exact nonlinear model evaluation
    # below; if the active loop reaches its cap this is not a QP optimality claim.
    return np.clip(d,lower,upper).reshape(-1,23)*UNIT

def projection(z,model,road,poll,reserve,*,clearance_goal=None,wall_guide_by_hold=None,try_qualify=None,remember=None,observe=None):
    if wall_guide_by_hold is None:
        guide=GUIDE if clearance_goal is None else clearance_goal
        threshold=.05 if clearance_goal is None else clearance_goal
        need(math.isfinite(guide) and guide>=.05,'clearance guide')
    else:
        need(clearance_goal is None,'conflicting clearance guides')
        per_hold=finite(wall_guide_by_hold)
        need(per_hold.shape==(len(z),) and (per_hold>=.05).all(),'invalid per-hold clearance guide')
        guide=np.repeat(per_hold,5)
        threshold=.05
    assert admissible(z)
    z=z.copy();y=model.run(z);iterations=0;damping=1.e-7;why='bounded local stall'
    if remember is not None:remember(z)
    c=None
    while True:
        poll()
        if c is None:
            c=clearance(road,y)
        e=residual(z,y,road.winding);f=residual_vector(e,c,guide)
        cost=float(f@f);err=float(np.max(abs(e)/SCALES))
        iterations+=1
        handoff=observe(iterations,err,float(np.min(c))) if observe is not None else False
        # A dynamically exact input still needs to try the distributed goal.
        # This is not a qualification threshold; the caller checks the exact
        # trace even when the soft objective stalls below its requested goal.
        soft_satisfied=wall_guide_by_hold is None or np.all(c>=guide-1.e-10)
        if err<=1.e-10 and min(c)>=threshold and soft_satisfied:
            why='target local residual'
            break
        if handoff:
            why='sidecar handoff'
            break
        if try_qualify is not None and try_qualify(z,err):
            why='qualified progress checkpoint'
            break
        if reserve():
            why='proof reserve'
            break
        D=model.tangent(z,y);A=operator(D);W=wall_rows(D,y,c,road,guide)
        if W is not None:A=sparse.vstack((A,W),format='csr')
        accepted=False
        for reg in (damping,max(damping*1000.,1.e-4),max(damping*1.e5,.01)):
            dz=correction(A,f,reg,z,poll)
            for power in range(8):
                poll()
                v=z+dz/(2**power)
                # Roundoff only: direction itself was solved within the box.
                if (v<lo-1e-12).any() or (v>hi+1e-12).any():continue
                v=np.clip(v,lo,hi)
                if not admissible(v):continue
                try:value=model.run(v)
                except RuntimeError:continue
                try:
                    trial_c=clearance(road,value)
                    trial=residual_vector(residual(v,value,road.winding),trial_c,guide)
                except PoseDomainError:
                    continue
                if float(trial@trial)<cost*(1.-1.e-5/2**power):
                    z,y,c=v,value,trial_c
                    if remember is not None:remember(z)
                    damping=max(1.e-12,min(reg*.05,1.e-5))
                    accepted=True
                    break
            if accepted:break
        if not accepted:break
    return z,dict(solver=why,last_defect=err,iterations=iterations)


class LiteralPrefixKernel:
    def __init__(self, library, ticks, *, workers):
        ticks=literal_ticks(ticks)
        if type(workers) is not int or not 1<=workers<=16:
            raise ValueError('native worker count must be an integer in [1,16]')
        self.workers=workers
        self.n=len(ticks)
        self._last=None
        self.raw=ca.external('sdu_command_prefix',str(library))
        def marks(n):
            return tuple(max(1, ((n-1)*j+3)//4) for j in range(1,5))

        if workers>1:
            # One map across the entire batch so worker threads each receive
            # enough useful work. Clocks are bound from the fixed hold list,
            # never from optimization variables; the Jacobian is d/d(x,u).
            x=ca.MX.sym('xu',23)
            clock=ca.MX.sym('literal_clock',5)
            v=[self.raw(ca.vertcat(x,clock[i])) for i in range(5)]
            marked=ca.vertcat(v[4],*(z[:3] for z in v[:4]))
            f=ca.Function('native_threaded_hold',[x,clock],[marked])
            d=ca.Function('native_threaded_tangent',[x,clock],[ca.jacobian(marked,x)])
            self._value=f.map(self.n,'thread',workers)
            self._tangent=d.map(self.n,'thread',workers)
            self._clocks=np.array([(*marks(n), n) for n in ticks]).T * .001
            self._clocks.setflags(write=False)
            return
        grouped=defaultdict(list)
        for i,n in enumerate(ticks):grouped[n].append(i)
        self.groups=[]
        for n,ids in grouped.items():
            x=ca.MX.sym('xu',23)
            vals={}
            def at(t):
                if t not in vals:vals[t]=self.raw(ca.vertcat(x,ca.DM(t*.001)))
                return vals[t]
            y=ca.vertcat(at(n),*(at(t)[:3] for t in marks(n)))
            f=ca.Function(f'repo_fixed_hold_{n}',[x],[y])
            self.groups.append((np.asarray(ids),f.map(len(ids),'serial'),f.jacobian().map(len(ids),'serial')))

    def _checked(self,z):
        z=np.asarray(z)
        if z.shape!=(self.n,23) or not admissible(z):
            raise ValueError('shooting domain')
        return z

    def run(self,z):
        z=self._checked(z)
        if self.workers>1:
            y=np.asarray(self._value(z.T,self._clocks)).T
        else:
            y=np.empty((self.n,33))
            for ids,f,_ in self.groups:y[ids]=np.asarray(f(z[ids].T)).T
        if not np.isfinite(y).all():raise ValueError('nonfinite native prefix')
        y.setflags(write=False)
        self._last=(z.copy(),y)
        return y

    def tangent(self,z,y):
        z=self._checked(z)
        if self._last is None or self._last[1] is not y or not np.array_equal(self._last[0],z):
            raise ValueError('Jacobian requires current native marked state for the same packed knots')
        if self.workers>1:
            d=np.asarray(self._tangent(z.T,self._clocks)).reshape(33,self.n,23).transpose(1,0,2)
        else:
            d=np.empty((self.n,33,23))
            for ids,_,jf in self.groups:
                d[ids]=np.asarray(jf(z[ids].T,y[ids].T)).reshape(33,len(ids),23).transpose(1,0,2)
        if not np.isfinite(d).all():raise ValueError('nonfinite native prefix tangent')
        return d
