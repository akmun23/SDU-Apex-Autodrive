"""Variable whole-millisecond shooting with the existing production prefix ABI."""
from collections import defaultdict
import time

import numpy as np


class LiteralPrefixKernel:
    def __init__(self, ca, library, ticks, scales, admissible, *, workers=1):
        ticks=tuple(ticks)
        if (not 2<=len(ticks)<=4096 or
                any(isinstance(n,(bool,np.bool_)) or not isinstance(n,(int,np.integer))
                    or not 1<=n<=250 for n in ticks)):
            raise ValueError('duration must be literal integer milliseconds in [1,250]')
        if type(workers) is not int or not 1<=workers<=16:
            raise ValueError('native worker count must be an integer in [1,16]')
        self.workers=workers
        self.ns=tuple(map(int,ticks))
        if sum(self.ns)>100_000:
            raise ValueError('literal command tape exceeds the replay limit')
        self.n=len(self.ns)
        self.scale=np.array(scales,dtype=float,copy=True)
        if self.scale.shape!=(21,) or not np.isfinite(self.scale).all() or np.any(self.scale<=0):
            raise ValueError('invalid native state scale')
        self.scale.setflags(write=False)
        self.admissible=admissible
        self._last=None
        self.raw=ca.external('sdu_command_prefix',str(library))
        self.stats=dict(primal_calls=0,jac_calls=0,primal_ns=0,jac_ns=0)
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
            self._clocks=np.array([(*[max(1,((n-1)*j+3)//4)*.001 for j in range(1,5)],
                                    n*.001) for n in self.ns]).T
            self._clocks.setflags(write=False)
            return
        grouped=defaultdict(list)
        for i,n in enumerate(self.ns):grouped[n].append(i)
        self.groups=[]
        for n,ids in grouped.items():
            x=ca.MX.sym('xu',23)
            def value(t):
                return self.raw(ca.vertcat(x,ca.DM(t*.001)))
            vals={}
            def at(t):
                if t not in vals:vals[t]=value(t)
                return vals[t]
            marks=tuple(max(1,((n-1)*j+3)//4) for j in range(1,5))
            y=ca.vertcat(at(n),*(at(t)[:3] for t in marks))
            f=ca.Function(f'repo_fixed_hold_{n}',[x],[y])
            self.groups.append((np.asarray(ids),f.map(len(ids),'serial'),f.jacobian().map(len(ids),'serial')))

    def _checked(self,z):
        z=np.asarray(z)
        if (z.shape!=(self.n,23) or not np.isfinite(z).all() or
                np.any(np.abs(z[:,21])>.52359877559829887308) or
                np.any(z[:,22]<.001) or np.any(z[:,22]>1.) or not self.admissible(z)):
            raise ValueError('shooting domain')
        return z

    def run(self,z):
        t=time.monotonic_ns();z=self._checked(z)
        if self.workers>1:
            y=np.asarray(self._value(z.T,self._clocks)).T
        else:
            y=np.empty((self.n,33))
            for ids,f,_ in self.groups:y[ids]=np.asarray(f(z[ids].T)).T
        if not np.isfinite(y).all():raise ValueError('nonfinite native prefix')
        y.setflags(write=False)
        self._last=(z.copy(),y)
        self.stats['primal_calls']+=1
        self.stats['primal_ns']+=time.monotonic_ns()-t
        return y

    def tangent(self,z,y):
        t=time.monotonic_ns();z=self._checked(z)
        if self._last is None or self._last[1] is not y or not np.array_equal(self._last[0],z):
            raise ValueError('Jacobian requires current native marked state for the same packed knots')
        if self.workers>1:
            d=np.asarray(self._tangent(z.T,self._clocks)).reshape(33,self.n,23).transpose(1,0,2)
        else:
            d=np.empty((self.n,33,23))
            for ids,_,jf in self.groups:
                d[ids]=np.asarray(jf(z[ids].T,y[ids].T)).reshape(33,len(ids),23).transpose(1,0,2)
        if not np.isfinite(d).all():raise ValueError('nonfinite native prefix tangent')
        self.stats['jac_calls']+=1
        self.stats['jac_ns']+=time.monotonic_ns()-t
        return d
