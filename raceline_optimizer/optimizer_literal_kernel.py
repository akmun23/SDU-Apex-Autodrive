"""Variable whole-millisecond shooting with the existing production prefix ABI."""
from collections import defaultdict

import casadi as ca
import numpy as np

from optimizer_periodic_replay import literal_ticks
from optimizer_variable_shooting import admissible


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
