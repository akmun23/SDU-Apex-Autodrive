"""Exact closed-cell distance with a spatial index in the map frame."""
from math import cos, sin, hypot, isfinite

import numpy as np
from scipy.spatial import cKDTree


class IndexedRoad:
    """Index all nonfree cells from the lower left of the map."""
    def __init__(self, grid, body):
        height, width = grid.free.shape
        resolution, origin, map_yaw = grid.resolution, grid.origin, grid.yaw
        if (min(width,height)<1 or
            len(origin)!=2 or len(body)!=4 or not all(isfinite(x) for x in (*origin,*body,resolution,map_yaw)) or
            resolution<=0 or body[0]>=body[1] or body[2]>=body[3]):
            raise ValueError("invalid road")
        self.w=width*resolution; self.h=height*resolution; self.o=tuple(origin)
        if not all(isfinite(x) for x in (self.w,self.h)): raise ValueError("invalid extent")
        self.yaw=map_yaw; self.body=tuple(body)
        rows, cols = np.where(~grid.free)
        if not len(rows):
            raise ValueError("road has no closed cells")
        indices = np.column_stack((cols, height - 1 - rows))
        self.lo = indices * resolution
        self.hi = (indices + 1) * resolution
        self.corners = np.where([[[False, False], [True, False], [True, True], [False, True]]],
                                self.hi[:, None, :], self.lo[:, None, :])
        self.tree = cKDTree((self.lo + self.hi) * .5)
        self.halfdiag=resolution/(2.**.5)
        self.radius=max(hypot(a,b) for a in body[:2] for b in body[2:])

    def footprint(self,xy,yaw):
        return [self.single(p,a) for p,a in zip(xy,yaw,strict=True)]

    def single(self,xy,yaw):
        if len(xy)!=2 or not all(isfinite(x) for x in (*xy,yaw)): raise ValueError("invalid pose")
        c,s=cos(self.yaw),sin(self.yaw)
        dx,dy=xy[0]-self.o[0],xy[1]-self.o[1]
        x,y=c*dx+s*dy,-s*dx+c*dy
        c,s=cos(yaw-self.yaw),sin(yaw-self.yaw)
        L,R,B,T=self.body
        a=np.array([(x+c*u-s*v,y+s*u+c*v) for u,v in ((L,B),(R,B),(R,T),(L,T))])
        if not np.isfinite(a).all(): raise ValueError("invalid transformed pose")
        amin=a.min(0); amax=a.max(0)
        boundary=max(0.,min(amin[0],self.w-amax[0],amin[1],self.h-amax[1]))
        if boundary==0.: return boundary
        # A vertex belongs to the car and each indexed centre belongs to a cell.
        upper=min(boundary,float(self.tree.query(a)[0].min()))
        # Inclusion guard only; never alters the computed distance.
        guard=128*np.finfo(float).eps*max(1.,self.w,self.h,abs(x),abs(y),self.radius,upper)
        inds=self.tree.query_ball_point((x,y),self.radius+self.halfdiag+upper+guard)
        if not inds:return boundary
        lo=self.lo[inds]; hi=self.hi[inds]
        p=self.corners[inds]-[x,y]
        p=p@np.array([[c,-s],[s,c]])
        pmin=p.min(axis=1); pmax=p.max(axis=1)
        rb=np.array([L,B]); rt=np.array([R,T])
        if np.any(np.all((lo<=amax)&(hi>=amin)&(pmin<=rt)&(pmax>=rb),axis=1)): return 0.
        av=np.maximum(0.,np.maximum(lo[:,None,:]-a,a-hi[:,None,:]))
        pv=np.maximum(0.,np.maximum(rb-p,p-rt))
        return min(boundary,float(np.hypot(av[:,:,0],av[:,:,1]).min()),
                            float(np.hypot(pv[:,:,0],pv[:,:,1]).min()))
