"""Closed cell / filled rectangle distance; no I/O or runtime binding."""
from math import cos, sin, hypot, isfinite

def _seg(p,a,b):
    dx=b[0]-a[0]; dy=b[1]-a[1]
    t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy)))
    return hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy)

def _dist(a,b,axes):
    for x,y in axes:
        p=[u*x+v*y for u,v in a]; q=[u*x+v*y for u,v in b]
        if max(p)<min(q) or max(q)<min(p):
            return min(_seg(p,Q[i-1],Q[i]) for P,Q in ((a,b),(b,a)) for p in P for i in range(4))
    return 0.

class RoadDistance:
    """Cells indexed column,row from LOWER left, in the declared map frame.

    Caller must supply all nonfree cells (unknown included), not a subset.
    The body rectangle offsets are relative to the pose origin, metres.
    Returns raw clearance in metres; overlap or outside gives zero.
    """
    def __init__(self,width,height,resolution,origin,map_yaw,occupied,body):
        if (type(width) is not int or type(height) is not int or min(width,height)<1 or
            len(origin)!=2 or len(body)!=4 or not all(isfinite(x) for x in (*origin,*body,resolution,map_yaw)) or
            resolution<=0 or body[0]>=body[1] or body[2]>=body[3]):
            raise ValueError("invalid road")
        self.w=width*resolution; self.h=height*resolution; self.o=tuple(origin)
        if not all(isfinite(x) for x in (self.w,self.h)): raise ValueError("invalid extent")
        self.yaw=map_yaw; self.body=tuple(body); self.cells=[]
        for i,j in occupied:
            if type(i) is not int or type(j) is not int or not (0<=i<width and 0<=j<height):
                raise ValueError("invalid occupied cell")
            x,y=i*resolution,j*resolution; X,Y=(i+1)*resolution,(j+1)*resolution
            self.cells.append(((x,y),(X,y),(X,Y),(x,Y)))
        self.cells=tuple(self.cells)

    def single(self,xy,yaw):
        if len(xy)!=2 or not all(isfinite(x) for x in (*xy,yaw)): raise ValueError("invalid pose")
        c,s=cos(self.yaw),sin(self.yaw); dx,dy=xy[0]-self.o[0],xy[1]-self.o[1]
        x,y=c*dx+s*dy,-s*dx+c*dy
        c,s=cos(yaw-self.yaw),sin(yaw-self.yaw)
        L,R,B,T=self.body
        a=tuple((x+c*u-s*v,y+s*u+c*v) for u,v in ((L,B),(R,B),(R,T),(L,T)))
        if not all(isfinite(v) for p in a for v in p): raise ValueError("invalid transformed pose")
        xmin=min(u for u,v in a); xmax=max(u for u,v in a)
        ymin=min(v for u,v in a); ymax=max(v for u,v in a)
        best=max(0.,min(xmin,self.w-xmax,ymin,self.h-ymax))
        for b in self.cells:
            if best==0.: break
            dx=max(0.,xmin-b[2][0],b[0][0]-xmax)
            dy=max(0.,ymin-b[2][1],b[0][1]-ymax)
            if hypot(dx,dy)<best:
                best=min(best,_dist(a,b,((1.,0.),(0.,1.),(c,s),(-s,c))))
        return best

    def footprint(self,xy,yaw):
        return [self.single(p,a) for p,a in zip(xy,yaw,strict=True)]
"""Exact closed-cell distance with a spatial shortlist; no runtime binding."""
from math import cos, sin, hypot, isfinite
import numpy as np
from scipy.spatial import cKDTree

class IndexedRoad(RoadDistance):
    def __init__(self,width,height,resolution,origin,map_yaw,occupied,body):
        super().__init__(width,height,resolution,origin,map_yaw,occupied,body)
        self.halfdiag=resolution/(2.**.5)
        self.radius=max(hypot(a,b) for a in body[:2] for b in body[2:])
        self.lo=np.array([p[0] for p in self.cells],dtype=float).reshape(-1,2)
        self.hi=np.array([p[2] for p in self.cells],dtype=float).reshape(-1,2)
        self.corners=np.array(self.cells,dtype=float).reshape(-1,4,2)
        self.tree=cKDTree((self.lo+self.hi)*.5) if self.cells else None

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
        if boundary==0. or self.tree is None: return boundary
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
