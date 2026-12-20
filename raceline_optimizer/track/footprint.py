"""Two independent distances from the car footprint to closed nonfree map cells: a spatial index and GEOS."""
import ctypes as C
from contextlib import contextmanager
from ctypes.util import find_library
from math import cos, hypot, isfinite, sin
from itertools import islice
import math
import struct
import threading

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
        self.yaw=map_yaw
        self._map_cos, self._map_sin = cos(map_yaw), sin(map_yaw)
        L,R,B,T=body
        self._body_corners=((L,B),(R,B),(R,T),(L,T))
        self._body_lo=np.array([L,B])
        self._body_hi=np.array([R,T])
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
        self.radius=max(hypot(a,b) for a,b in self._body_corners)
        self._guard_scale = max(1., self.w, self.h, self.radius)
        self._guard_eps = 128 * np.finfo(float).eps

    def footprint(self,xy,yaw):
        inputs=zip(xy,yaw,strict=True)
        distances=[]
        # Native proof already submits 128 poses at a time; bound scratch
        # here too when seed verification sends a whole trajectory.
        while batch := list(islice(inputs,128)):
            distances.extend(self._footprints(batch))
        return distances

    def _footprints(self,batch):
        poses=[self._pose(p,a) for p,a in batch]
        distances=[pose[-1] for pose in poses]
        active=[i for i,boundary in enumerate(distances) if boundary!=0.]
        if not active:return distances
        # Find exact nearest cell centres in one call for the block. Keep
        # variable-sized candidate lists streaming one footprint at a time.
        vertices=[poses[i][4] for i in active]
        nearest=self.tree.query(vertices)[0].min(axis=1)
        for i,n in zip(active,nearest,strict=True):
            x,y,*_=poses[i]
            upper=min(distances[i],float(n))
            guard=self._guard_eps*max(self._guard_scale,abs(x),abs(y),upper)
            inds=self.tree.query_ball_point((x,y),self.radius+self.halfdiag+upper+guard)
            distances[i]=self._distance(poses[i],inds)
        return distances

    def _pose(self,xy,yaw):
        if len(xy)!=2 or not all(isfinite(x) for x in (*xy,yaw)): raise ValueError("invalid pose")
        c,s=self._map_cos,self._map_sin
        dx,dy=xy[0]-self.o[0],xy[1]-self.o[1]
        x,y=c*dx+s*dy,-s*dx+c*dy
        c,s=cos(yaw-self.yaw),sin(yaw-self.yaw)
        a=np.array([(x+c*u-s*v,y+s*u+c*v) for u,v in self._body_corners])
        if not np.isfinite(a).all(): raise ValueError("invalid transformed pose")
        amin=a.min(0); amax=a.max(0)
        boundary=max(0.,min(amin[0],self.w-amax[0],amin[1],self.h-amax[1]))
        return x,y,c,s,a,amin,amax,boundary

    def single(self,xy,yaw):
        return self.footprint([xy],[yaw])[0]

    def _distance(self,pose,inds):
        x,y,c,s,a,amin,amax,boundary=pose
        if not inds:return boundary
        lo=self.lo[inds]; hi=self.hi[inds]
        p=self.corners[inds]-[x,y]
        p=p@np.array([[c,-s],[s,c]])
        pmin=p.min(axis=1); pmax=p.max(axis=1)
        rb,rt=self._body_lo,self._body_hi
        if np.any(np.all((lo<=amax)&(hi>=amin)&(pmin<=rt)&(pmax>=rb),axis=1)): return 0.
        av=np.maximum(0.,np.maximum(lo[:,None,:]-a,a-hi[:,None,:]))
        pv=np.maximum(0.,np.maximum(rb-p,p-rt))
        return min(boundary,float(np.hypot(av[:,:,0],av[:,:,1]).min()),
                            float(np.hypot(pv[:,:,0],pv[:,:,1]).min()))


class PoseDomainError(ValueError):
    """Candidate pose falls outside the allowed numeric input domain."""


@contextmanager
def geos_footprint_session(free, resolution, origin, map_yaw, body_limits, *, binary_candidates=False):
    free=np.array(free,dtype=np.bool_,copy=True)
    if (free.ndim!=2 or min(free.shape)<3 or free.size>4_000_000
            or free[0].any() or free[-1].any() or free[:,0].any() or free[:,-1].any()
            or len(origin)!=2 or len(body_limits)!=4 or
            not all(math.isfinite(x) for x in (*origin,*body_limits,resolution,map_yaw))
            or resolution<=0 or body_limits[0]>=body_limits[1] or body_limits[2]>=body_limits[3]):
        raise ValueError('invalid metric frame or physically open perimeter')
    h,w=free.shape
    scale=float(resolution)
    ox,oy=map(float,origin) if map_yaw==0. else (0.,0.)
    owner=threading.get_ident()
    active=False
    library=find_library('geos_c')
    if not library:raise RuntimeError('libgeos_c is required for independent filled-cell proof')
    L=C.CDLL(library); P=C.c_void_p
    if not hasattr(L,'GEOSPreparedDistance_r'):
        raise RuntimeError('libgeos_c lacks prepared distance support')
    def fn(name,types,ret):
        f=getattr(L,name+'_r')
        f.argtypes=types; f.restype=ret
        return f
    init=fn('GEOS_init',[],P)
    finish=fn('GEOS_finish',[P],None)
    create=fn('GEOSWKTReader_create',[P],P)
    read=fn('GEOSWKTReader_read',[P,P,C.c_char_p],P)
    reader_free=fn('GEOSWKTReader_destroy',[P,P],None)
    binary_candidates=binary_candidates and all(hasattr(L,name) for name in (
        'GEOSWKBReader_create_r','GEOSWKBReader_read_r','GEOSWKBReader_destroy_r'))
    if binary_candidates:
        wkb_create=fn('GEOSWKBReader_create',[P],P)
        wkb_read=fn('GEOSWKBReader_read',[P,P,C.c_char_p,C.c_size_t],P)
        wkb_destroy=fn('GEOSWKBReader_destroy',[P,P],None)
        wkb_polygon=struct.Struct('<BIII10d') # little endian, polygon, one ring, five positions
    destroy=fn('GEOSGeom_destroy',[P,P],None)
    union=fn('GEOSUnaryUnion',[P,P],P)
    prepare=fn('GEOSPrepare',[P,P],P)
    prep_free=fn('GEOSPreparedGeom_destroy',[P,P],None)
    dist=fn('GEOSPreparedDistance',[P,P,P,C.POINTER(C.c_double)],C.c_int)
    ctx=init()
    if not ctx: raise RuntimeError('GEOS context failed')
    rd=source=area=prep=binary_rd=None
    def polygon(xy):
        # Close the ring with the identical first pair, without copying the
        # array or formatting that pair again. Keep the GEOS WKT proof path.
        points=[f'{a:.17g} {b:.17g}' for a,b in xy.tolist()]
        return '(('+','.join((*points,points[0]))+'))'
    try:
        rd=create(ctx)
        if not rd: raise RuntimeError('GEOS reader failed')
        if binary_candidates:
            binary_rd=wkb_create(ctx)
            if not binary_rd:raise RuntimeError('GEOS binary reader failed')
        # Contiguous non-free row runs have the same closed union as individual cells.
        rows=[]
        def bbox(a,b,c,d): return np.array([[a,b],[c,b],[c,d],[a,d]])
        for i,row in enumerate(~free):
            changes=np.flatnonzero(np.diff(np.r_[False,row,False]))
            yl=f'{oy+(h-i-1)*scale:.17g}'; yh=f'{oy+(h-i)*scale:.17g}'
            for a,b in changes.reshape(-1,2):
                xl=f'{ox+a*scale:.17g}'; xh=f'{ox+b*scale:.17g}'
                rows.append(f'POLYGON (({xl} {yl},{xh} {yl},{xh} {yh},{xl} {yh},{xl} {yl}))')
        source=read(ctx,rd,('GEOMETRYCOLLECTION ('+','.join(rows)+')').encode())
        if not source: raise RuntimeError('GEOS input failed')
        area=union(ctx,source)
        if not area: raise RuntimeError('GEOS union failed')
        prep=prepare(ctx,area)
        if not prep: raise RuntimeError('GEOS prepare failed')
        body=bbox(body_limits[0],body_limits[2],body_limits[1],body_limits[3])
        lower=np.array([ox,oy])
        edge=np.array([ox+w*scale,oy+h*scale])
        if map_yaw!=0.:
            map_origin=np.asarray(origin)
            cm,sm=math.cos(map_yaw),math.sin(map_yaw)
        def measure(x,psi):
            if map_yaw!=0.:
                dx,dy=x-map_origin
                x=np.array([cm*dx+sm*dy,-sm*dx+cm*dy])
                psi-=map_yaw
            c,s=math.cos(psi),math.sin(psi)
            xy=x+body@np.array([[c,s],[-s,c]])
            boundary=max(0.,min((xy-lower).min(),(edge-xy).min()))
            if boundary==0.:return 0.
            if binary_rd:
                packed=wkb_polygon.pack(1,3,1,5,*xy.ravel(),*xy[0])
                candidate=wkb_read(ctx,binary_rd,packed,len(packed))
            else:
                candidate=read(ctx,rd,('POLYGON '+polygon(xy)).encode())
            if not candidate: raise RuntimeError('GEOS candidate failed')
            value=C.c_double()
            try:
                if dist(ctx,prep,candidate,C.byref(value))!=1 or not math.isfinite(value.value) or value.value<0.:
                    raise RuntimeError('GEOS distance failed')
                return min(boundary,value.value)
            finally: destroy(ctx,candidate)

        def footprint(xy,yaw):
            if not active or threading.get_ident()!=owner:
                raise RuntimeError('distance session is closed or on wrong thread')
            x=np.asarray(xy,dtype=np.float64); y=np.asarray(yaw,dtype=np.float64)
            if (x.ndim!=2 or x.shape[1]!=2 or y.shape!=(len(x),) or
                not np.isfinite(x).all() or not np.isfinite(y).all() or
                np.any(np.abs(x)>1.e6) or np.any(np.abs(y)>1.e6)):
                raise PoseDomainError('pose outside verified metric domain')
            return np.fromiter((measure(p,a) for p,a in zip(x,y,strict=True)),
                               dtype=np.float64,count=len(x))
        active=True
        yield footprint
    finally:
        active=False
        if prep:prep_free(ctx,prep)
        if area:destroy(ctx,area)
        if source:destroy(ctx,source)
        if binary_rd:wkb_destroy(ctx,binary_rd)
        if rd:reader_free(ctx,rd)
        finish(ctx)
