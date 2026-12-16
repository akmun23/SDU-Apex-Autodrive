"""Independent distance from the complete car footprint to closed nonfree cells."""
import ctypes as C
from ctypes.util import find_library
from contextlib import contextmanager
import math
import struct
import threading
import numpy as np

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
        return '(('+','.join(f'{a:.17g} {b:.17g}' for a,b in np.vstack((xy,xy[:1])))+'))'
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
            yl=oy+(h-i-1)*scale; yh=oy+(h-i)*scale
            for a,b in changes.reshape(-1,2):
                rows.append('POLYGON '+polygon(bbox(ox+a*scale,yl,ox+b*scale,yh)))
        source=read(ctx,rd,('GEOMETRYCOLLECTION ('+','.join(rows)+')').encode())
        if not source: raise RuntimeError('GEOS input failed')
        area=union(ctx,source)
        if not area: raise RuntimeError('GEOS union failed')
        prep=prepare(ctx,area)
        if not prep: raise RuntimeError('GEOS prepare failed')
        body=bbox(body_limits[0],body_limits[2],body_limits[1],body_limits[3])
        edge=np.array([ox+w*scale,oy+h*scale])
        def measure(x,psi):
            if map_yaw!=0.:
                cm,sm=math.cos(map_yaw),math.sin(map_yaw)
                dx,dy=x-np.asarray(origin)
                x=np.array([cm*dx+sm*dy,-sm*dx+cm*dy])
                psi-=map_yaw
            c,s=math.cos(psi),math.sin(psi)
            xy=x+body@np.array([[c,s],[-s,c]])
            boundary=max(0.,min((xy-[ox,oy]).min(),(edge-xy).min()))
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
