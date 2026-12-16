"""Fresh unreset 1 ms native verification for integer-duration raceline witnesses."""
from dataclasses import dataclass
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np

from command_ocp import production_command_library
from map_track import MapGrid,_FOOTPRINT_LOCAL
from optimizer_map_routes import decode_pgm,prepare_map
from optimizer_route_contract import MapRoute,ordered_crossings
from optimizer_periodic_replay import audit,SCALES,Sample
from optimizer_closed_cells import IndexedRoad
from optimizer_geos_footprint import geos_footprint_session
from optimizer_variable_witness import make_fixture
from plant_library import _CInput,_COutput


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class MapAuthority:
    grid: MapGrid
    route: MapRoute
    map_digest: str


def prepare_authority(image, metadata, *, direction, selected_route_id=None):
    """Require one deliberate directed route, never pick fastest winding."""
    if direction!='clockwise':
        raise ValueError('this native orbit pilot has only been qualified clockwise')
    data=prepare_map(Path(image).read_bytes(),Path(metadata).read_bytes())
    possible=[r for r in data.routes if selected_route_id is None or r.id==selected_route_id]
    if data.route_error or len(possible)!=1:
        raise ValueError(data.route_error or 'an unambiguous selected route is required')
    import io
    r=possible[0]
    xy=np.loadtxt(io.BytesIO(r.xy_csv),delimiter=',',ndmin=2)
    xy.setflags(write=False)
    signed=MapRoute(xy,_digest(r.xy_csv),direction,tuple(tuple(map(float,g)) for g in r.gates))
    # Reuse the canonical immutable bytes that were used to derive the route:
    # no second file read between route identity and closed-cell proof.
    from scipy import ndimage
    pixels,_=decode_pgm(data.pgm)
    cfg=json.loads(data.yaml)
    free=pixels>=192
    free[[0,-1]]=False;free[:,[0,-1]]=False
    pose=cfg['origin']
    resolution=float(cfg['resolution'])
    origin=np.asarray(pose[:2],dtype=float)
    clearance=ndimage.distance_transform_edt(free)*resolution
    for field in (pixels,free,origin,clearance):field.setflags(write=False)
    frame=MapGrid(pixels,free,resolution,origin,float(pose[2]),clearance)
    return MapAuthority(frame,signed,_digest(data.pgm+b'\0'+data.yaml))


class NativeOrbit:
    def __init__(self,repo,cache):
        self.library,self.digest=production_command_library(repo,cache)
        lib=C.CDLL(str(self.library))
        self._step=lib.unity_source_plant_step_c
        self._step.argtypes=[C.POINTER(_CInput),C.c_double,C.POINTER(_COutput)]
        self._step.restype=C.c_int
        self._align=lib.unity_source_plant_reconcile_suspension_jounce_c
        self._align.argtypes=[C.POINTER(C.c_double),C.POINTER(C.c_int)]
        self._align.restype=C.c_int

    def initial_state(self,speed,rack,radius):
        if not (np.isfinite([speed,rack,radius]).all() and radius>0
                and .35<=speed<=16. and abs(rack)<=.52359877559829887308):
            raise ValueError('unphysical initial state')
        inp=_CInput()
        inp.state[0]=speed
        inp.state[3:7]=[speed/radius]*4
        inp.state[7]=.00464804098
        inp.state[13]=rack
        flag=C.c_int()
        if self._align(inp.state,C.byref(flag))!=1 or flag.value!=1:
            raise RuntimeError('initial suspension geometry')
        return 0.,0.,0.,*inp.state[:18]

    def _spawn(self,x):
        import math
        inp=_CInput()
        inp.state[:18]=x[3:]
        inp.suspension_history_initialized=1
        out=_COutput()
        X,Y,psi=x[:3]
        def step(u):
            nonlocal X,Y,psi
            inp.steering_target_rad,inp.throttle_normalized=u
            if self._step(C.byref(inp),.001,C.byref(out))!=1:
                raise RuntimeError('production plant declined a literal 1 ms transition')
            c,s=math.cos(psi),math.sin(psi)
            dx,dy=out.integrated_body_forward_displacement_m,out.integrated_body_lateral_displacement_m
            X,Y=X+c*dx-s*dy,Y+s*dx+c*dy
            psi+=out.integrated_yaw_delta_rad
            inp.state[:]=out.state[:]
            inp.wheel_rotation_angle_rad[:]=out.wheel_rotation_angle_rad[:]
            inp.suspension_history_initialized=out.suspension_history_initialized
            return Sample((X,Y,psi,*inp.state[:18]),tuple(inp.state[18:]),
                          inp.suspension_history_initialized,tuple(inp.wheel_rotation_angle_rad),
                          tuple(out.lateral_slip[2:4]))
        return step

    def prove(self, record, authority, *, poll=lambda:None):
        route=authority.route
        if (record.map_sha256!=authority.map_digest or record.route_sha256!=route.sha256
                or record.model_sha256!=self.digest or record.winding!=route.winding):
            raise ValueError('witness is from a different declared map, route, or native plant')
        clean=make_fixture(record.ticks,record.commands,record.knots,winding=route.winding,
                           map_sha256=authority.map_digest,route_sha256=route.sha256,
                           model_sha256=self.digest,scales=SCALES)
        motion,trace=audit(clean.knots,clean.commands,clean.ticks,route.winding,self._spawn,poll=poll)
        x=np.asarray(trace)
        events=ordered_crossings(x[:,:2],route.gates)
        if sorted(e['gate_index'] for e in events)!=list(range(len(route.gates))):
            raise ValueError('physical route gates')
        grid=authority.grid
        lo,hi=_FOOTPRINT_LOCAL.min(axis=0),_FOOTPRINT_LOCAL.max(axis=0)
        body=float(lo[0]),float(hi[0]),float(lo[1]),float(hi[1])
        h,w=grid.image.shape
        ii,jj=np.where(~grid.free)
        occupied=tuple((int(j),h-1-int(i)) for i,j in zip(ii,jj,strict=True))
        sat=IndexedRoad(w,h,grid.resolution,grid.origin,grid.yaw,occupied,body)
        batch=[];scalar=[]
        with geos_footprint_session(grid.free,grid.resolution,grid.origin,grid.yaw,body) as geos:
            for start in range(0,len(x),128):
                poll()
                z=x[start:start+128]
                batch.extend(geos(z[:,:2],z[:,2]))
                scalar.extend(sat.footprint(z[:,:2],z[:,2]))
        if (not np.isfinite([batch,scalar]).all() or
                np.max(np.abs(np.asarray(batch)-scalar))>=1.e-10):
            raise ValueError('independent footprint implementations disagree')
        minimum=float(np.min(np.minimum(batch,scalar)))
        if minimum<=.050+1.e-9:
            raise ValueError('literal 50 mm proof required')
        return dict(motion=motion,gates=events,trace=x,minimum_m=minimum,
                    extra_mm=(minimum-.050)*1000,lap_s=sum(clean.ticks)*.001)
