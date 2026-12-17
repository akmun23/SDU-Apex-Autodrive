"""Fresh unreset 1 ms native verification for integer-duration raceline witnesses."""
import ctypes as C
import numpy as np

from map_track import BODY_LIMITS
from optimizer_route_contract import check_crossings
from optimizer_clearance_profile import clearance_profile
from optimizer_periodic_replay import STEER_MAX, Sample, audit
from optimizer_closed_cells import IndexedRoad
from optimizer_geos_footprint import geos_footprint_session
from optimizer_variable_witness import make_fixture
from plant_library import _CInput, _COutput, production_command_library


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
                and .35<=speed<=16. and abs(rack)<=STEER_MAX):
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

    def prove(self, record, authority, *, poll):
        route=authority.route
        if (record.map_sha256!=authority.map_digest or record.route_sha256!=route.sha256
                or record.model_sha256!=self.digest or record.winding!=route.winding):
            raise ValueError('witness is from a different declared map, route, or native plant')
        clean=make_fixture(record.ticks,record.commands,record.knots,winding=route.winding,
                           map_sha256=authority.map_digest,route_sha256=route.sha256,
                           model_sha256=self.digest)
        trace=audit(clean.knots,clean.commands,clean.ticks,route.winding,self._spawn,poll=poll)
        x=np.asarray(trace)
        events=check_crossings(x[:,:2],route.gates)
        grid=authority.grid
        sat=IndexedRoad(grid,BODY_LIMITS)
        batch=[];scalar=[]
        with geos_footprint_session(grid.free,grid.resolution,grid.origin,grid.yaw,BODY_LIMITS) as geos:
            for start in range(0,len(x),128):
                poll()
                z=x[start:start+128]
                batch.extend(geos(z[:,:2],z[:,2]))
                scalar.extend(sat.footprint(z[:,:2],z[:,2]))
        if (not np.isfinite([batch,scalar]).all() or
                np.max(np.abs(np.asarray(batch)-scalar))>=1.e-10):
            raise ValueError('independent footprint implementations disagree')
        clearance=np.minimum(batch,scalar)
        minimum=float(np.min(clearance))
        if minimum<=.050+1.e-9:
            raise ValueError('literal 50 mm proof required')
        extra=(clearance-.050)*1000
        extra.setflags(write=False)
        profile=clearance_profile(x[:,:2],extra,events)
        return dict(trace=x,extra_mm=(minimum-.050)*1000,lap_s=sum(clean.ticks)*.001,
                    clearance_extra_mm=extra,gate_events=events,clearance_profile=profile)
