"""Build the production MPC vehicle plant, load it through its C ABI and replay witnesses on it.

Fresh unreset 1 ms native verification for integer-duration raceline witnesses.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from raceline_optimizer.track.authority import BODY_LIMITS, check_crossings
from raceline_optimizer.track.footprint import IndexedRoad, geos_footprint_session
from raceline_optimizer.verify.replay import STEER_MAX, Sample, audit, make_fixture


SOURCE_PLANT_STATE_SIZE = 26  # Must match UNITY_SOURCE_PLANT_STATE_SIZE in unity_source_plant_c.h.


def production_command_library(repo: Path, build: Path):
    """Build the native plant and literal prefix ABI and return its path and source digest."""
    repo, build = Path(repo).resolve(), Path(build).resolve()
    files = [repo/'f1tenth_mpc/src/unity_source_plant.cpp',
             repo/'f1tenth_mpc/src/unity_source_plant_c.cpp',
             repo/'f1tenth_mpc/include/unity_source_plant.hpp',
             repo/'f1tenth_mpc/include/unity_source_plant_c.h',
             Path(__file__).with_name('kernel.cpp')]
    compiler = subprocess.check_output(['g++', '--version'])
    digest = hashlib.sha256(compiler+b'-O3 -ffp-contract=off')
    for path in files: digest.update(path.read_bytes())
    build.mkdir(parents=True, exist_ok=True)
    library = build/f'optimizer_{digest.hexdigest()[:20]}.so'
    if not library.exists():
        temporary = library.with_suffix(f'.{os.getpid()}.tmp.so')
        subprocess.run(['g++', '-std=c++17', '-O3', '-DNDEBUG',
            '-ffp-contract=off', '-shared', '-fPIC',
            '-I'+str(repo/'f1tenth_mpc/include'),
            str(files[0]), str(files[1]), str(files[4]), '-o', str(temporary)], check=True)
        os.replace(temporary, library)
    return library, digest.hexdigest()


class _CInput(C.Structure):
    # Exact field order and dimensions from UnitySourcePlantInputC in
    # unity_source_plant_c.h. Truncating state shifts every following member.
    _fields_=[('state',C.c_double*SOURCE_PLANT_STATE_SIZE),
              ('wheel_rotation_angle_rad',C.c_double*4),
              ('steering_target_rad',C.c_double),
              ('throttle_normalized',C.c_double),
              ('suspension_history_initialized',C.c_int)]


class _COutput(C.Structure):
    # Exact UnitySourcePlantOutputC layout. The C function writes the complete
    # structure even when the replay consumes only some fields.
    _fields_=[('state',C.c_double*SOURCE_PLANT_STATE_SIZE),
              ('integrated_body_forward_displacement_m',C.c_double),
              ('integrated_body_lateral_displacement_m',C.c_double),
              ('integrated_yaw_delta_rad',C.c_double),
              ('wheel_rotation_angle_rad',C.c_double*4),
              ('suspension_history_initialized',C.c_int),
              ('longitudinal_slip',C.c_double*4),
              ('maximum_positive_longitudinal_slip',C.c_double*4),
              ('maximum_grip_loss',C.c_double*4),
              ('lateral_slip',C.c_double*4),
              ('normal_load_n',C.c_double*4),
              ('suspension_force_n',C.c_double*4),
              ('suspension_jounce_rate_mps',C.c_double*4),
              ('tire_longitudinal_force_n',C.c_double*4),
              ('tire_lateral_force_n',C.c_double*4),
              ('longitudinal_acceleration_mps2',C.c_double),
              ('lateral_acceleration_mps2',C.c_double),
              ('yaw_acceleration_radps2',C.c_double)]


def _distance_quantile(clearance, lengths, fraction):
    """Quantile of the piecewise-linear interpolant, weighted by arc length."""
    start = clearance[:-1]
    end = clearance[1:]
    low = np.minimum(start, end)
    high = np.maximum(start, end)
    width = high - low
    nonconstant = width > 0.
    lo, hi = float(np.min(clearance)), float(np.max(clearance))
    target = float(lengths.sum()) * fraction
    for _ in range(40):
        level = (lo + hi) * .5
        portions = (level >= low).astype(float)
        portions[nonconstant] = np.clip(
            (level - low[nonconstant]) / width[nonconstant], 0., 1.)
        if float(lengths @ portions) < target:
            lo = level
        else:
            hi = level
    return hi


def clearance_profile(xy, extra_mm, gate_events):
    """Return canonical 0→1…3→0 sector statistics from verified replay data.

    The full 1 ms trace retains both endpoints. Interpolated gate boundaries
    partition its polyline exactly, including the sector that straddles the
    replay seam. Distance weighting does not reward dwelling on a roomy spot.
    Interpolated clearance is used only for statistics, never for proof.
    """
    xy = np.asarray(xy, dtype=float)
    extra = np.asarray(extra_mm, dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or extra.shape != (len(xy),) or len(xy) < 3
            or not np.isfinite(xy).all() or not np.isfinite(extra).all()):
        raise ValueError('invalid clearance trace')
    n = len(xy) - 1
    samples = np.arange(n+1)
    if len(gate_events) != 4 or {idx for _, idx in gate_events} != set(range(4)):
        raise ValueError('invalid clearance profile gates')
    ticks = [float(tick) for tick, _ in gate_events]
    if (not np.isfinite(ticks).all() or not 0 <= ticks[0] < ticks[-1] < n
            or any(t1 >= t2 for t1, t2 in zip(ticks, ticks[1:]))
            or any(j != (i+1) % 4 for (_, i), (_, j) in zip(gate_events, gate_events[1:]))):
        raise ValueError('invalid signed clearance profile order')
    start = dict((idx, tick) for tick, idx in gate_events)
    sectors = []
    for idx in range(4):
        begin = start[idx]
        end = start[(idx+1) % 4]
        if end <= begin:
            end += n
        # Treat both physical seam endpoints as samples, not an interpolated
        # spatial shortcut (unreset proof permits a small closure tolerance).
        pieces = [(begin, min(end, n))]
        if end > n:
            pieces.append((0., end-n))
        distances = []
        values = []
        for left, right in pieces:
            at = np.r_[left, np.arange(np.floor(left)+1, right), right]
            points = np.column_stack([np.interp(at, samples, col) for col in xy.T])
            dist = np.linalg.norm(np.diff(points, axis=0), axis=1)
            margin = np.interp(at, samples, extra)
            distances.extend(dist)
            values.append(margin)
        length = float(np.sum(distances))
        if length <= 0. or not np.isfinite(length):
            raise ValueError('stationary clearance profile sector')
        def quantile(fraction):
            if len(values) == 1:
                return _distance_quantile(values[0], np.asarray(distances), fraction)
            # Zero-length bridge keeps the two seam samples without adding a
            # fictitious distance or changing their quantile weights.
            union = np.concatenate(values)
            split = np.insert(distances, len(values[0])-1, 0.)
            return _distance_quantile(union, split, fraction)
        sectors.append(dict(sector=idx, length_m=length,
                            min_mm=float(min(np.min(v) for v in values)),
                            p10_mm=quantile(.10), p25_mm=quantile(.25),
                            median_mm=quantile(.50)))
    return dict(sectors=sectors,
                mean_sector_p10_mm=float(np.mean([s['p10_mm'] for s in sectors])))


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
