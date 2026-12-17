"""Whole-tick shooting arithmetic, full-periodicity audit and untrusted replay-fixture transport.

No map, plant, acceptance/rejection of a race line or 40 Hz conversion here.
A fixture is a transport format, not a certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np


def need(ok,message):
    if not ok: raise ValueError(message)

SCALES=(1.,1.,1.,2.,1.,2.,150.,150.,150.,150.,.02,1.,.12,2.,.1,2.,.35,.04,.04,.04,.04)
STEER_MAX=.52359877559829887308
TOL=1.e-5

def literal_ticks(ticks):
    ticks = tuple(ticks)
    if not 2 <= len(ticks) <= 4096 or not all(isinstance(n, (int, np.integer))
            and not isinstance(n, (bool, np.bool_)) and 1 <= n <= 250 for n in ticks):
        raise ValueError("holds must be integer milliseconds in [1,250]")
    ticks = tuple(map(int, ticks))
    if sum(ticks) > 100_000:
        raise ValueError("too many replay ticks")
    return ticks


def state(x):
    x=tuple(map(float,x))
    need(len(x)==21 and all(map(math.isfinite,x)),'state')
    need(.35<=x[3]<=16. and abs(x[10])<=.1 and abs(x[12])<=math.pi/3 and
         abs(x[14])<=math.pi/3 and abs(x[16])<=STEER_MAX,'physical or numerical domain')
    return x

def command(u):
    v=tuple(map(float,u))
    need(len(v)==2 and abs(v[0])<=STEER_MAX and .001<=v[1]<=1.,'command')
    return v

def defect(x,z,winding=0):
    return max(abs(a-b-(math.tau*winding if i==2 else 0.))/s
               for i,(a,b,s) in enumerate(zip(x,z,SCALES,strict=True)))

@dataclass(frozen=True)
class Sample:
    x:tuple
    sticky:tuple
    suspension_initialized:int
    wheels:tuple
    rear:tuple

def audit(states,commands,ticks,winding,spawn,*,poll):
    """Observe all 21 evolving coordinates and timer invariants.
    spawn(x0) returns a callable step(u) advancing one source millisecond.
    It is created ONCE for the unreset trajectory; the other calls are
    separate local defect checks. No certifiable map result from this API.
    """
    X=tuple(map(state,states))
    U=tuple(map(command,commands))
    N=tuple(ticks)
    need(all(type(n) is int and 1<=n<=250 for n in N), "duration")
    need(type(winding) is int and winding in (-1,1) and len(X)==len(U)+1
         and len(U)==len(N)>=2,'orbit')
    seam=defect(X[-1],X[0],winding)
    need(seam<=TOL and sum(N)<=100_000,'shooting seam or timing domain')
    def sample(step,u):
        v=step(u)
        need(v.suspension_initialized==1 and tuple(v.sticky)==(0.,)*8 and len(v.wheels)==4 and
             len(v.rear)==2 and all(map(math.isfinite,(*v.wheels,*v.rear))),'invalid suspension, wheel or slip state')
        return state(v.x)
    local=motion=0.
    for j,(u,n) in enumerate(zip(U,N,strict=True)):
        if j%16==0:poll()
        F=spawn(X[j])
        for _ in range(n):last=sample(F,u)
        local=max(local,defect(last,X[j+1]))
    need(local<=TOL,'local defect')
    F=spawn(X[0])
    trace=[X[0]]
    for j,(u,n) in enumerate(zip(U,N,strict=True)):
        if j%16==0:poll()
        for _ in range(n):trace.append(sample(F,u))
        here=trace[-1]
        motion=max(motion,math.dist(here[:2],X[j+1][:2]))
    need(motion<=.05,'recursive XY')
    unreset=defect(trace[-1],X[0],winding)
    need(unreset<=TOL,'recursive seam')
    need(len(trace)==1+sum(N),'wrong clock')
    return trace


SCHEMA = "variable-command-knot-fixture/v1"
KEYS = frozenset(("schema", "ticks", "commands", "knots", "winding", "map_sha256", "route_sha256", "model_sha256"))


@dataclass(frozen=True)
class ReplayFixture:
    ticks: tuple[int, ...]
    commands: tuple[tuple[float, float], ...]
    knots: tuple[tuple[float, ...], ...]
    winding: int
    map_sha256: str
    route_sha256: str
    model_sha256: str


def _identity(value):
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise ValueError("invalid digest")
    return value


def _finite(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf":
        raise ValueError("invalid numeric array shape/type")
    a = np.asarray(a, dtype="<f8")
    if not np.isfinite(a).all():
        raise ValueError("nonfinite numeric array")
    return a


def make_fixture(ticks, commands, knots, *, winding, map_sha256, route_sha256, model_sha256):
    ticks = literal_ticks(ticks)
    if not isinstance(winding, (int, np.integer)) or isinstance(winding, (bool, np.bool_)) or winding not in (-1, 1):
        raise ValueError("invalid winding")
    u = _finite(commands, (len(ticks), 2))
    if (abs(u[:, 0]) > STEER_MAX).any() or ((u[:, 1] < .001) | (u[:, 1] > 1.)).any():
        raise ValueError("invalid steering or throttle")
    x = _finite(knots, (len(ticks) + 1, 21))
    e = x[-1] - x[0]
    e[2] -= winding * 2. * np.pi
    if np.max(abs(e) / SCALES) > TOL:
        raise ValueError("supplied solver knots do not close with declared winding")
    return ReplayFixture(ticks, tuple(map(tuple, u.tolist())), tuple(map(tuple, x.tolist())),
                         int(winding), _identity(map_sha256), _identity(route_sha256), _identity(model_sha256))


def _bounded_npy(archive, member):
    name=member.filename.removesuffix('.npy')
    if member.flag_bits & 1 or member.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
        raise ValueError('unsupported member compression')
    with archive.open(member) as raw:
        data=raw.read(member.file_size+1)
    stream=io.BytesIO(data)
    form=np.lib.format
    reader={(1,0):form.read_array_header_1_0,(2,0):form.read_array_header_2_0}.get(form.read_magic(stream))
    if reader is None:
        raise ValueError('unsupported array header')
    shape, _, dtype=reader(stream,max_header_size=1024)
    if name in ('ticks','knots','commands'):
        dims=1 if name=='ticks' else 2
        if (len(shape)!=dims or not 2<=shape[0]<=4096+int(name=='knots')
                or (dims==2 and shape[1]!=(21 if name=='knots' else 2))
                or dtype.kind not in ('iu' if name=='ticks' else 'f') or dtype.itemsize not in (4,8)):
            raise ValueError('variable witness array type or extent')
    elif (shape or dtype.kind not in ('iu' if name=='winding' else 'U') or
          not 1<=dtype.itemsize<=(8 if name=='winding' else 256)):
        raise ValueError('variable witness scalar')
    if stream.tell()+math.prod(shape)*dtype.itemsize!=len(data):
        raise ValueError('declared array payload length differs from data')
    stream.seek(0)
    return np.load(stream,allow_pickle=False,max_header_size=1024)


def load_fixture(path: Path, *, expected_map, expected_route, expected_model, expected_winding):
    with path.open('rb') as stream:
        if stream.seek(0,2)>2_000_000:
            raise ValueError("replay archive exceeds byte limit")
        stream.seek(0)
        with ZipFile(stream) as archive:
            members=archive.infolist()
            if (len(members)!=len(KEYS) or {i.filename for i in members}!={k+'.npy' for k in KEYS}
                    or sum(i.file_size for i in members)>2_000_000):
                raise ValueError("replay member limits")
            values={m.filename.removesuffix('.npy'):_bounded_npy(archive,m) for m in members}
    if values["schema"].item() != SCHEMA:
        raise ValueError("invalid fixture schema")
    map_id, route_id, model_id = (values[name].item() for name in ("map_sha256","route_sha256","model_sha256"))
    winding = values["winding"].item()
    if (map_id != expected_map or route_id != expected_route or model_id != expected_model
            or winding != expected_winding):
        raise ValueError("map, model or route identity mismatch")
    return make_fixture(values["ticks"], values["commands"], values["knots"], winding=winding,
                        map_sha256=map_id, route_sha256=route_id, model_sha256=model_id)


def save_fixture(path: Path, record: ReplayFixture):
    record = make_fixture(record.ticks, record.commands, record.knots, winding=record.winding,
                          map_sha256=record.map_sha256, route_sha256=record.route_sha256, model_sha256=record.model_sha256)
    with path.open("xb") as fd:
        np.savez(fd, schema=SCHEMA, ticks=record.ticks, commands=record.commands, knots=record.knots,
                 winding=record.winding, map_sha256=record.map_sha256, route_sha256=record.route_sha256, model_sha256=record.model_sha256)


def publish_new(path, write):
    """Write and sync a private sibling, then expose it under the final name."""
    with TemporaryDirectory(prefix='.optimizer-publish-', dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        write(temporary)
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        os.link(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
