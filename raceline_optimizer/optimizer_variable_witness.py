"""Untrusted transport for variable-duration replay fixtures, not a certificate."""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
import re
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
from pathlib import Path

import numpy as np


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

    def tick_tape(self):
        return np.repeat(np.asarray(self.commands, dtype="<f8"), self.ticks, axis=0)

    def knot_ticks(self):
        return np.r_[0, np.cumsum(self.ticks, dtype=np.int64)]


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


def make_fixture(ticks, commands, knots, *, winding, map_sha256, route_sha256, model_sha256, scales):
    ticks = tuple(ticks)
    if not 2 <= len(ticks) <= 4096 or not all(isinstance(n, (int, np.integer))
            and not isinstance(n, (bool, np.bool_)) and 1 <= n <= 250 for n in ticks):
        raise ValueError("holds must be integer milliseconds in [1,250]")
    if sum(map(int,ticks))>100_000:
        raise ValueError("too many replay ticks")
    if not isinstance(winding, (int, np.integer)) or isinstance(winding, (bool, np.bool_)) or winding not in (-1, 1):
        raise ValueError("invalid winding")
    u = _finite(commands, (len(ticks), 2))
    if (abs(u[:, 0]) > .52359877559829887308).any() or ((u[:, 1] < .001) | (u[:, 1] > 1.)).any():
        raise ValueError("invalid steering or throttle")
    x = _finite(knots, (len(ticks) + 1, 21))
    s = _finite(scales, (21,))
    if (s <= 0.).any():
        raise ValueError("invalid native normalization scales")
    e = x[-1] - x[0]
    e[2] -= winding * 2. * np.pi
    if np.max(abs(e) / s) > 1.e-5:
        raise ValueError("supplied solver knots do not close with declared winding")
    return ReplayFixture(tuple(map(int, ticks)), tuple(map(tuple, u.tolist())), tuple(map(tuple, x.tolist())),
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


def load_fixture(path: Path, *, expected_map, expected_route, expected_model, expected_winding, scales):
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
        return _read_fixture(values, expected_map, expected_route, expected_model, expected_winding, scales)


def _read_fixture(rec, expected_map, expected_route, expected_model, expected_winding, scales):
    if len(rec) != len(KEYS) or set(rec) != KEYS:
        raise ValueError("unexpected or incomplete fixture")
    def scalar(name, kinds):
        field = rec[name]
        if field.shape != () or field.dtype.kind not in kinds:
            raise ValueError("invalid scalar")
        return field.item()
    if scalar("schema", "U") != SCHEMA:
        raise ValueError("invalid fixture schema")
    map_id, route_id, model_id = (scalar(name,"U") for name in ("map_sha256","route_sha256","model_sha256"))
    winding = scalar("winding", "iu")
    if map_id != _identity(expected_map) or route_id != _identity(expected_route) or model_id != _identity(expected_model) or winding != expected_winding:
        raise ValueError("map, model or route identity mismatch")
    if rec["ticks"].ndim != 1 or rec["ticks"].dtype.kind not in "iu":
        raise ValueError("invalid tick array")
    return make_fixture(rec["ticks"], rec["commands"], rec["knots"], winding=winding,
                        map_sha256=map_id, route_sha256=route_id, model_sha256=model_id, scales=scales)


def save_fixture(path: Path, record: ReplayFixture, *, scales):
    record = make_fixture(record.ticks, record.commands, record.knots, winding=record.winding,
                          map_sha256=record.map_sha256, route_sha256=record.route_sha256, model_sha256=record.model_sha256, scales=scales)
    with path.open("xb") as fd:
        np.savez(fd, schema=SCHEMA, ticks=record.ticks, commands=record.commands, knots=record.knots,
                 winding=record.winding, map_sha256=record.map_sha256, route_sha256=record.route_sha256, model_sha256=record.model_sha256)
