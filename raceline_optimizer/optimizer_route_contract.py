"""Bind a user-selected closed route to independent native lap evidence.

This is not a wall, dynamics or Unity verifier. It adds finite physical gate
identity and deliberate travel direction after the unchanged source checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re

import numpy as np

SCHEMA = 'sdu-selected-map-route/v1'
_CERTIFICATE = 'sdu-native-map-route-proof/v1'
MAX_ROUTE_BYTES = 1 << 20
MAX_TRACE_TICKS = 100_001
_EPS = 1.e-8
_ID = re.compile(r'[a-f0-9]{64}\Z')
_DIRECTIONS = {'clockwise': -1, 'counterclockwise': 1}


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def _exact_local(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_file():
        raise ValueError('Route artifacts must be exact local regular files.')
    return path


@dataclass(frozen=True)
class MapRoute:
    xy: np.ndarray
    csv_sha256: str
    direction: str
    gates: tuple[tuple[float, ...], ...]

    @property
    def winding(self):
        return _DIRECTIONS[self.direction]

    @property
    def contract(self):
        return dict(schema=SCHEMA, csv_sha256=self.csv_sha256,
                    direction=self.direction, gates=[list(g) for g in self.gates])

    @property
    def sha256(self):
        return _hash(_canonical_json(self.contract))


def load_map_route(path, sha256, direction, gates):
    if (not isinstance(sha256, str) or not _ID.fullmatch(sha256)
            or not isinstance(direction, str) or direction not in _DIRECTIONS
            or not isinstance(gates, (tuple, list)) or not 4 <= len(gates) <= 8
            or any(not isinstance(g, (tuple, list)) or len(g) != 4
                   or any(type(v) not in (int, float) or not math.isfinite(v) for v in g)
                   for g in gates)):
        raise ValueError('A selected map route needs an exact digest, direction and physical gates.')
    normalized = tuple(tuple(float(v) for v in g) for g in gates)
    if any(not .01 < math.hypot(g[2]-g[0], g[3]-g[1]) <= 100 for g in normalized):
        raise ValueError('A route gate has invalid physical dimensions.')
    if len(set(normalized)) != len(normalized):
        raise ValueError('A route gate is repeated.')
    with _exact_local(path).open('rb') as stream:
        raw = stream.read(MAX_ROUTE_BYTES+1)
    if len(raw) > MAX_ROUTE_BYTES or _hash(raw) != sha256:
        raise ValueError('Selected map route bytes differ from the prepared input.')
    xy = np.loadtxt(io.BytesIO(raw), delimiter=',', ndmin=2)
    if (not 12 <= len(xy) <= 4096 or xy.shape[1] != 2 or not np.isfinite(xy).all()
            or np.max(np.abs(xy)) > 1.e6):
        raise ValueError('Invalid selected route coordinates.')
    if np.linalg.norm(xy[-1]-xy[0]) <= _EPS:
        xy = xy[:-1]
    if len(xy) < 12:
        raise ValueError('Selected route is too short to sample.')
    delta = np.roll(xy, -1, axis=0)-xy
    if np.any(np.linalg.norm(delta, axis=1) <= _EPS):
        raise ValueError('Selected route contains degenerate segments.')
    rel = xy-xy[0]
    area = float(np.sum(rel[:, 0]*np.roll(rel[:, 1], -1)-rel[:, 1]*np.roll(rel[:, 0], -1)))
    if not math.isfinite(area) or abs(area) < 1.e-5:
        raise ValueError('Selected map route has no unique orientation.')
    if area*_DIRECTIONS[direction] < 0:
        xy = xy[::-1].copy()
    else:
        xy = xy.copy()
    xy.setflags(write=False)
    return MapRoute(xy, sha256, direction, normalized)


def ordered_crossings(xy, gates):
    """Return one forward crossing per finite gate, in any cyclic phase.

    Crossings count only when the exact piecewise-linear path between
    native samples traverses the interior of a finite cross-section.
    An on-gate grazing/plateau, endpoint hit, reverse crossing, or
    unresolved phase at the first/last sample fails closed.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not 3 <= len(xy) <= MAX_TRACE_TICKS or not np.isfinite(xy).all():
        raise ValueError('Invalid physical trace for route crossings.')
    events = []
    for i, g in enumerate(gates):
        a = np.array(g[:2])
        d = np.array(g[2:])-a
        length = np.linalg.norm(d)
        rel = xy-a
        sides = (d[0]*rel[:, 1]-d[1]*rel[:, 0])/length
        along = (rel[:, 0]*d[0]+rel[:, 1]*d[1])/(length*length)
        endpoint_eps = _EPS/length
        zero = np.abs(sides) <= _EPS
        finite_line = (along >= -endpoint_eps) & (along <= 1.+endpoint_eps)
        finite_zero = np.flatnonzero(zero & finite_line)
        starts = np.flatnonzero((sides[:-1] < -_EPS) & (sides[1:] > _EPS)
                               | (sides[:-1] > _EPS) & (sides[1:] < -_EPS))
        per_gate = []
        for tick in starts:
            fraction = sides[tick]/(sides[tick]-sides[tick+1])
            gate_u = along[tick]+fraction*(along[tick+1]-along[tick])
            if not -endpoint_eps <= gate_u <= 1.+endpoint_eps:
                continue
            if (not endpoint_eps < gate_u < 1.-endpoint_eps) or sides[tick] > 0:
                raise ValueError('A physical trace hits a gate endpoint or crosses in reverse.')
            per_gate.append((float(tick)+float(fraction), int(tick), int(tick)+1, i))
        for tick in finite_zero:
            if (tick == 0 or tick == len(xy)-1 or zero[tick-1] or zero[tick+1]
                    or not (sides[tick-1] < -_EPS and sides[tick+1] > _EPS)
                    or not endpoint_eps < along[tick] < 1.-endpoint_eps):
                raise ValueError('A physical trace has an ambiguous gate touch or phase.')
            per_gate.append((float(tick), int(tick)-1, int(tick)+1, i))
        if len(per_gate) != 1:
            raise ValueError('A physical trace must cross every selected route gate exactly once.')
        events.extend(per_gate)
    events.sort()
    order = [e[3] for e in events]
    expected = [(order[0]+j) % len(gates) for j in range(len(gates))]
    if order != expected or any(b[0]-a[0] <= _EPS for a, b in zip(events, events[1:])):
        raise ValueError('A physical trace does not follow the selected order of route gates.')
    return [{'gate_index': i, 'lower_tick': lo, 'upper_tick': hi} for _, lo, hi, i in events]


def verify_native_trace(path, route, expected_samples):
    path = _exact_local(path)
    if path.stat().st_size > 64*1024*1024:
        raise ValueError('Native route trace exceeds the verification limit.')
    with np.load(path, allow_pickle=False) as archive:
        state = np.asarray(archive['state'])
        if (state.shape != (21, expected_samples) or not np.isfinite(state).all()
                or float(archive['dt_s']) != .001 or float(archive['command_dt_s']) != .025):
            raise ValueError('Native route trace does not contain the expected literal 1 ms trajectory.')
        yaw = float(state[2, -1]-state[2, 0])
        if round(yaw/(2*math.pi)) != route.winding:
            raise ValueError('Native route trace does not match the selected travel direction.')
        events = ordered_crossings(state[:2].T, route.gates)
    return dict(schema=_CERTIFICATE, status='passed', route_sha256=route.sha256,
                direction=route.direction, trace_sha256=_hash(path.read_bytes()),
                crossing_ticks=events, unity_validated=False)
