"""Identity and ordered physical crossings of a signed map route."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np

SCHEMA = 'sdu-selected-map-route/v1'
MAX_TRACE_TICKS = 100_001
_EPS = 1.e-8


@dataclass(frozen=True)
class MapRoute:
    xy: np.ndarray
    csv_sha256: str
    gates: tuple[tuple[float, ...], ...]
    winding: int = -1

    def __post_init__(self):
        if type(self.winding) is not int or self.winding not in (-1, 1):
            raise ValueError('invalid route winding')

    @property
    def sha256(self):
        contract = dict(schema=SCHEMA, csv_sha256=self.csv_sha256,
                        direction='clockwise' if self.winding==-1 else 'counterclockwise',
                        gates=self.gates)
        raw = json.dumps(contract, sort_keys=True, allow_nan=False, separators=(',', ':'))
        return hashlib.sha256(raw.encode()).hexdigest()


def check_crossings(xy, gates):
    """Require and return one forward crossing per finite gate in cyclic order.

    Crossings count only when the exact piecewise-linear path between
    native samples traverses the interior of a finite cross-section.
    An on-gate grazing/plateau, endpoint hit, reverse crossing, or
    unresolved phase at the first/last sample fails closed. Returned
    (fractional tick, gate index) events are in chronological order.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not 3 <= len(xy) <= MAX_TRACE_TICKS or not np.isfinite(xy).all():
        raise ValueError('Invalid physical trace for route crossings.')
    if len(gates) != 4:
        raise ValueError("Four physical route gates are required.")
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
            per_gate.append((float(tick)+float(fraction), i))
        for tick in finite_zero:
            if (tick == 0 or tick == len(xy)-1 or zero[tick-1] or zero[tick+1]
                    or not (sides[tick-1] < -_EPS and sides[tick+1] > _EPS)
                    or not endpoint_eps < along[tick] < 1.-endpoint_eps):
                raise ValueError('A physical trace has an ambiguous gate touch or phase.')
            per_gate.append((float(tick), i))
        if len(per_gate) != 1:
            raise ValueError('A physical trace must cross every selected route gate exactly once.')
        events.extend(per_gate)
    events.sort()
    order = [e[1] for e in events]
    expected = [(order[0]+j) % len(gates) for j in range(len(gates))]
    if order != expected or any(b[0]-a[0] <= _EPS for a, b in zip(events, events[1:])):
        raise ValueError('A physical trace does not follow the selected order of route gates.')
    return tuple(events)
