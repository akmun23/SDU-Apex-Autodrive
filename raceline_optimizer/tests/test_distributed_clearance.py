from contextlib import contextmanager
import json
from types import SimpleNamespace

import numpy as np
import pytest

from optimizer_clearance_profile import clearance_profile
import optimizer_native_orbit as native
from optimizer_variable_shooting import UNIT, cycle, projection, residual_vector, wall_rows


XY = np.array([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2],
               [1, 2], [0, 2], [0, 1], [0, 0]], dtype=float)
EVENTS = ((.40, 0), (2.40, 1), (4.40, 2), (6.40, 3))


def test_distributed_clearance_distinguishes_laps_with_same_minimum():
    first = np.array([4., 1., 5., 5., 5., 5., 5., 5., 4.])
    wider = first.copy()
    wider[3:6] += 5.
    p, q = (clearance_profile(XY, c, EVENTS) for c in (first, wider))
    assert min(s['min_mm'] for s in p['sectors']) == min(s['min_mm'] for s in q['sectors']) == 1.
    assert q['sectors'][2]['p10_mm'] > p['sectors'][2]['p10_mm']
    assert q['mean_sector_p10_mm'] > p['mean_sector_p10_mm']
    json.dumps(q, allow_nan=False)


def test_clearance_profile_is_invariant_to_start_phase_and_dwell_time():
    c = np.array([4., 1., 5., 5., 3., 5., 7., 8., 4.])
    p = clearance_profile(XY, c, EVENTS)
    phase = 3
    rot = lambda x: np.roll(x[:-1], -phase, axis=0)
    xy2 = np.vstack((rot(XY), rot(XY)[0]))
    c2 = np.r_[rot(c), rot(c)[0]]
    ev2 = sorted(((t-phase) % 8, j) for t, j in EVENTS)
    rotated = clearance_profile(xy2, c2, ev2)
    assert p['mean_sector_p10_mm'] == pytest.approx(rotated['mean_sector_p10_mm'])
    repetitions = 20
    xy3 = np.concatenate((XY[:3], np.repeat(XY[2:3], repetitions, axis=0), XY[3:]))
    c3 = np.r_[c[:3], np.repeat(c[2], repetitions), c[3:]]
    ev3 = [(t + (repetitions if t > 2. else 0.), j) for t, j in EVENTS]
    assert p['mean_sector_p10_mm'] == pytest.approx(clearance_profile(xy3, c3, ev3)['mean_sector_p10_mm'])


def test_per_hold_wall_rows_use_exact_same_active_order_as_residual():
    z = np.zeros((2, 23))
    y = np.zeros((2, 33))
    d = np.zeros((2, 33, 23))
    y[:, 0] = .052
    y[:, 21::3] = .052
    d[:, 0, 0] = 1.
    d[:, 21::3, 0] = 1.
    road = SimpleNamespace(footprint=lambda xy, yaw: xy[:, 0])
    c = np.full(10, .052)
    vector_guide = np.repeat([.05, .054], 5)
    errors = residual_vector(z[:, :21], c, vector_guide)
    assert errors.shape == (47,)
    assert errors[-5:] == pytest.approx([-.2] * 5)
    A = wall_rows(d, y, c, road, vector_guide).toarray()
    assert A.shape == (5, 46)
    assert A[:, 23] == pytest.approx([UNIT[0]/.01]*5)
    assert np.count_nonzero(A) == 5


def test_distributed_guide_is_soft_but_not_ignored_for_exact_input():
    z = np.zeros((2, 23)); z[:, 3] = 1.; z[:, 22] = .25
    def output(q):
        y = np.zeros((2, 33))
        y[:, :21] = cycle(q, -1)[1:]
        return y
    model = SimpleNamespace(run=output)
    road = SimpleNamespace(winding=-1, footprint=lambda xy, yaw: np.full(len(xy), .052))
    kwargs = dict(poll=lambda: None, reserve=lambda: True)
    _, ordinary = projection(z, model, road, **kwargs)
    _, distributed = projection(z, model, road, **kwargs, wall_guide_by_hold=[.053, .05])
    assert ordinary['solver'] == 'target local residual'
    assert distributed['solver'] == 'proof reserve' and distributed['last_defect'] == 0.
    with pytest.raises(ValueError, match='conflicting'):
        projection(z, model, road, **kwargs, wall_guide_by_hold=[.053, .05], clearance_goal=.051)
    with pytest.raises(ValueError, match='invalid per-hold'):
        projection(z, model, road, **kwargs, wall_guide_by_hold=[.049, .05])


def test_native_proof_floor_still_rejects_tick_zero_before_reporting(monkeypatch):
    x = np.zeros((len(XY), 21))
    x[:, :2] = XY
    v = SimpleNamespace(map_sha256='map', route_sha256='route', model_sha256='plant',
                        winding=-1, knots=x, commands=(), ticks=(1,)*8)
    grid = SimpleNamespace(free=None, resolution=.05, origin=(0, 0), yaw=0.)
    authority = SimpleNamespace(map_digest='map', route=SimpleNamespace(gates=(), sha256='route', winding=-1), grid=grid)
    plant = native.NativeOrbit.__new__(native.NativeOrbit)
    plant.digest = 'plant'
    margin = np.full(len(XY), .055)
    @contextmanager
    def geos(*args, **kwargs):
        yield lambda *args: margin
    monkeypatch.setattr(native, 'audit', lambda *args, **kwargs: x)
    monkeypatch.setattr(native, 'check_crossings', lambda *args: EVENTS)
    monkeypatch.setattr(native, 'make_fixture', lambda *args, **kwargs: v)
    monkeypatch.setattr(native, 'geos_footprint_session', geos)
    monkeypatch.setattr(native, 'IndexedRoad', lambda *args: SimpleNamespace(footprint=lambda *args: margin))
    margin[0] = .049999
    with pytest.raises(ValueError, match='literal 50 mm'):
        plant.prove(v, authority, poll=lambda: None)
    margin[0] = .05001
    proof = plant.prove(v, authority, poll=lambda: None)
    assert proof['extra_mm'] == pytest.approx(.01)
    assert proof['clearance_extra_mm'][0] == pytest.approx(.01)
    assert proof['gate_events'] == EVENTS
    assert min(s['min_mm'] for s in proof['clearance_profile']['sectors']) == pytest.approx(.01)
