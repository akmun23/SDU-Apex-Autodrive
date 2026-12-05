"""Source replay parity for batched clearance checks and optional trace output."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest

import command_ocp as ocp
from map_track import MapGrid


def map_grid():
    rng = np.random.default_rng(92)
    clearance = rng.uniform(0., .2, (30, 47))
    return MapGrid(np.ones(clearance.shape), np.ones(clearance.shape,dtype=bool),
                   .05, np.array([-.62, 1.14]), .37, clearance)


def test_native_batch_matches_scalar_bits_inside_boundary_and_outside():
    grid = map_grid()
    col = np.arange(-3, 54, .7)
    positions = grid.pixel_to_world(col, np.linspace(2., 37., len(col)))
    poses = list(zip(*positions.T, np.linspace(-np.pi,np.pi,len(positions))))
    poses += [poses[0], poses[0], poses[0]]
    assert ocp._can_batch_replay_wall(grid, .05)
    reference = np.asarray([grid.footprint_clearance(*pose,margin=.05) for pose in poses])
    scores = np.concatenate([ocp._replay_wall_chunk(grid, poses[i:i+25], .05)
                             for i in range(0,len(poses),25)])
    assert scores.tobytes() == reference.tobytes()


def test_override_nonfinite_map_and_warning_mode_use_legacy(monkeypatch):
    grid = map_grid()
    assert ocp._can_batch_replay_wall(grid, .05)
    with np.errstate(under='warn'):
        assert not ocp._can_batch_replay_wall(grid, .05)
    grid.clearance[0,0] = np.nan
    assert not ocp._can_batch_replay_wall(grid, .05)
    grid.clearance[0,0] = .01
    monkeypatch.setattr(grid, 'footprint_clearance', lambda *args,**kw:0.)
    assert not ocp._can_batch_replay_wall(grid, .05)


@pytest.mark.parametrize('unfamiliar',[None, 'nonfinite', 'extended'])
def test_per_tick_violation_order_and_first_tie_survive_and_unfamiliar_pose_flushes(tmp_path, monkeypatch, unfamiliar):
    class Source:
        def __init__(self,*_):
            self.input = SimpleNamespace(state=np.zeros(18),suspension_history_initialized=0)
            self.state = SimpleNamespace(x=100.,y=100.)
            self.i = 0

        def reset(self,*_):
            pass

        def step(self,*_,**__):
            self.i += 1
            x = 100.
            if self.i == 8 and unfamiliar == 'nonfinite':
                x = np.nan
            elif self.i == 8 and unfamiliar == 'extended':
                x = np.longdouble(x)
            return SimpleNamespace(x=x,y=100.,yaw=0.,lateral_slip=np.zeros(4))

    grid = map_grid()
    monkeypatch.setattr(ocp,'SourcePlant',Source)
    calls = []
    real_batch = ocp._replay_wall_chunk

    def observed(grid, poses, margin):
        calls.append(len(poses))
        return real_batch(grid, poses, margin)

    monkeypatch.setattr(ocp,'_replay_wall_chunk',observed)
    states, cmds = np.zeros((21,3)), np.zeros((2,2))
    func = lambda _: np.zeros(21)
    args = (func,states,cmds,grid,.05)
    fast = ocp.check_full_witness(*args,repo=tmp_path,trace_path=tmp_path/'fast.npz',
                                  rear_slip_limit=.015)
    assert calls == ([7] if unfamiliar else [25,25])
    monkeypatch.setattr(ocp,'_can_batch_replay_wall',lambda *_:False)
    slow = ocp.check_full_witness(*args,repo=tmp_path,trace_path=tmp_path/'slow.npz',
                                  rear_slip_limit=.015)
    fast.pop('source_trace'); slow.pop('source_trace')
    assert (tmp_path/'fast.npz').read_bytes() == (tmp_path/'slow.npz').read_bytes()
    assert fast == slow
    assert len(fast['violating_source_samples']) == 50
    assert [r['tick'] for r in fast['violating_source_ticks']] == [1,1]
    assert fast['worst_source_sample']['tick'] == 1
    assert fast['source_tick_rear_slip_validated']


def test_stock_raster_globals_rebound_or_modified_force_scalar(monkeypatch):
    import map_track

    grid = map_grid()
    pose = (0., 1.5, 0.)
    assert ocp._can_batch_replay_wall(grid, .05)
    original = grid.footprint_clearance(*pose, margin=.05)
    with monkeypatch.context() as m:
        m.setattr(map_track, '_FOOTPRINT_UNSAMPLED_CORRECTION', .50)
        assert grid.footprint_clearance(*pose, margin=.05) != original
        assert not ocp._can_batch_replay_wall(grid, .05)
    with monkeypatch.context() as m:
        m.setattr(map_track, '_FOOTPRINT_LOCAL', map_track._FOOTPRINT_LOCAL + .1)
        assert not ocp._can_batch_replay_wall(grid, .05)
    probes = map_track._FOOTPRINT_LOCAL
    saved = probes[0,0]
    try:
        probes[0,0] = saved+.1
        assert not ocp._can_batch_replay_wall(grid, .05)
    finally:
        probes[0,0] = saved
    assert ocp._can_batch_replay_wall(grid, .05)


def test_stock_raster_instrumentation_keeps_scalar_backend_call_layout(monkeypatch):
    import map_track

    grid = map_grid()
    distance = map_track.ndimage.map_coordinates
    def scalar_backend(array, coordinates, **kwargs):
        assert coordinates.ndim == 2  # existing per-pose call layout
        return distance(array, coordinates, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(map_track.ndimage, 'map_coordinates', scalar_backend)
        assert not ocp._can_batch_replay_wall(grid, .05)
        assert np.isfinite(grid.footprint_clearance(0., 1.5, 0., margin=.05))
    with monkeypatch.context() as m:
        cos = map_track.math.cos
        m.setattr(map_track.math, 'cos', lambda x: cos(x))
        assert not ocp._can_batch_replay_wall(grid, .05)
    assert ocp._can_batch_replay_wall(grid, .05)


class Sink(BytesIO):
    def exists(self):
        return False

    def __str__(self):
        return 'source-trace.npz'


@pytest.mark.parametrize('slip_limit', [None, .1])
def test_no_trace_keeps_every_physical_tick_and_check(slip_limit):
    n = 3
    states = np.zeros((21, n+1))
    commands = np.array([[.15, -.1, .05], [.3, .32, .2]])
    trace_sink = Sink()
    base_r = np.r_
    packs = []
    calls = []

    class CountPack:
        def __getitem__(self, value):
            if len(value) == 4:
                packs.append(1)
            return base_r[value]

    class Source:
        def __init__(self, *_):
            self.i = 0
            self.input = SimpleNamespace(state=np.zeros(18), suspension_history_initialized=0)

        def reset(self, *_):
            self.state = SimpleNamespace(x=0., y=0.)

        def step(self, steer, throttle, *, duration_s):
            self.i += 1
            calls.append((self.i, steer, throttle, duration_s))
            self.input.state[:18] = np.arange(18) + self.i
            self.state = SimpleNamespace(x=float(self.i), y=0., yaw=-0.,
                                         lateral_slip=[0., 0., self.i/100., 0.])
            return self.state

    grid = SimpleNamespace(resolution=.05, footprint_clearance=lambda x, y, psi, *, margin: .2-abs(x-63.)/100.)
    args = (lambda _: np.zeros(21), states, commands, grid, .05)
    with patch.object(ocp.np, 'r_', CountPack()), patch.object(ocp, 'SourcePlant', Source):
        full = ocp.check_full_witness(*args, repo=Path('.'), trace_path=trace_sink,
                                      rear_slip_limit=slip_limit)
        assert len(packs) == n*25
        requested = calls.copy()
        del full['source_trace']
        assert np.load(BytesIO(trace_sink.getvalue()))['state'].shape == (21, n*25+1)
        packs.clear()
        calls.clear()
        result = ocp.check_full_witness(*args, repo=Path('.'), rear_slip_limit=slip_limit)
    assert result == full
    assert requested == calls and len(calls) == n*25
    assert not packs
    assert result['violating_source_ticks'] and result['violating_source_samples']
    if slip_limit is not None:
        assert not result['source_tick_rear_slip_validated']
