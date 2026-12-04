"""Early physical replay should never materialize an unused output trace."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import command_ocp as ocp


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
