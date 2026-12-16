import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optimizer_export as export


def lap(radius=2., ticks=2000, speed=4.):
    angle = -np.linspace(0., 2. * np.pi, ticks + 1)
    trace = np.zeros((ticks + 1, 21))
    trace[:, 0], trace[:, 1], trace[:, 3] = radius * np.cos(angle), radius * np.sin(angle), speed
    return trace


def test_circular_lap_gives_curvature_speed_and_closed_stations():
    grid = SimpleNamespace(side_clearances=lambda point, heading: np.column_stack((np.ones(len(point)), np.full(len(point), .25))))
    rows = export.reference(lap(), grid)
    assert rows.shape == (2000, 9)
    assert rows[0, 0] == 0 and np.all(np.diff(rows[:, 0]) > 0)
    assert rows[-1, 0] + np.linalg.norm(rows[0, 1:3] - rows[-1, 1:3]) == pytest.approx(2. * np.pi * 2., rel=1.e-4)
    assert np.allclose(rows[:, 4], -.5, rtol=1.e-3)
    assert np.allclose(rows[:, 5:7], [4., 0.])
    assert np.allclose(rows[:, 7:], [1., .25])
    assert rows[-1, 3] - rows[0, 3] == pytest.approx(-2. * np.pi, abs=.01)


def test_acceleration_is_the_central_difference_of_the_replayed_speed():
    trace = lap()
    trace[:, 3] = 4. + .001 * np.arange(len(trace))
    rows = export.reference(trace, SimpleNamespace(side_clearances=lambda p, h: np.ones((len(p), 2))))
    assert np.allclose(rows[1:-1, 6], 1.)


def test_stationary_lap_is_refused():
    trace = lap()
    trace[:] = trace[0]
    with pytest.raises(ValueError, match='degenerate'):
        export.reference(trace, None)
