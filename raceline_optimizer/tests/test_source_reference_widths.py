"""Only CSV reference-width sampling: no solver, source plant, or verifier."""
import hashlib
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pytest

import command_ocp as ocp
from map_track import MapGrid


def _grid(clearance, res=.05, yaw=0.):
    return MapGrid(np.ones(clearance.shape, np.uint8), clearance > 0., res,
                   np.array([-3.7, -1.6]), yaw, clearance)


@pytest.mark.parametrize('angle', [0., .41])
def test_first_sample_widths_match_on_nonmonotone_and_rotated_maps(angle):
    # A thin wall, then open space: a bisection assuming monotonic occupancy
    # would skip the first crossing. Include a threshold tie and its neighbors.
    res = .05
    level = .55*res
    rgba = np.full((140, 180), .5)
    rgba[40:42, :] = 0.
    rgba[:, 111:113] = 0.
    rgba[67:69, :] = level
    rgba[75:77, :] = np.nextafter(level, 0.)
    rgba[83:85, :] = np.nextafter(level, 1.)
    grid = _grid(rgba, res, angle)
    rng = np.random.default_rng(59)
    n = 2051
    x = grid.pixel_to_world(rng.integers(-2, 182, n), rng.integers(-2, 142, n))
    h = rng.uniform(-np.pi, np.pi, n)
    got = ocp._source_reference_widths(grid, x, h)
    expected = grid.side_clearances(x, h)
    assert got.tobytes() == expected.tobytes()


def test_zero_no_hit_last_and_slice_boundary_preserve_first_index():
    grid = _grid(np.full((280, 280), .5))
    # Exactly along row: sample zero, middle and last; a hole need not
    # continue to the maximum reported distance. Use common origin (inside).
    x = grid.pixel_to_world(np.arange(130)+70, np.full(130, 140))
    h = np.zeros(130)
    for row in [140, 132, 124, 116, 108, 80, 20, None]:
        grid.clearance.fill(.5)
        if row is not None:
            grid.clearance[row] = 0.
        assert (ocp._source_reference_widths(grid, x, h).tobytes()
                == grid.side_clearances(x, h).tobytes())


def test_overridden_grid_and_tiny_batches_keep_original_method():
    class Custom(MapGrid):
        def side_clearances(self, *args):
            return 'custom'
    A = np.ones((64, 64))
    g = Custom(A, A.astype(bool), .05, np.zeros(2), 0., A)
    assert ocp._source_reference_widths(g, np.zeros((128, 2)), np.zeros(128)) == 'custom'
    stock = _grid(A)
    with patch.object(stock, 'side_clearances', return_value='small') as called:
        assert ocp._source_reference_widths(stock, np.zeros((1, 2)), np.zeros(1)) == 'small'
        assert called.call_count == 1


class _Outputs(dict):
    class File(BytesIO):
        def __init__(self, path):
            super().__init__()
            self.name = path
        def __str__(self):
            return self.name
        def read_bytes(self):
            return self.getvalue()
    def __truediv__(self, path):
        return self.setdefault(path, self.File(path))


def _export_pair(archive, grid):
    ref, candidate = _Outputs(), _Outputs()
    with patch.object(ocp, '_source_reference_widths', lambda g, xy, h: g.side_clearances(xy, h)):
        oracle = ocp._encode_source_reference('trace.npz', grid, ref, archive=archive)
    got = ocp._encode_source_reference('trace.npz', grid, candidate, archive=archive)
    assert got == oracle
    assert ref.keys() == candidate.keys()
    for path in ref:
        before, after = ref[path].read_bytes(), candidate[path].read_bytes()
        assert before == after
        assert np.loadtxt(BytesIO(before), delimiter=',').tobytes() == np.loadtxt(
            BytesIO(after), delimiter=',').tobytes()
        key = 'source_witness_sha256' if 'with_witness' in path else 'sha256'
        assert hashlib.sha256(after).hexdigest() == got[key]
    return got


@pytest.mark.parametrize('with_commands', [False, True])
def test_complete_fresh_csv_payloads_metadata_and_parsed_rows(with_commands):
    n = 175
    a = np.arange(n+1)*2.*np.pi/n
    state = np.zeros((21, n+1))
    state[:2] = np.stack((.6*np.cos(a), .4*np.sin(a)))
    state[2] = a + np.pi/2
    state[3] = 4. + np.cos(a)
    state[4] = -0.
    values = dict(state=state, dt_s=.001)
    if with_commands:
        values['commands'] = np.array([[-0.]+[.14]*6, [.5]*7])
    tmp = BytesIO()
    np.savez_compressed(tmp, **values)
    _export_pair(tmp.getvalue(), _grid(np.full((100, 220), .5), yaw=.2))
