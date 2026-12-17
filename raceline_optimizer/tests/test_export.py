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


def test_export_cli_existing_destination_does_not_poison_retry(tmp_path, monkeypatch):
    metadata = tmp_path / 'map.yaml'
    metadata.write_text('image: map.pgm\nmode: trinary\nresolution: 0.05\norigin: [0, 0, 0]\n'
                        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
    image = tmp_path / 'map.pgm'
    image.touch()
    witness = tmp_path / 'witness.npz'
    witness.touch()
    output = tmp_path / 'out.csv'
    output.write_bytes(b'previous CSV')
    trace = lap()
    grid = SimpleNamespace(side_clearances=lambda p, h: np.ones((len(p), 2)))
    route = SimpleNamespace(sha256='route', winding=-1)
    authority = SimpleNamespace(grid=grid, map_digest='map', route=route)
    checks = []

    def prepare(got_image, got_metadata, *, direction, selected_route_id):
        assert (got_image, got_metadata, direction, selected_route_id) == (image, metadata, 'clockwise', 'route')
        return authority

    def load(path, **identity):
        assert path == witness
        assert identity == dict(expected_map='map', expected_route='route', expected_model='model', expected_winding=-1)
        return 'original witness'

    def prove(record, got_authority, *, poll):
        assert record == 'original witness' and got_authority is authority
        checks.append(True)
        return dict(trace=trace, lap_s=2., extra_mm=3.)

    monkeypatch.setattr(export, 'prepare_authority', prepare)
    monkeypatch.setattr(export, 'load_fixture', load)
    monkeypatch.setattr(export, 'NativeOrbit', lambda *_: SimpleNamespace(digest='model', prove=prove))
    monkeypatch.setattr(sys, 'argv', ['optimizer_export.py', '--map', str(metadata), '--direction', 'clockwise',
                                    '--route-id', 'route', '--witness', str(witness), '--native-cache',
                                    str(tmp_path / 'cache'), '--output', str(output)])
    with pytest.raises(FileExistsError):
        export.main()
    assert output.read_bytes() == b'previous CSV'
    assert not list(tmp_path.glob('.optimizer-publish-*'))
    assert not (tmp_path / '.out.csv.partial').exists()
    output.unlink()
    export.main()
    assert len(checks) == 2
    assert np.loadtxt(output, delimiter=',').shape == (2000, 9)


def test_failed_csv_write_does_not_publish_or_leave_partial(tmp_path):
    from optimizer_variable_witness import publish_new

    def partial(path):
        path.write_text('incomplete')
        raise OSError('simulated disk issue')

    output = tmp_path / 'line.csv'
    with pytest.raises(OSError, match='simulated disk issue'):
        publish_new(output, partial)
    assert not list(tmp_path.iterdir())
