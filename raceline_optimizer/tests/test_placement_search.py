import numpy as np
import pytest

from placement_search import best_placement
from rigid_pose_polish import transform_pose


class Corridor:
    def distance(self, points):
        return .25 - abs(points[..., 1])


def test_clearance_placement_stays_on_parent_start_cross_section():
    bounded = np.zeros((21, 21))
    bounded[0] = np.linspace(0., 3., 21)
    bounded[1] = .014
    shift, rotation, center, _ = best_placement(Corridor(), bounded, .05)
    assert shift[0] == 0.
    assert shift[1] == pytest.approx(-.014, abs=1.e-8)
    placed = transform_pose(bounded, shift, rotation, center)
    assert placed[0, 0] == pytest.approx(bounded[0, 0])
    assert np.array_equal(placed[3:], bounded[3:])


def test_centered_reference_has_no_placement_improvement():
    path = np.zeros((21, 21))
    path[0] = np.linspace(0., 3., 21)
    assert best_placement(Corridor(), path, .05) is None


def test_promising_geometry_cannot_bypass_independent_validation(tmp_path, monkeypatch):
    import hashlib
    import json
    from placement_search import search_certified_placement
    from command_ocp import save_command_checkpoint

    seed = tmp_path / 'input.npz'
    x = np.zeros((21, 31))
    u = np.zeros((2, 30))
    x[2, -1] = -2. * np.pi
    save_command_checkpoint(seed, x, u, 'fixture', 0., -1)
    trace = np.zeros((21, 30 * 25 + 1))
    calls = []

    def certify(repo, path, map_path, out, *, margin, rear_slip_limit):
        calls.append((path, map_path, margin, rear_slip_limit))
        out.mkdir()
        if len(calls) == 1:
            save_command_checkpoint(out / 'witness.npz', x, u, 'fixture', 0., -1)
            np.savez(out / 'source_trace.npz', state=trace, commands=u, dt_s=.001)
            return dict(status='source_witness_passed', trial_lap_s=.75,
                        source_plant_sha256='fixture', map_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
                        rollout=dict(minimum_1ms_footprint_slack_m=.001))
        return dict(status='no_validated_witness')

    monkeypatch.setattr('placement_search.MapGrid.load', lambda _: Corridor())
    monkeypatch.setattr('placement_search.best_placement',
                        lambda *_, **__: (np.array([0., .005]), 0., np.zeros(2), .006))
    output = tmp_path / 'result'
    map_path = tmp_path / 'map.pgm'
    map_path.write_bytes(b'fixture')
    map_path.with_suffix('.yaml').write_text('resolution: .05\n')
    assert search_certified_placement(repo=tmp_path, witness=seed, map_path=map_path,
        output=output, margin=.05, rear_slip_limit=.015, certify=certify) is None
    assert len(calls) == 2 and all(r[1:] == (output / 'map/map.pgm', .05, .015) for r in calls)
    assert (output / 'map/map.yaml').read_text() == 'resolution: .05\n'
    assert json.loads((output / 'placement.json').read_text())['after_slack_m'] is None
