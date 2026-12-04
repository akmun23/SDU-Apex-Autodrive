"""Station-wise start-line comparison and selection; no native solve required."""
import numpy as np
import pytest

import spatial_producer_geometry as geo
import start_diversity as sd


def test_select_distinct_prefers_far_lines_over_a_cluster():
    stations = np.linspace(0, 1, 50)
    bump = np.sin(2*np.pi*stations)
    offsets = [0*bump, .001*bump, .002*bump, .09*bump, -.09*bump]
    assert sd.select_distinct(offsets, 3) == [0, 3, 4]
    assert sd.select_distinct(offsets, 3, anchor=2) == [2, 4, 3]
    assert sd.select_distinct(offsets, 1) == [0]


def test_select_distinct_rejects_bad_requests():
    with pytest.raises(ValueError):
        sd.select_distinct([np.zeros(4)], 2)
    with pytest.raises(ValueError):
        sd.select_distinct([np.zeros(4)], 1, anchor=1)


def test_distinct_count_is_the_largest_set_of_lines_that_are_all_far_apart():
    stations = np.linspace(0, 1, 50)
    bump = np.sin(2*np.pi*stations)
    offsets = [0*bump, .001*bump, .005*bump, .05*bump]
    assert sd.distinct_count(offsets, .002) == 3
    assert sd.distinct_count(offsets, .02) == 2
    assert sd.distinct_count(offsets, 1.) == 1
    assert sd.distinct_count(offsets, 1e-9) == 4
    # a chain of close neighbours is not one group: ends can still be far apart
    chain = [k*.004*bump for k in range(4)]
    assert sd.distinct_count(chain, .008) == 2
    assert sd.distinct_count([], .01) == 0


@pytest.fixture
def ellipse(tmp_path, monkeypatch):
    a = np.linspace(0, 2*np.pi, 257)
    trace = tmp_path/'trace.npz'
    np.savez(trace, state=np.stack((6*np.cos(a), 2*np.sin(a),
                                    np.unwrap(np.arctan2(2*np.cos(a), -6*np.sin(a))))))
    rr, cc = np.indices((256, 384))
    res = .05
    origin = np.array([-9.6, -6.4])
    x = origin[0]+(cc+.5)*res
    y = origin[1]+(256-rr-.5)*res
    grid = geo.MapGrid(np.ones_like(rr), np.ones_like(rr, dtype=bool), res, origin, 0.,
                       .6+.05*np.sin(x+.7*y))
    monkeypatch.setattr(geo.MapGrid, 'load', lambda _: grid)
    return trace


def test_pinned_apex_moves_along_the_track_and_changes_the_speed_profile(ellipse):
    corner, free_apex, lines = sd.apex_lines(ellipse, None, .05, .018, (-.4, 0., .4))
    src = geo.Source(ellipse, None, .05, .018)
    model = geo.Spatial(src, src.knots(True, sd.KNOTS), 1024)
    early, neutral, late = (sd.profile(model, lines[s]) for s in (-.4, 0., .4))
    apex = [sd.apex_offset(model, p['curvature_pm'], corner) for p in (early, neutral, late)]
    assert apex[0] < apex[1] < apex[2]
    assert apex[1]-apex[0] == pytest.approx(.4, abs=.08)
    assert apex[2]-apex[1] == pytest.approx(.4, abs=.08)
    assert all(p['min_slack_m'] > 0 for p in (early, neutral, late))
    assert sd.separation_m(early['offset_m'], late['offset_m']) > .01
    assert sd.separation_m(early['speed_mps'], late['speed_mps']) > 0.
    rows = [sd.corner_row(model, p, corner) for p in (early, neutral, late)]
    assert rows[0]['apex_centroid_m'] < rows[1]['apex_centroid_m'] < rows[2]['apex_centroid_m']


def test_the_default_corner_is_clear_of_the_seam(ellipse):
    src = geo.Source(ellipse, None, .05, .018)
    model = geo.Spatial(src, src.knots(True, sd.KNOTS), 768)
    corner = sd.sharpest_corner(model, sd.curvature(model, np.zeros(sd.KNOTS)))
    assert abs(float(sd.ring_delta(model, 0.)[np.argmin(np.abs(model.q-corner))])) > 3.


def test_generator_without_a_cost_hook_is_unchanged(ellipse):
    first = geo.scout(ellipse, None, .05, .018, 3261, 2, lambda: None)[2]
    again = geo.scout(ellipse, None, .05, .018, 3261, 2, lambda: None, extra_cost=None)[2]
    np.testing.assert_array_equal(first, again)
