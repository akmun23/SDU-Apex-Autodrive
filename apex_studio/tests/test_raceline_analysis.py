from __future__ import annotations

import json
import math

import numpy as np
import pytest

from apex_studio.maps.catalog import MapCatalog
from apex_studio.core.paths import init_workspace
from apex_studio.maps.raceline_analysis import THRESHOLDS

HEADER = "# s_m,x_m,y_m,psi_rad,kappa_radpm,body_forward_speed_mps"


def stadium(radius=1.0, straight=10.0, step=0.05, speed=4.0, turn_speed=2.5, roll=0):
    """A counter-clockwise stadium: two straights and two semicircular hairpins of the given radius."""
    n_line, n_arc = int(straight / step), int(round(math.pi * radius / step))
    along = np.arange(n_line) * step
    t = np.linspace(0, math.pi, n_arc, endpoint=False)
    x = np.r_[along, straight + radius * np.sin(t), straight - along, -radius * np.sin(t)]
    y = np.r_[np.full(n_line, -radius), -radius * np.cos(t), np.full(n_line, radius), radius * np.cos(t)]
    kappa = np.r_[np.zeros(n_line), np.full(n_arc, 1 / radius), np.zeros(n_line), np.full(n_arc, 1 / radius)]
    v = np.r_[np.full(n_line, speed), np.full(n_arc, turn_speed), np.full(n_line, speed), np.full(n_arc, turn_speed)]
    rows = np.roll(np.c_[x, y, kappa, v], -roll, axis=0)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(rows[:, 0]), np.diff(rows[:, 1])))]
    return np.c_[s, rows[:, 0], rows[:, 1], np.zeros(len(s)), rows[:, 2], rows[:, 3]]


def write(workspace, name, table):
    path = workspace / "racelines/candidates" / f"{name}.csv"
    np.savetxt(path, table, delimiter=",", header=HEADER[2:], comments="# ", fmt="%.9f")
    return path


@pytest.fixture
def workspace(tmp_path):
    init_workspace(tmp_path / "work")
    return tmp_path / "work"


@pytest.fixture
def catalog(tmp_path, workspace):
    return MapCatalog(tmp_path / "repo", workspace)


def ident(catalog, name):
    return next(item["id"] for item in catalog.racelines() if item["name"] == name.replace("_", " ").capitalize())


def test_stadium_has_two_hairpins_two_straights_and_sectors_that_add_up(catalog, workspace):
    write(workspace, "oval", stadium())
    result = catalog.analysis(ident(catalog, "oval"))
    expected_time = 20 / 4 + 2 * math.pi / 2.5
    assert result["lap_time_s"] == pytest.approx(expected_time, rel=0.01)
    assert result["length_m"] == pytest.approx(20 + 2 * math.pi, rel=0.01)
    assert [corner["kind"] for corner in result["corners"]] == ["hairpin", "hairpin"]
    assert [corner["index"] for corner in result["corners"]] == [1, 2]
    for corner in result["corners"]:
        assert corner["radius_m"] == pytest.approx(1.0, rel=0.02) and corner["side"] == "left"
        assert corner["length_m"] == pytest.approx(math.pi, rel=0.1)
        assert corner["min_speed_mps"] == pytest.approx(2.5) and corner["entry_speed_mps"] == pytest.approx(2.5)
    assert len(result["straights"]) == 2
    assert all(item["length_m"] == pytest.approx(10, rel=0.05) and item["max_speed_mps"] == pytest.approx(4) for item in result["straights"])
    assert sum(sector["time_s"] for sector in result["sectors"]) == pytest.approx(result["lap_time_s"])
    assert len(result["sectors"]) == 4 and result["sectors"][0]["start_m"] == 0
    assert result["thresholds"]["hairpin_radius_m"] == THRESHOLDS["hairpin_radius_m"] and result["thresholds"]["corner_curvature_radpm"] == pytest.approx(0.35)
    assert result["acceleration"]["max_lat_est"] == pytest.approx(2.5**2 / 1.0)
    assert 0 < sum(result["profile"]["brake"]) and len(result["profile"]["brake"]) == len(result["profile"]["lat_acc"]) == len(result["profile"]["long_acc"])
    json.dumps(result, allow_nan=False)


def test_compare_with_itself_is_zero_and_reports_the_lap_difference(catalog, workspace):
    write(workspace, "base", stadium())
    write(workspace, "slow", stadium(roll=500, turn_speed=2.0))
    base, slow = ident(catalog, "base"), ident(catalog, "slow")
    same = catalog.compare(base, base)
    assert len(same["s"]) == 500 and max(map(abs, same["lateral_offset_m"])) < 1e-6 and max(map(abs, same["time_delta_s"])) < 1e-6
    result = catalog.compare(base, slow)
    assert result["lap_time_delta_s"] == pytest.approx(catalog.analysis(slow)["lap_time_s"] - catalog.analysis(base)["lap_time_s"])
    assert result["time_delta_s"][-1] == pytest.approx(result["lap_time_delta_s"], abs=0.02) and result["time_delta_s"][-1] > 0
    assert min(result["dv"]) == pytest.approx(-0.5, abs=1e-6) and max(map(abs, result["lateral_offset_m"])) < 1e-3
    assert result["a"]["id"] == base and result["b"]["id"] == slow
    json.dumps(result, allow_nan=False)
