from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from apex_studio.api import register_all
from apex_studio.maps import MapCatalog
from apex_studio.paths import REPO, ApiError, init_workspace
from apex_studio.raceline_analysis import THRESHOLDS, corner_runs
from apex_studio.server import Router
from apex_studio.tests.test_server import local_request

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


def test_corners_do_not_depend_on_where_the_file_starts(catalog, workspace):
    write(workspace, "start_a", stadium())
    write(workspace, "start_b", stadium(roll=37))
    write(workspace, "start_c", stadium(roll=290))
    results = [catalog.analysis(ident(catalog, name)) for name in ("start_a", "start_b", "start_c")]
    assert {len(result["corners"]) for result in results} == {2} and {len(result["straights"]) for result in results} == {2}
    assert {round(result["corners"][0]["radius_m"], 1) for result in results} == {1.0}
    assert {round(result["lap_time_s"], 6) for result in results} == {round(results[0]["lap_time_s"], 6)}


def test_a_wide_corner_is_a_plain_corner_and_a_straight_track_has_none(catalog, workspace):
    write(workspace, "wide", stadium(radius=3.0, straight=12.0))
    assert [corner["kind"] for corner in catalog.analysis(ident(catalog, "wide"))["corners"]] == ["corner", "corner"]
    straight = stadium()
    straight[:, 4] = 0
    write(workspace, "flat", straight)
    flat = catalog.analysis(ident(catalog, "flat"))
    assert flat["corners"] == [] and flat["straights"] == []


def test_corner_runs_merge_close_gaps_and_cross_the_start_of_the_list():
    ds = np.full(100, 0.1)
    magnitude = np.zeros(100)
    magnitude[[2, 3, 4, 9, 10]] = 1  # 0.4 m gap: one corner
    magnitude[[40, 41]] = 1  # 3 m away: a second corner
    magnitude[[97, 98, 99, 0, 1]] = 0.5  # wraps over the start; 0.0 m from the first run
    runs = corner_runs(magnitude, ds, 0.3)
    assert runs == [(97, 10), (40, 41)] or runs == [(40, 41), (97, 10)]
    separate = np.zeros(100)
    separate[[10, 30]] = 1
    assert len(corner_runs(separate, ds, 0.3)) == 2


def test_incomplete_speed_profile_is_refused(catalog, workspace):
    table = stadium()
    table[5, 5] = float("nan")
    write(workspace, "gap", table)
    with pytest.raises(ApiError) as error:
        catalog.analysis(ident(catalog, "gap"))
    assert error.value.code == "raceline_incomplete"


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


def test_lateral_offset_is_signed_by_the_first_lines_left_normal(catalog, workspace):
    write(workspace, "outer", stadium(radius=1.0))
    write(workspace, "inner", stadium(radius=0.95))  # smaller radius: shifted toward the inside of a counter-clockwise lap
    outer, inner = ident(catalog, "outer"), ident(catalog, "inner")
    left = np.array(catalog.compare(outer, inner)["lateral_offset_m"])
    right = np.array(catalog.compare(inner, outer)["lateral_offset_m"])
    assert 0 < left.max() < 0.15 and left[np.abs(left) > 0.02].min() > 0
    assert right.min() > -0.15 and right[np.abs(right) > 0.02].max() < 0


def call(app, path):
    status, _, payload = local_request(app, "GET", path)
    return status, json.loads(payload)


def test_http_routes_and_workspace_listing(catalog, workspace):
    write(workspace, "oval", stadium())
    router = Router()
    register_all(router)
    app = SimpleNamespace(maps=catalog, router=router, server_port=8700, token="fixture", web=workspace, workspace=workspace)
    oval = ident(catalog, "oval")
    status, body = call(app, f"/api/racelines/{oval}/analysis")
    assert status == 200 and len(body["corners"]) == 2
    status, body = call(app, f"/api/racelines/compare?a={oval}&b={oval}")
    assert status == 200 and body["a"]["id"] == body["b"]["id"] == oval
    assert call(app, "/api/racelines/compare?a=nope&b=nope")[0] == 404
    assert call(app, "/api/racelines/nope/analysis")[0] == 404
    status, body = call(app, "/api/maps/workspace")
    zones = {zone["path"]: zone["count"] for zone in body["zones"]}
    assert status == 200 and zones == {"maps": 0, "racelines/accepted": 0, "racelines/candidates": 1} and not body["root"].startswith("/")


def test_repository_racelines_analyse(workspace):
    repo = MapCatalog(REPO, workspace)
    for name in ("practice", "competition"):
        result = repo.analysis(name)
        assert result["corners"] and result["lap_time_s"] == pytest.approx(repo.raceline(name)["lap_time_s"])
