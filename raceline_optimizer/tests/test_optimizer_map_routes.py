from pathlib import Path

import pytest

from raceline_optimizer import optimizer_map_routes as routes

MAPS = Path(__file__).resolve().parents[2] / "f1tenth_planning/maps"


@pytest.mark.parametrize("name", ["practice", "competition"])
def test_bundled_maps_offer_exactly_one_closed_route(name):
    prepared = routes.prepare_map((MAPS / f"{name}.pgm").read_bytes(), (MAPS / f"{name}.yaml").read_bytes())
    assert prepared.route_error is None and len(prepared.routes) == 1
    assert 30. < prepared.routes[0].length_m < 60.
