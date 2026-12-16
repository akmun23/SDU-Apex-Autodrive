from pathlib import Path

import numpy as np
import pytest

from optimizer_map_routes import prepare_authority

MAPS = Path(__file__).resolve().parents[2] / "f1tenth_planning/maps"


@pytest.mark.parametrize(("name", "route_id"), [
    ("practice", "b347b3f6a8494fbff8045d8a9fce1dba2b844019445f4bb4e2c3ea56fae2f539"),
    ("competition", "087f02a648e197b21f1455f75cc313a0635f5ff2f4493bb7334b90779b197fa1"),
])
def test_bundled_maps_offer_exactly_one_closed_route(name, route_id):
    image, metadata = MAPS / f"{name}.pgm", MAPS / f"{name}.yaml"
    authority = prepare_authority(image, metadata, direction="clockwise")
    xy = authority.route.xy
    assert 30. < np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1).sum() < 60.
    selected = prepare_authority(image, metadata, direction="clockwise", selected_route_id=route_id)
    assert selected.route.sha256 == authority.route.sha256
    with pytest.raises(ValueError, match="selected route"):
        prepare_authority(image, metadata, direction="clockwise", selected_route_id="0" * 64)
