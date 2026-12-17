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


def test_canonical_competition_counterclockwise_signed_authority(tmp_path):
    from optimizer_route_contract import check_crossings
    from optimizer_spatial_proposal import safe_metric, resample
    from scipy.ndimage import gaussian_filter1d

    image, metadata = MAPS / "competition.pgm", MAPS / "competition.yaml"
    ccw = prepare_authority(image, metadata, direction="counterclockwise")
    cw = prepare_authority(image, metadata, direction="clockwise")
    assert ccw.map_digest == cw.map_digest
    assert ccw.route.winding == 1 and cw.route.winding == -1
    assert ccw.route.sha256 == "ba173308182314f10c23f00f41fcf5034170712ffd6ffaf999c0ed77167a6765"
    assert ccw.route.sha256 != cw.route.sha256
    xy = ccw.route.xy
    assert sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1)) > 0
    trace=np.vstack((xy,xy[0]))
    assert [i for _,i in check_crossings(trace,ccw.route.gates)] == [0,1,2,3]
    with pytest.raises(ValueError,match="reverse"):
        check_crossings(trace[::-1],ccw.route.gates)
    with pytest.raises(ValueError,match="canonical Competition"):
        prepare_authority(MAPS/"practice.pgm",MAPS/"practice.yaml",direction="counterclockwise")
    moved=tmp_path/"moved.yaml"
    moved.write_text(metadata.read_text().replace("-20.0","-19.0"))
    with pytest.raises(ValueError,match="canonical Competition"):
        prepare_authority(image,moved,direction="counterclockwise")
    length=np.linalg.norm(np.diff(trace,axis=0),axis=1).sum()
    smooth=gaussian_filter1d(resample(xy,int(round(length/.135))),1.7,axis=0,mode="wrap")
    assert safe_metric(smooth,ccw.route.gates,1) is not None
    assert safe_metric(smooth,ccw.route.gates,-1) is None
