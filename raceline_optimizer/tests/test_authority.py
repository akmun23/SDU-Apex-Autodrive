from pathlib import Path

import numpy as np
import pytest

from raceline_optimizer.track.authority import prepare_authority

MAPS = Path(__file__).resolve().parents[2] / "f1tenth_planning/maps"


@pytest.mark.parametrize(("name", "route_id"), [
    ("practice", "b347b3f6a8494fbff8045d8a9fce1dba2b844019445f4bb4e2c3ea56fae2f539"),
    ("competition", "087f02a648e197b21f1455f75cc313a0635f5ff2f4493bb7334b90779b197fa1"),
    ("icra", "a19d950aa2d1d7b1883cb2642c36c87c230bc8a0b51fb77a3f77a73d94c3118c"),
])
def test_bundled_maps_offer_exactly_one_closed_route(name, route_id):
    image, metadata = MAPS / f"{name}.pgm", MAPS / f"{name}.yaml"
    authority = prepare_authority(image, metadata, direction="clockwise")
    xy = authority.route.xy
    assert 30. < np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1).sum() < 70.
    selected = prepare_authority(image, metadata, direction="clockwise", selected_route_id=route_id)
    assert selected.route.sha256 == authority.route.sha256
    with pytest.raises(ValueError, match="selected route"):
        prepare_authority(image, metadata, direction="clockwise", selected_route_id="0" * 64)


def test_canonical_competition_counterclockwise_signed_authority(tmp_path):
    from raceline_optimizer.track.authority import check_crossings
    from raceline_optimizer.search.seed import safe_metric, resample
    from scipy.ndimage import gaussian_filter1d

    image, metadata = MAPS / "competition.pgm", MAPS / "competition.yaml"
    ccw = prepare_authority(image, metadata, direction="counterclockwise")
    cw = prepare_authority(image, metadata, direction="clockwise")
    assert ccw.map_digest == cw.map_digest
    with pytest.raises(ValueError, match="approved driving direction.*counterclockwise"):
        prepare_authority(image, metadata, direction="clockwise", racing=True)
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


def test_cli_map_resolver_validates_before_looking_up_image(tmp_path):
    from raceline_optimizer.track.ros_map_io import MAX_YAML, resolve_ros_map

    metadata = tmp_path / 'map.yaml'
    cfg = ('image: {}\nmode: trinary\nresolution: 0.05\norigin: [0, 0, 0]\n'
           'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
    metadata.write_text(cfg.format('../unrelated.pgm'))
    with pytest.raises(ValueError):
        resolve_ros_map(metadata)
    metadata.write_text(cfg.format('image.pgm') + '#' * MAX_YAML)
    with pytest.raises(ValueError, match='oversized'):
        resolve_ros_map(metadata)
    metadata.write_text(cfg.format('image.pgm'))
    image = tmp_path / 'image.pgm'
    image.touch()
    assert resolve_ros_map(metadata) == (image, metadata)


def test_studio_pinned_comparison_gates_match_current_canonical_routes():
    from apex_studio.maps.raceline_analysis import COMPARISON_GATES
    from raceline_optimizer.track.direction import OFFICIAL_DIRECTIONS

    for track, direction in (("practice", "clockwise"), ("competition", "counterclockwise"),
                             ("icra", "clockwise")):
        route = prepare_authority(MAPS / f"{track}.pgm", MAPS / f"{track}.yaml",
                                  direction=direction, racing=True)
        assert OFFICIAL_DIRECTIONS[route.map_digest] == direction
        assert COMPARISON_GATES[route.map_digest] == route.route.gates
