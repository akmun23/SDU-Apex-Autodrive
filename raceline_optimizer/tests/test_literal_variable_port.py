"""Contract checks for the literal-period optimizer, without a solver run."""
import hashlib
from pathlib import Path
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from optimizer_closed_cells import IndexedRoad
from optimizer_variable_witness import make_fixture, save_fixture, load_fixture, publish_new


def test_closed_cell_inside_body_is_collision():
    free = np.ones((50,50), dtype=bool)
    free[29,20] = False
    grid = SimpleNamespace(free=free, resolution=.05, origin=(0.,0.), yaw=0.)
    road = IndexedRoad(grid, (-.08,.43,-.1365,.1365))
    assert road.single((1.,1.),0.)==0.


def test_untrusted_tape_roundtrip_requires_route_identity(tmp_path):
    map_id,route_id,model_id=(hashlib.sha256(bytes([i])).hexdigest() for i in range(3))
    ticks=[1,26,250]
    x=np.zeros((4,21));x[-1,2]=-math.tau
    u=np.array([[0.,.001],[.1,.4],[.2,1.]])
    rec=make_fixture(ticks,u,x,winding=-1,map_sha256=map_id,route_sha256=route_id,
                     model_sha256=model_id)
    p=tmp_path/'tape.npz'
    write = lambda path: save_fixture(path, rec)
    publish_new(p, write)
    before = p.read_bytes()
    with pytest.raises(FileExistsError):
        publish_new(p, write)
    assert p.read_bytes() == before
    loaded=load_fixture(p,expected_map=map_id,expected_route=route_id,
                        expected_model=model_id,expected_winding=-1)
    assert loaded==rec
    assert loaded.ticks == (1, 26, 250)
    with pytest.raises(ValueError,match='identity'):
        load_fixture(p,expected_map=map_id,expected_route=map_id,
                     expected_model=model_id,expected_winding=-1)
    with pytest.raises(ValueError,match='integer milliseconds'):
        make_fixture([True,26,250],u,x,winding=-1,map_sha256=map_id,route_sha256=route_id,
                     model_sha256=model_id)
    u[0, 1] = 0.
    with pytest.raises(ValueError, match='throttle'):
        make_fixture(ticks,u,x,winding=-1,map_sha256=map_id,route_sha256=route_id,
                     model_sha256=model_id)
