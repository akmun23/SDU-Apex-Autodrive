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
from optimizer_map_routes import prepare_authority
from optimizer_variable_witness import make_fixture, save_fixture, load_fixture


def test_practice_route_is_derived_from_current_map():
    root=Path(__file__).resolve().parents[2]/'f1tenth_planning/maps'
    a=prepare_authority(root/'practice.pgm',root/'practice.yaml',direction='clockwise')
    assert a.route.winding==-1
    assert a.route.sha256=='c3758a3949781c89e371aad6ea91df207ca19273e34cc44839d5b9fd00b2716b'
    assert len(a.route.gates)==4
    assert not a.grid.free.flags.writeable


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
    save_fixture(p,rec)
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
