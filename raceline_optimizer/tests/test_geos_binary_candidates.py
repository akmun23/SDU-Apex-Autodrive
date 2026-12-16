import math

import numpy as np
import pytest

from optimizer_geos_footprint import geos_footprint_session


@pytest.mark.parametrize('angle',[0.,.37,-.81])
def test_candidate_binary_matches_text_near_clearance_floor_and_map_edge(angle):
    free=np.zeros((9,9),dtype=bool)
    free[1:-1,1:-1]=True
    free[3,3]=False
    body=(-.2,.2,-.1,.1)
    origin=np.array([0.,-0.])
    c,s=math.cos(angle),math.sin(angle)
    local=np.array([[1.25,2.25],[1.249999,2.25],[1.250001,2.25],
                    [1.,2.25],[0.,-0.],[8.95,8.95],[3.3,4.3]])
    xy=local@np.array([[c,s],[-s,c]])+origin
    yaw=np.array([0.,-0.,.000001,0.,-0.,.71,.19])+angle
    with geos_footprint_session(free,1.,origin,angle,body) as wkt, \
         geos_footprint_session(free,1.,origin,angle,body,binary_candidates=True) as wkb:
        a=wkt(xy,yaw); b=wkb(xy,yaw)
    assert a.tobytes()==b.tobytes()
    assert abs(a[0]-.05)<1.e-12
