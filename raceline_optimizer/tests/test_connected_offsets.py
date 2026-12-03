"""Exact corridor parity; free intervals beyond the first wall don't connect."""
import numpy as np
import pytest

import min_curvature_seed as seed


class Grid:
    def __init__(self):self.probes=0
    def distance(self,points):
        self.probes+=len(points)
        # Disconnected distant free band. Rotating some headings changes which
        # edge hits first and which stations remain active on each side.
        x,y=points.T
        return np.maximum(np.maximum(.85+.10*np.sin(x)-np.abs(y),0.),
                          np.minimum(np.maximum(np.abs(y)-1.4,0.),.65))


@pytest.mark.parametrize('batch',[1,3,8,64,1000])
def test_same_connected_limits_with_less_work(batch):
    offsets=np.linspace(-2.5,2.5,201)
    x=np.arange(39)*.071
    xy=np.stack((x,np.sin(x)*.1),axis=1)
    headings=np.linspace(-.9,1.3,len(x))
    grid=Grid()
    expected=seed._safe_offset_bounds(seed._footprint_clearance_grid(grid,xy,headings,offsets,.05),offsets)
    n=grid.probes; grid.probes=0
    actual=seed._connected_offset_bounds(grid,xy,headings,offsets,.05,batch=batch)
    for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)
    if batch<=8:assert grid.probes < n*.55


@pytest.mark.parametrize('vertical,margin',[(0.,2.),(.86,.05),(.58,.13)])
def test_exact_error_agrees_or_open_ray_agrees(vertical,margin):
    offsets=np.linspace(-1.5,1.5,61)
    headings=np.array([0.,.3,1.])
    xy=np.array([[0.,0.],[.2,vertical],[.4,0.]])
    grid=Grid()
    try:
        expected=seed._safe_offset_bounds(seed._footprint_clearance_grid(grid,xy,headings,offsets,margin),offsets)
    except ValueError as exc:
        with pytest.raises(ValueError) as actual:seed._connected_offset_bounds(grid,xy,headings,offsets,margin)
        assert str(actual.value)==str(exc)
    else:
        actual=seed._connected_offset_bounds(grid,xy,headings,offsets,margin)
        for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)
