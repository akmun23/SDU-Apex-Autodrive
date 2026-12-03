"""Lossless branch-and-bound in the proxy, not a shortcut in source certification."""
import numpy as np
import pytest
import spatial_producer_geometry as geo


@pytest.fixture
def curve(tmp_path, monkeypatch):
    a=np.linspace(0,2*np.pi,257)
    path=tmp_path/'trace.npz'
    np.savez(path,state=np.stack((2*np.cos(a),np.sin(a),np.unwrap(np.arctan2(np.cos(a),-2*np.sin(a))))))
    rr,cc=np.indices((128,192)); res=.05; origin=np.array([-4.8,-3.2])
    x=origin[0]+(cc+.5)*res;y=origin[1]+(128-rr-.5)*res
    clearance=.13074+.04*np.sin(x+.7*y)
    grid=geo.MapGrid(np.ones_like(rr),np.ones_like(rr,dtype=bool),res,origin,0.,clearance)
    monkeypatch.setattr(geo.MapGrid,'load',lambda _:grid)
    return path,grid


def test_scalar_bound_keeps_ties_and_all_dense_measurements(curve,monkeypatch):
    trace,grid=curve
    src=geo.Source(trace,None,.05,.018)
    model=geo.Spatial(src,src.knots(True,8),64)
    coeff=np.zeros(8)
    exact=model.eval(coeff,full=True)
    time=exact['proxy_s']
    calls=[]
    distance=grid.distance
    def counted(xy):
        calls.append(True)
        return distance(xy)
    monkeypatch.setattr(grid,'distance',counted)
    assert np.isinf(model._eval(coeff,False,np.nextafter(time,-np.inf)))
    assert not calls
    assert model._eval(coeff,False,time)==exact['cost']
    assert len(calls)==1
    repeated=model._eval(coeff,True,np.nextafter(time,-np.inf))
    for k in exact:
        np.testing.assert_array_equal(repeated[k],exact[k])


@pytest.mark.parametrize('focus',[(),((.17,.08,.08),)])
def test_same_sweeps_and_selected_coefficients_as_exhaustive_search(curve,monkeypatch,focus):
    trace,_=curve
    args=(trace,None,.05,.018,3261,2,lambda:None)
    fast=geo.scout(*args,focus=focus)
    orig=geo.Spatial._eval
    monkeypatch.setattr(geo.Spatial,'_eval',lambda self,co,full,cutoff:orig(self,co,full,np.inf))
    slow=geo.scout(*args,focus=focus)
    assert fast[-1]['proven_losers_before_footprint']>0
    assert slow[-1]['proven_losers_before_footprint']==0
    for index in (1,2):
        np.testing.assert_array_equal(fast[index],slow[index])
    for key in ('reference_dense','reference','selected_stage','selected_dense'):
        assert fast[-1][key]==slow[-1][key]
    for a,b in zip(fast[-1]['sweeps'],slow[-1]['sweeps'],strict=True):
        assert {k:v for k,v in a.items() if k!='elapsed_s'}=={k:v for k,v in b.items() if k!='elapsed_s'}

def test_nonfinite_map_preserves_nan_first_sign_selection(curve,monkeypatch):
    trace,grid=curve
    grid.clearance[0,0]=np.nan
    orig=geo.Spatial._eval
    scalar_cutoffs=[]
    def malformed(self,co,full,cutoff):
        if full:
            return orig(self,co,full,cutoff)
        scalar_cutoffs.append(cutoff)
        # Initial score, then an undefined negative arm followed by a lower
        # positive arm. Python's ordered min keeps the first NaN, not the latter.
        return {1:1.,2:np.nan,3:0.}.get(len(scalar_cutoffs),2.)
    monkeypatch.setattr(geo.Spatial,'_eval',malformed)
    *_,result=geo.scout(trace,None,.05,.018,3261,2,lambda:None)
    assert np.isposinf(scalar_cutoffs).all()
    assert result['sweeps'][0]['score']==result['sweeps'][-1]['score']
