import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import optimizer_phase_search as phase


def test_margin_continues_past_six_and_keeps_each_proof(monkeypatch):
    w=SimpleNamespace(ticks=(2,),knots=np.zeros((2,21)),commands=np.zeros((1,2)),
                      winding=-1,map_sha256='map',route_sha256='route',model_sha256='model')
    road=SimpleNamespace(footprint=None,gates=(),winding=-1)
    saved=[]
    goals=[]
    monkeypatch.setattr(phase,'rigid_margin_candidate',lambda *a,**k:None)
    monkeypatch.setattr(phase,'LiteralPrefixKernel',lambda *a,**k:None)
    monkeypatch.setattr(phase,'make_fixture',lambda *a,**k:w)
    def project(q,*a,clearance_goal):
        goals.append(clearance_goal)
        return q,dict(stop='resolved',log=[dict(max_scaled=1 if len(saved)>=8 else 0)])
    monkeypatch.setattr(phase,'projection',project)
    plant=SimpleNamespace(library='test',prove=lambda *a,**k:dict(extra_mm=.25*(len(saved)+1)))
    best,stop=phase.polish_margin(w,dict(extra_mm=0.),plant,None,road,lambda:None,
      100.,lambda *x:None,lambda w,c:saved.append(c['extra_mm']),1)
    assert saved==[.25*i for i in range(1,9)]
    assert best[1]['extra_mm']==2.
    assert stop=='smallest tested margin goal returned no verified gain'
    assert goals[-1]==pytest.approx(.052125)


@pytest.mark.parametrize('stop,expected_arms',[('margin attempt censored',0),('smallest tested margin goal returned no verified gain',2)])
def test_speed_after_margin_only_one_pair(monkeypatch,stop,expected_arms):
    w=SimpleNamespace(ticks=(2,),knots=np.zeros((2,21)),commands=np.zeros((1,2)))
    calls=[]
    def polish(*a):
        calls.append('margin')
        return (w,dict(extra_mm=1.,trace=np.zeros(2))),stop
    def propose(*args):
        calls.append('speed')
        return None
    monkeypatch.setattr(phase,'polish_margin',polish)
    monkeypatch.setattr(phase.ca,'external',lambda *a:None)
    monkeypatch.setattr(phase,'alternative_one_tick',propose)
    r=phase.search_floor(w,dict(extra_mm=.0),'seed','tested',10.,False,
      SimpleNamespace(library='test'),None,None,lambda:None,lambda:60.,
      lambda *x:None,lambda *x:None,lambda *x:None,1)
    assert calls==['margin']+['speed']*expected_arms
    assert r[0] is None and r[1][1]['extra_mm']==1.


def test_censored_goal_falls_back_then_continues_smallest_once(monkeypatch):
    w=SimpleNamespace(ticks=(2,),knots=np.zeros((2,21)),commands=np.zeros((1,2)))
    calls=[]
    monkeypatch.setattr(phase,'rigid_margin_candidate',lambda *a,**k:None)
    monkeypatch.setattr(phase,'LiteralPrefixKernel',lambda *a,**k:None)
    def project(q,*a,clearance_goal):
        calls.append((float(q[0,0]),clearance_goal))
        return q+1,dict(stop='proof reserve',log=[dict(max_scaled=1.)])
    monkeypatch.setattr(phase,'projection',project)
    best,stop=phase.polish_margin(w,dict(extra_mm=0.),SimpleNamespace(library='test'),
        None,SimpleNamespace(footprint=None,gates=(),winding=-1),lambda:None,
        100.,lambda *x:None,lambda *x:pytest.fail('not verified'),1)
    assert best is None and stop=='margin attempt censored'
    assert [q for q,_ in calls]==[0,0,0,1]
    assert [g for _,g in calls]==pytest.approx([.0505,.05025,.050125,.050125])


@pytest.mark.parametrize('bad_stop',['proof reserve','error'])
def test_unchanged_or_invalid_minimum_is_not_a_plateau(monkeypatch,bad_stop):
    w=SimpleNamespace(ticks=(2,),knots=np.zeros((2,21)),commands=np.zeros((1,2)))
    goals=[]
    monkeypatch.setattr(phase,'rigid_margin_candidate',lambda *a,**k:None)
    monkeypatch.setattr(phase,'LiteralPrefixKernel',lambda *a,**k:None)
    def project(q,*a,clearance_goal):
        goals.append(clearance_goal)
        if bad_stop=='error':
            raise RuntimeError('solver rejected the attempt')
        return q.copy(),dict(stop=bad_stop,log=[dict(max_scaled=1.)])
    monkeypatch.setattr(phase,'projection',project)
    best,stop=phase.polish_margin(w,dict(extra_mm=0.),SimpleNamespace(library='test'),
        None,SimpleNamespace(footprint=None,gates=(),winding=-1),lambda:None,
        100.,lambda *x:None,lambda *x:pytest.fail('not verified'),1)
    assert best is None
    assert stop==('margin attempt censored' if bad_stop=='proof reserve' else 'margin attempt invalid')
    assert goals==pytest.approx([.0505,.05025,.050125])
