from types import SimpleNamespace
import numpy as np
import pytest

from raceline_optimizer.search import phase_search as phases
def proof(clock=24, marker=0):
    return {'trace':np.full((clock+1,21),marker,dtype=float),
            'lap_s':.001*clock,'extra_mm':.2,
            'gate_events':((.5,0),(6.5,1),(12.5,2),(18.5,3)),
            'clearance_profile':{'sectors':[{'p10_mm':1.+i} for i in range(4)]}}


def witness(ticks=(4,)*6):
    return SimpleNamespace(ticks=ticks,knots=np.zeros((len(ticks)+1,21)),
                           commands=np.full((len(ticks),2),.2))


def test_budget_censor_is_not_exhaustion(monkeypatch):
    logs=[]; ref=witness()
    monkeypatch.setattr(phases,'rigid_margin_candidate',lambda *a,**k:None)
    left=iter([10.,1.])
    # Explicit timeout while trying a new policy is distinct from exhausting it.
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    def timeout(*args,**kw):raise TimeoutError()
    monkeypatch.setattr(phases,'wider_transfer',timeout)
    best,_=phases.search_floor(ref,proof(),phases.trace_identity(proof()),None,1.,False,
        SimpleNamespace(library='test'),None,SimpleNamespace(footprint=None,gates=None),lambda:None,lambda:next(left),
        lambda e,d:logs.append((e,d)),lambda *a:None,lambda *a:None,1)
    assert best is None
    assert logs[-1][1]['reason']=='search budget exhausted during portfolio'


def test_dynamic_margin_lane_stays_active_when_speed_wins_then_archives_old_clock(monkeypatch):
    slot, family, workers = 3, 'regional-tail', [3]
    logs=[]; promoted=[]; previous=[]; received_workers=[]
    original=witness()
    base=proof()
    base['clearance_extra_mm']=np.linspace(0.9,18.,25)
    faster=witness((4,4,4,4,4,3))
    clock=[24]
    identity=phases.trace_identity(base)
    class FakeLane:
        active=False
        result=None
        def start(self,request,meta):
            assert request.workers==1
            assert meta['family']==family
            assert not request.condition_seed
            if family=='floor':
                assert np.isclose(request.clearance_goal,.0507)
                assert request.wall_guide_by_hold is None
            else:
                assert request.clearance_goal is None
                assert request.wall_guide_by_hold.shape==(6,)
                assert np.any(request.wall_guide_by_hold>.05)
            self.active=True
            self.metadata=meta
        def drain(self):
            if self.result is None:return [],None
            self.active=False
            result,self.result=self.result,None
            return [],SimpleNamespace(metadata=self.metadata,message=result)
    lane=FakeLane()
    portfolio=phases.ParallelFloor(lane,lambda e,d:logs.append((e,d)),4,100.)
    portfolio.next_family_slot=slot
    plant=SimpleNamespace(library='test')
    authority=SimpleNamespace(grid=SimpleNamespace(free=np.ones((3,3),bool),resolution=.05,
            origin=(0.,0.),yaw=0.),route=SimpleNamespace(gates=()))
    road=SimpleNamespace(footprint=None,gates=(),winding=-1)
    monkeypatch.setattr(phases,'rigid_margin_candidate',lambda *a,**k:None)
    def kernel(*args,workers):
        received_workers.append(workers)
        return SimpleNamespace(raw=None)
    monkeypatch.setattr(phases,'LiteralPrefixKernel',kernel)
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    monkeypatch.setattr(phases,'condition',lambda q,*a:q)
    def transfer(q,*a,**k):
        return q,faster.ticks,dict(fingerprint='active' if lane.active else 'before')
    monkeypatch.setattr(phases,'wider_transfer',transfer)
    monkeypatch.setattr(phases,'alternative_transfer',transfer)
    monkeypatch.setattr(phases,'projection',lambda q,*a,**k:(q,dict(
        solver='target local residual' if lane.active else 'bounded local stall',
        last_defect=0. if lane.active else .1)))
    monkeypatch.setattr(phases,'fixture_like',lambda q,N,*a:original if sum(N)==24 else faster)
    def prove(w,*a,**k):
        if w is faster:return faster,proof(23,1)
        if family=='regional-tail':
            assert k['workers']==4
            np.testing.assert_array_equal(k['wall_guide_by_hold'],phases.tail_margin_guide(original.ticks,base,2.8))
        p=proof(24,2);p['extra_mm']=1.
        return original,p
    monkeypatch.setattr(phases,'prove_witness',prove)
    def speed(w,p):
        clock[0]=23
        promoted.append(w)
    result,_=phases.search_floor(original,base,identity,None,1.,False,plant,authority,road,
        lambda:None,lambda:30.,lambda e,d:logs.append((e,d)),
        lambda *_:pytest.fail('old clock must not update current margin'),
        speed,4,floor_lane=portfolio,current_clock=lambda:clock[0],
        store_previous_margin=lambda w,p:previous.append(w))
    assert result[0] is faster and promoted==[faster]
    assert portfolio.busy and lane.active and received_workers==workers
    assert portfolio.next_family_slot==(phases._DYNAMIC_MARGIN.index(family)+1)%3+1
    assert not previous
    lane.result=dict(event='result',q=np.c_[original.knots[:-1],original.commands],
                     info=dict(solver='target local residual',last_defect=0.),seconds=37.)
    portfolio.collect()
    assert previous==[original] and not portfolio.busy
    assert any(e=='margin_retry' and d['outcome']=='proved previous clock' for e,d in logs)
