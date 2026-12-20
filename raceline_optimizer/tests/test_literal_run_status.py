"""Small deterministic tests without building or running the native solver."""
from contextlib import nullcontext
import json
from types import SimpleNamespace
import numpy as np
import pytest

from raceline_optimizer.search import literal_cold as runner


def test_setup_error_still_has_final_status(tmp_path,monkeypatch):
    def fail(*args,**kwargs):
        raise ValueError('example invalid map')
    monkeypatch.setattr(runner,'prepare_authority',fail)
    out=tmp_path/'run'
    rc=runner.run(tmp_path,tmp_path/'map',tmp_path/'yaml',out,'clockwise',None,60.)
    assert rc==2
    summary=json.loads((out/'run-summary.json').read_text())
    assert summary['stop']=='search error' and summary['failure']=='example invalid map'
    assert summary['best'] is None
    assert json.loads((out/'run.jsonl').read_text().splitlines()[-1])['event']=='complete'


def test_direct_draft_resumes_via_cli_only_after_exact_parent_and_schedule(tmp_path,monkeypatch):
    from raceline_optimizer.search.drafts import direct_draft_spec,load_draft,save_draft

    x=np.zeros((21,21));x[:,3]=.8;x[-1,2]=-2*np.pi
    parent=runner.make_fixture([239]*19+[243],[[0.,.03]]*20,x,winding=-1,map_sha256='a'*64,
                              route_sha256='b'*64,model_sha256='c'*64)
    expected=(*parent.ticks[:-1],242)
    forged=(238,*parent.ticks[1:])
    assert sum(expected)==sum(forged)==4783 and expected!=forged
    proof=dict(lap_s=4.784,extra_mm=.953,trace=np.zeros((1,21)),clearance_profile={})
    different=dict(proof,trace=np.full((1,21),2.))
    new_proof=dict(proof,lap_s=4.783,trace=np.ones((1,21)))
    track=SimpleNamespace(grid=SimpleNamespace(resolution=.05,origin=(0.,0.),yaw=0.,
                          free=np.zeros((3,3),bool)),map_digest='a'*64,
                          route=SimpleNamespace(winding=-1,sha256='b'*64,gates=()))
    state=dict(mode='save', advances=[], proofs=[], resumed=False)
    def prove(w,*a,**k):
        state['proofs'].append(w.ticks)
        if sum(w.ticks)==4784:return different if state['mode']=='wrong' else proof
        if state['mode']=='save':raise TimeoutError()
        assert state['mode']=='resume' and w.ticks==expected
        assert w.knots[2][0]==pytest.approx(.314)
        return new_proof
    def advance(q,N,target,limit):
        state['advances'].append((N,target))
        return q,(*N[:-1],target-sum(N[:-1]))
    def project(q,*args,remember,**kwargs):
        remember(q)
        if state['mode']=='save':
            good=q.copy();good[2,0]=.271;remember(good)
            return good,dict(solver='target local residual',last_defect=0.,iterations=2)
        if state['mode'] in ('wrong','forged'):
            assert q[2,0]==0.
            raise TimeoutError()
        if state['resumed']:raise TimeoutError()
        state['resumed']=True
        assert q[2,0]==pytest.approx(.271)
        q=q.copy();q[2,0]=.314;remember(q)
        return q,dict(solver='target local residual',last_defect=0.,iterations=1)
    monkeypatch.setattr(runner,'prepare_authority',lambda *a,**k:track)
    monkeypatch.setattr(runner,'NativeOrbit',lambda *a,**k:SimpleNamespace(digest='c'*64,library='noop',prove=prove))
    monkeypatch.setattr(runner.tire_seed,'limits',lambda *a:None)
    monkeypatch.setattr(runner,'geos_footprint_session',lambda *a,**k:nullcontext(None))
    monkeypatch.setattr(runner,'LiteralPrefixKernel',lambda *a,**k:SimpleNamespace(raw=None))
    monkeypatch.setattr(runner,'condition',lambda q,*a:q)
    monkeypatch.setattr(runner,'advance',advance)
    monkeypatch.setattr(runner,'projection',project)
    monkeypatch.setattr(runner,'search_floor',lambda *a,**k:(None,None))
    seed=tmp_path/'seed.npz'
    runner.save_durable_witness(seed,parent)
    def run(name,source,seconds=100.):
        dest=tmp_path/name
        assert runner.run(tmp_path,tmp_path/'map',tmp_path/'yaml',dest,'clockwise',None,seconds,source)==0
        entries=[json.loads(line) for line in (dest/'run.jsonl').read_text().splitlines()]
        return dest,entries
    old,entries=run('old',seed)
    assert entries[-1]['best']['lap_s']==4.784
    saved=[r for r in entries if r['event']=='direct_pending_saved']
    assert len(saved)==1
    baseline=old/entries[-1]['best']['witness']
    ident,name=direct_draft_spec('c'*64,'a'*64,'b'*64,runner.trace_identity(proof),expected)
    assert (old/'pending'/name).is_file() and saved[0]['file']==name
    accepted,N=load_draft(old/'pending'/name,ident)
    assert N==expected and accepted[2,0]==pytest.approx(.271)
    # Put an internally consistent but wrong advance schedule first, so that
    # resume must reject it and find the true draft rather than blindly load it.
    wrong_ident,wrong_name=direct_draft_spec('c'*64,'a'*64,'b'*64,runner.trace_identity(proof),forged)
    assert wrong_name!=name
    forged_home=tmp_path/'forged-source';forged_home.mkdir()
    forged_base=forged_home/baseline.name
    forged_base.write_bytes(baseline.read_bytes())
    (forged_home/'pending').mkdir()
    save_draft(forged_home/'pending'/wrong_name,wrong_ident,accepted,forged)
    state.update(mode='forged',advances=[],proofs=[])
    _,entries=run('forged',forged_base)
    assert entries[-1]['best']['lap_s']==4.784
    assert any(e['event']=='direct_pending_refusal' for e in entries)
    assert not any(e['event']=='direct_pending_resume' for e in entries)
    assert state['proofs']==[parent.ticks]
    state.update(mode='wrong',advances=[],proofs=[])
    _,entries=run('wrong',baseline)
    assert entries[-1]['best']['lap_s']==4.784
    assert not any(e['event']=='direct_pending_resume' for e in entries)
    assert state['proofs']==[parent.ticks]
    state.update(mode='resume',advances=[],proofs=[])
    _,entries=run('resumed',baseline,seconds=360.)
    assert entries[-1]['best']['lap_s']==4.783
    assert any(e['event']=='direct_pending_resume' and e['file']==name for e in entries)
    assert state['proofs']==[parent.ticks,expected]
    assert all(t==4783 for _,t in state['advances'][:-1])
    assert state['advances'][-1]==(expected,4782)


def test_cli_shifts_to_larger_cut_after_proofs_and_keeps_parent_on_refusal(tmp_path, monkeypatch):
    x=np.zeros((41,21)); x[:,3]=.8; x[-1,2]=2*np.pi
    w=runner.make_fixture([237]*39+[227],[[0.,.03]]*40,x,winding=1,
                          map_sha256='a'*64,route_sha256='b'*64,model_sha256='c'*64)
    track=SimpleNamespace(grid=SimpleNamespace(resolution=.05,origin=(0.,0.),yaw=0.,
                          free=np.zeros((3,3),bool)),map_digest='a'*64,
                          route=SimpleNamespace(winding=1,sha256='b'*64,gates=()))
    used=[]
    def prove(witness,*args,**kwargs):
        clock=sum(witness.ticks)
        if clock==9465:
            raise ValueError('literal 50 mm proof required')
        return dict(lap_s=clock*.001,extra_mm=.7,trace=np.full((2,21),clock),clearance_profile={})
    def advance(q,ticks,target,lim):
        used.append((sum(ticks),target))
        return q,(*ticks[:-1],target-sum(ticks[:-1]))
    def project(q,*args,**kwargs):
        if len(used)>5:raise TimeoutError()
        return q,dict(solver='target local residual',last_defect=0.,iterations=3)
    monkeypatch.setattr(runner,'prepare_authority',lambda *a,**k:track)
    monkeypatch.setattr(runner,'NativeOrbit',lambda *a,**k:SimpleNamespace(digest='c'*64,library=None,prove=prove))
    monkeypatch.setattr(runner.tire_seed,'limits',lambda *a:None)
    monkeypatch.setattr(runner,'geos_footprint_session',lambda *a,**k:nullcontext(None))
    monkeypatch.setattr(runner,'load_fixture',lambda *a,**k:w)
    monkeypatch.setattr(runner,'save_durable_witness',lambda dest,w:dest.write_bytes(b'fixture'))
    monkeypatch.setattr(runner,'LiteralPrefixKernel',lambda *a,**k:SimpleNamespace(raw=None))
    monkeypatch.setattr(runner,'condition',lambda q,*a:q)
    monkeypatch.setattr(runner,'advance',advance)
    monkeypatch.setattr(runner,'projection',project)
    out=tmp_path/'run'
    rc=runner.run(tmp_path,tmp_path/'map',tmp_path/'yaml',out,'counterclockwise',None,100.,tmp_path/'start')
    assert rc==0
    assert used==[(9470,9469),(9469,9468),(9468,9467),(9467,9465),(9467,9466),(9466,9465)]
    rows=[json.loads(i) for i in (out/'run.jsonl').read_text().splitlines()]
    assert [(r['from_ms'],r['to_ms'],r['parent_ms']) for r in rows if r['event']=='direct_cut_growth']==[(1,2,9467)]
    assert rows[-1]['best']['lap_s']==pytest.approx(9.466)


def test_same_clock_prefers_wider_verified_line():
    speed = dict(lap_s=4.774000000000001, extra_mm=.987)
    wide = dict(lap_s=4.774, extra_mm=2.129)
    assert runner.preferred_result(speed, wide) is wide
    assert runner.preferred_result(speed, dict(wide, lap_s=4.775)) is speed


@pytest.mark.parametrize('proof_ready', [False, True])
def test_direct_sidecar_rearms_from_current_verified_parent(tmp_path, monkeypatch, proof_ready):
    from raceline_optimizer.proposals.portfolio_lane import LaneTerminal
    from raceline_optimizer.proposals import portfolio_lane
    x = np.zeros((21, 21))
    x[:, 3], x[-1, 2] = .8, -2*np.pi
    w = runner.make_fixture((245,)*19 + (235,), [[0., .03]]*20, x, winding=-1,
                            map_sha256='a'*64, route_sha256='b'*64, model_sha256='c'*64)
    grid = SimpleNamespace(resolution=.05, origin=(0., 0.), yaw=0., free=np.zeros((3, 3), bool))
    authority = SimpleNamespace(grid=grid, map_digest='a'*64,
                                route=SimpleNamespace(winding=-1, sha256='b'*64, gates=()))
    proofs, launches, kernels, targets = [], [], [], []

    def prove(witness, *_a, **_kw):
        clock = sum(witness.ticks)
        proofs.append(clock)
        return dict(lap_s=clock*.001, extra_mm=.9, trace=np.full((2, 21), clock), clearance_profile={})

    def advance(q, ticks, goal, _lim):
        if goal == 4805:  # Stop this deterministic chain after its second proof.
            return None
        staged = list(ticks)
        remaining = sum(ticks) - goal
        for i in reversed(range(len(staged))):
            take = min(remaining, staged[i] - 1)
            staged[i] -= take
            remaining -= take
        assert remaining == 0
        return q, tuple(staged)

    class Lane:
        active = False

        def start(self, request, identity):
            assert not self.active and kernels[-1] + request.workers == 4
            i = len(launches)
            parent_clock, goal = [(4890, 4850), (4810, 4809), (4809, 4807)][i]
            assert sum(request.ticks) == goal
            assert identity['parent'] == runner.trace_identity(dict(trace=np.full((2, 21), parent_clock)))
            launches.append(goal)
            self.request, self.identity, self.active = request, identity, True

        def drain(self):
            if not self.active or len(kernels) == 1:
                return [], None
            if sum(self.request.ticks) == 4807 and len(kernels) < 3:
                return [], None
            self.active = False
            result = dict(event='result', q=self.request.q, ticks=self.request.ticks,
                          info=dict(last_defect=0., solver='target local residual'))
            return [], LaneTerminal(self.identity, result)

        close = drain

    def kernel(_library, ticks, *, workers):
        kernels.append(workers)
        targets.append(sum(ticks))
        return SimpleNamespace(raw=None)

    def project(q, *_args, observe, remember, **_opts):
        remember(q)
        n = len(kernels)
        if n == 1:
            assert not observe(128, 99.*runner.TOL, .051)
            return q, dict(last_defect=0., solver='target local residual', iterations=129)
        if n == 2:
            assert not observe(128, 99.*runner.TOL, .051)  # 4850 < 4890, but not < 4810.
            if proof_ready:
                defect = runner.TOL / 10  # Proof-ready, but above projection's own target.
                assert observe(129, defect, .051)
                return q, dict(last_defect=defect, solver='sidecar handoff', iterations=129)
            assert observe(129, 99.*runner.TOL, .051)
            return q, dict(last_defect=99.*runner.TOL, solver='sidecar handoff', iterations=129)
        if n == 3 and not proof_ready:
            assert observe(1, 99.*runner.TOL, .051)
            return q, dict(last_defect=99.*runner.TOL, solver='sidecar handoff', iterations=1)
        assert not observe(1, 99.*runner.TOL, .051)
        raise TimeoutError()

    monkeypatch.setattr(portfolio_lane, 'PortfolioLane', Lane)
    monkeypatch.setattr(runner, 'prepare_authority', lambda *_a, **_kw: authority)
    monkeypatch.setattr(runner, 'NativeOrbit', lambda *_: SimpleNamespace(digest='c'*64, library='none', prove=prove))
    monkeypatch.setattr(runner.tire_seed, 'limits', lambda *_: None)
    monkeypatch.setattr(runner, 'geos_footprint_session', lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr(runner, 'resume_first_cut', lambda *_: 80)
    monkeypatch.setattr(runner, 'advance', advance)
    monkeypatch.setattr(runner, 'condition', lambda q, *_: q)
    monkeypatch.setattr(runner, 'LiteralPrefixKernel', kernel)
    monkeypatch.setattr(runner, 'projection', project)
    source, out = tmp_path/'parent.npz', tmp_path/'run'
    runner.save_durable_witness(source, w)
    assert runner.run(tmp_path, tmp_path/'map', tmp_path/'yaml', out, 'clockwise', None, 360., source, workers=4) == 0
    rows = [json.loads(line) for line in (out/'run.jsonl').read_text().splitlines()]
    assert launches == [4850, 4809, 4807]
    assert [row['target_ms'] for row in rows if row['event'] == 'direct_attempt_start'] == targets
    assert any(row['event'] == 'direct_attempt_progress' and row['stage'] == 'verifying' for row in rows)
    promoted = [row['lap_s'] for row in rows if row['event'] == 'direct_sidecar_promoted']
    if proof_ready:
        assert proofs == [4890, 4810, 4850, 4809, 4730, 4807]
        assert promoted == [] and rows[-1]['best']['lap_s'] == pytest.approx(4.730)
    else:
        from raceline_optimizer.search.drafts import direct_draft_spec, load_draft
        assert targets == [4810, 4730, 4769, 4767]
        assert proofs == [4890, 4810, 4850, 4809, 4807]
        assert promoted == pytest.approx([4.809, 4.807])
        assert rows[-1]['best']['lap_s'] == pytest.approx(4.807)
        checkpoint = next(row for row in rows if row['event'] == 'direct_pending_saved' and row['target_ms'] == 4730)
        trace = runner.trace_identity(dict(trace=np.full((2, 21), 4810)))
        exact = advance(None, w.ticks, 4730, None)[1]
        ident, name = direct_draft_spec('c'*64, 'a'*64, 'b'*64, trace, exact)
        assert checkpoint['parent'] == trace and checkpoint['file'] == name
        assert load_draft(out/'pending'/name, ident)[1] == exact
