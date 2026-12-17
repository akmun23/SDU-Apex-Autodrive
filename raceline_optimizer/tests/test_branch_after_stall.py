import pytest
from optimizer_literal_cold import TOL,should_branch_after_stall


def test_switches_only_when_tight_verified_parent_stalls_outside_near_closure():
    stalled=dict(solver='bounded local stall',last_defect=9.*TOL)
    assert should_branch_after_stall(stalled,4,{'extra_mm':.2})
    assert not should_branch_after_stall(stalled,1,{'extra_mm':.2})
    assert not should_branch_after_stall(stalled,4,None)
    assert not should_branch_after_stall(stalled,4,{'extra_mm':5.})
    assert not should_branch_after_stall(dict(stalled,last_defect=7.*TOL),4,{'extra_mm':.2})
    assert not should_branch_after_stall(dict(stalled,solver='proof reserve'),4,{'extra_mm':.2})


def test_cli_gives_portfolio_a_turn_then_can_restore_smaller_direct_cuts(tmp_path,monkeypatch):
    from contextlib import nullcontext
    import json
    from types import SimpleNamespace
    import numpy as np
    import optimizer_literal_cold as runner

    x=np.zeros((21,21));x[-1,2]=-2*np.pi
    w=runner.make_fixture([239]*19+[244],[[0.,.01]]*20,x,winding=-1,map_sha256='a'*64,
                           route_sha256='b'*64,model_sha256='c'*64)
    grid=SimpleNamespace(resolution=.05,origin=(0.,0.),yaw=0.,free=np.zeros((3,3),bool))
    route=SimpleNamespace(winding=-1,sha256='b'*64,gates=())
    a=SimpleNamespace(grid=grid,route=route,map_digest='a'*64)
    proof=dict(lap_s=4.785,extra_mm=.121,trace=np.zeros((1,21)),clearance_profile={})
    monkeypatch.setattr(runner,'prepare_authority',lambda *args,**kwargs:a)
    monkeypatch.setattr(runner,'NativeOrbit',lambda *args,**kwargs:SimpleNamespace(
        digest='c'*64,library='noop',prove=lambda *args,**kwargs:proof))
    monkeypatch.setattr(runner.tire_seed,'limits',lambda *args:None)
    monkeypatch.setattr(runner,'geos_footprint_session',lambda *args,**kwargs:nullcontext(None))
    monkeypatch.setattr(runner,'load_fixture',lambda *args,**kwargs:w)
    monkeypatch.setattr(runner,'save_durable_witness',lambda dest,w:dest.write_bytes(b'fixture'))
    monkeypatch.setattr(runner,'LiteralPrefixKernel',lambda *args,**kwargs:SimpleNamespace(raw=None))
    monkeypatch.setattr(runner,'condition',lambda q,*args:q)
    walked=[]
    def advance(q,N,target,limit):
        walked.append(target)
        return q,(*N[:-1],target-sum(N[:-1]))
    monkeypatch.setattr(runner,'advance',advance)
    monkeypatch.setattr(runner,'projection',lambda q,*args,**kwargs:(q,
        dict(solver='bounded local stall',last_defect=9.*TOL,iterations=1)))
    def search(*args,**kwargs):
        walked.append('portfolio')
        args[11]('margin_stop',{'reason':'tested portfolio exhausted'})
        return None,None
    monkeypatch.setattr(runner,'search_floor',search)
    out=tmp_path/'run'
    rc=runner.run(tmp_path,tmp_path/'map',tmp_path/'yaml',out,'clockwise',None,420.,tmp_path/'start')
    assert rc==0
    assert walked==[4781,'portfolio',4783,4784]
    summary=json.loads((out/'run-summary.json').read_text())
    assert summary['stop']=='tested portfolio and smaller cuts exhausted'
    assert summary['best']['lap_s']==4.785


def test_cli_validated_pending_candidate_runs_before_ordinary_cut(tmp_path,monkeypatch):
    from contextlib import nullcontext
    import json
    from types import SimpleNamespace
    import numpy as np
    import optimizer_literal_cold as runner

    x=np.zeros((21,21));x[-1,2]=-2*np.pi
    w=runner.make_fixture([239]*19+[244],[[0.,.01]]*20,x,winding=-1,map_sha256='a'*64,
                           route_sha256='b'*64,model_sha256='c'*64)
    proof=dict(lap_s=4.785,extra_mm=.121,trace=np.zeros((1,21)),clearance_profile={})
    track=SimpleNamespace(grid=SimpleNamespace(resolution=.05,origin=(0.,0.),yaw=0.,
                          free=np.zeros((3,3),bool)),map_digest='a'*64,
                          route=SimpleNamespace(winding=-1,sha256='b'*64,gates=()))
    monkeypatch.setattr(runner,'prepare_authority',lambda *a,**k:track)
    monkeypatch.setattr(runner,'NativeOrbit',lambda *a,**k:SimpleNamespace(
        digest='c'*64,library='noop',prove=lambda *a,**k:proof))
    monkeypatch.setattr(runner.tire_seed,'limits',lambda *a:None)
    monkeypatch.setattr(runner,'geos_footprint_session',lambda *a,**k:nullcontext(None))
    monkeypatch.setattr(runner,'load_fixture',lambda *a,**k:w)
    monkeypatch.setattr(runner,'save_durable_witness',lambda dest,w:dest.write_bytes(b'fixture'))
    checked=[]
    def matching(folder,**args):
        checked.append((folder,args))
        yield object()
    monkeypatch.setattr(runner,'matching_speed_drafts',matching)
    def advance(*a):
        pytest.fail('ordinary cut should not precede the validated pending draft')
    monkeypatch.setattr(runner,'advance',advance)
    out=tmp_path/'new'
    prefix=tmp_path/'old'
    def search(*args,**kw):
        assert kw['previous_log']==prefix/'run.jsonl'
        assert kw['pending_dir']==out/'pending'
        args[11]('margin_stop',{'reason':'tested portfolio exhausted'})
        return None,None
    monkeypatch.setattr(runner,'search_floor',search)
    assert runner.run(tmp_path,tmp_path/'map',tmp_path/'yaml',out,'clockwise',None,420.,prefix/'seed')==0
    assert len(checked)==1 and checked[0][0]==prefix/'pending'
    assert checked[0][1]['target_ms']==4784
    first=json.loads((out/'run.jsonl').read_text().splitlines()[0])
    assert first['target_ms']==4784
