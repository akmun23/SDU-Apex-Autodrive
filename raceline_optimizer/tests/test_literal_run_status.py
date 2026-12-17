"""Small deterministic tests without building or running the native solver."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import optimizer_literal_cold as runner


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


def test_malformed_resume_does_not_promote(tmp_path,monkeypatch):
    grid=SimpleNamespace(resolution=.05,origin=(0.,0.),yaw=0.,image=np.zeros((3,3)),free=np.zeros((3,3),bool))
    route=SimpleNamespace(winding=-1,sha256='b'*64,gates=())
    a=SimpleNamespace(grid=grid,route=route,map_digest='a'*64)
    monkeypatch.setattr(runner,'prepare_authority',lambda *a,**k: a_static)
    a_static=a
    monkeypatch.setattr(runner,'NativeOrbit',lambda *a,**k: SimpleNamespace(digest='c'*64))
    monkeypatch.setattr(runner.tire_seed,'limits',lambda *a,**k: None)
    monkeypatch.setattr(runner,'geos_footprint_session',lambda *a,**k: nullcontext(None))
    broken=tmp_path/'broken.npz'
    broken.write_text('not a zip')
    out=tmp_path/'run'
    rc=runner.run(tmp_path,tmp_path/'map',tmp_path/'yaml',out,'clockwise',None,60.,broken)
    assert rc==2
    summary=json.loads((out/'run-summary.json').read_text())
    assert summary['stop']=='search error' and 'zip' in summary['failure'].lower()
    assert summary['best'] is None and not list(out.glob('*.npz'))


def test_publish_witness_exclusive(tmp_path):
    p=tmp_path/'witness.npz'
    x=np.zeros((3,21))
    x[-1,2]=-2*np.pi
    w=runner.make_fixture([1,2],[[0.,.01],[0.,.01]],x,winding=-1,map_sha256='a'*64,
                           route_sha256='b'*64,model_sha256='c'*64)
    runner.save_durable_witness(p,w)
    before=p.read_bytes()
    with pytest.raises(FileExistsError):runner.save_durable_witness(p,w)
    assert p.read_bytes()==before
    assert not list(tmp_path.glob('*.tmp'))



def test_resume_cut_policy_is_default():
    assert runner.resume_first_cut(4772, 144.9)==1
    assert runner.resume_first_cut(4772, 145.)==4


def test_literal_cli_has_no_adaptive_switch(monkeypatch, capsys):
    monkeypatch.setattr(sys,'argv',['optimizer_literal_cold.py','--help'])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code==0
    assert '--adaptive-phases' not in capsys.readouterr().out


def test_direct_near_checkpoint_publishes_only_exact_proof(tmp_path,monkeypatch):
    x=np.zeros((21,21));x[-1,2]=-2*np.pi
    w=runner.make_fixture([239]*19+[243],[[0.,.01]]*20,x,winding=-1,map_sha256='a'*64,
                           route_sha256='b'*64,model_sha256='c'*64)
    new=runner.make_fixture([242]+[239]*19,[[0.,.01]]*20,x,winding=-1,map_sha256='a'*64,
                             route_sha256='b'*64,model_sha256='c'*64)
    proof=dict(lap_s=4.784,extra_mm=.953,trace=np.zeros((1,21)),clearance_profile={})
    repaired_proof=dict(lap_s=4.783,extra_mm=.12,trace=np.ones((1,21)),clearance_profile={})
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
    monkeypatch.setattr(runner,'LiteralPrefixKernel',lambda *a,**k:SimpleNamespace(raw=None))
    monkeypatch.setattr(runner,'condition',lambda q,*a:q)
    walked=[]
    def advance(q,N,target,limit):
        walked.append((N,target))
        return q,(*N[:-1],target-sum(N[:-1]))
    monkeypatch.setattr(runner,'advance',advance)
    def project(q,*a,try_qualify,**k):
        if len(walked)>1:raise TimeoutError()
        assert try_qualify(q,11.9*runner.TOL)
        return q,dict(solver='qualified progress checkpoint',last_defect=11.9*runner.TOL,iterations=1)
    monkeypatch.setattr(runner,'projection',project)
    def rescue(plant,auth,road,draft,poll,remaining,emit,*,max_origins):
        assert max_origins==1 and sum(draft.ticks)==4783
        assert tuple(draft.ticks)!=tuple(new.ticks)
        return new,repaired_proof
    monkeypatch.setattr(runner,'rescue_joint_seam',rescue)
    out=tmp_path/'run'
    rc=runner.run(tmp_path,tmp_path/'map',tmp_path/'yaml',out,'clockwise',None,100.,tmp_path/'start')
    assert rc==0
    assert walked==[(w.ticks,4783),(new.ticks,4782)]
    rows=[json.loads(i) for i in (out/'run.jsonl').read_text().splitlines()]
    result=next(row for row in rows if row['event']=='candidate')
    assert result['early_joint_seam'] and result['verified']['lap_s']==4.783
    assert rows[-1]['best']['lap_s']==4.783


@pytest.mark.parametrize('stop_at', ['reserve','project timeout','proof timeout'])
def test_direct_draft_resumes_via_cli_only_after_exact_parent_and_schedule(tmp_path,monkeypatch,stop_at):
    from optimizer_pending_candidate import direct_draft_spec,load_draft,save_draft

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
    repairs=[]
    def refuse_repair(*args,**kwargs):
        repairs.append(state['mode'])
        return None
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
    def project(q,*args,remember,**opts):
        remember(q)
        if state['mode']=='save':
            good=q.copy();good[2,0]=.271;remember(good)
            rejected=good.copy();rejected[2,0]=.999
            if stop_at=='project timeout':raise TimeoutError()
            if stop_at=='proof timeout':return good,dict(solver='target local residual',last_defect=0.,iterations=2)
            return good,dict(solver='proof reserve',last_defect=1.,iterations=2)
        if state['mode'] in ('wrong','forged'):
            assert q[2,0]==0.
            assert not opts['try_qualify'](q,13.*runner.TOL)
            assert repairs==[]
            raise TimeoutError()
        if state['resumed']:raise TimeoutError()
        state['resumed']=True
        assert q[2,0]==pytest.approx(.271)
        assert not opts['try_qualify'](q,16.1*runner.TOL)
        assert repairs==[]
        assert not opts['try_qualify'](q,13.*runner.TOL)  # helper refuses
        assert not opts['try_qualify'](q,14.*runner.TOL)  # one probe only
        assert repairs==['resume']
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
    monkeypatch.setattr(runner,'rescue_joint_seam',refuse_repair)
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


def test_verified_direct_steps_reopen_larger_cuts():
    cut, streak = 1, 0
    proposed = []
    for _ in range(10):
        proposed.append(cut)
        cut, streak, _ = runner.verified_direct_cut(cut, 9470, .7, 3.4, True, streak)
    assert proposed == [1, 1, 1, 2, 2, 2, 4, 4, 4, 8]
    assert runner.verified_direct_cut(1, 9468, .7, 3.4, False, 2) == (1, 0, False)
    assert runner.verified_direct_cut(64, 9467, .7, 3.4, True, 2) == (80, 0, True)
    assert runner.verified_direct_cut(80, 9467, .7, 3.4, True, 2) == (80, 0, False)
    assert runner.verified_direct_cut(80, 9467, 20., 3.4, True, 2) == (250, 0, False)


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
