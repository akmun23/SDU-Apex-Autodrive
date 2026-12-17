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
