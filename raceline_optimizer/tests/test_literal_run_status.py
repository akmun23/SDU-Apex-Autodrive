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
                           route_sha256='b'*64,model_sha256='c'*64,scales=runner.SCALES)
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
