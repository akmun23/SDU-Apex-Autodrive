"""Carry only the residual for the accepted iterate, never a rejected trial."""
import json
import casadi as ca
import numpy as np
import pytest
import spatial_producer_projection as projection


@pytest.mark.parametrize('bad_trial',[None,'raise','nan'])
def test_exact_iterate_uses_only_accepted_residual(tmp_path,monkeypatch,bad_trial):
    count=8
    seed=tmp_path/'seed.npz'
    state=np.zeros((21,count+1))
    state[0]=1.25
    state[2]=np.linspace(0.,2*np.pi,count+1)
    controls=np.zeros((2,count))
    controls[1]=.5
    np.savez(seed,state=state,controls=controls,source_sha256='a'*64)
    z=ca.MX.sym('z',23)
    # A nonlinear source with the periodic fixed point x=1.
    nxt=ca.vertcat(z[0]+.2*(z[0]**2-1.),z[1],z[2]+2*np.pi/count,z[3:21])
    f=ca.Function('test_fixed_source',[z],[nxt])
    probes=[]
    class RecordedSource:
        def __call__(self,z):
            return f(z)
        def map(self,*args):
            mapped=f.map(*args)
            def evaluate(z):
                probes.append(np.asarray(z).copy())
                if len(probes)==2 and bad_trial=='raise':
                    raise RuntimeError('synthetic invalid first line-search trial')
                result=mapped(z)
                return np.full(result.shape,np.nan) if len(probes)==2 and bad_trial=='nan' else result
            return evaluate
    monkeypatch.setattr(projection,'production_command_map',lambda *_:(RecordedSource(),'a'*64))
    out=tmp_path/'projected'
    polls=[]
    err=projection.project(seed,out,repo=tmp_path,map_path=None,margin=.05,poll=lambda:polls.append(True))
    history=json.loads((out/'projection.json').read_text())['history']
    assert len(history)>=3 and err<4e-7
    # One initial residual, one line-search residual per accepted step, one
    # optional rejected trial and a deliberately fresh final dynamics check.
    assert len(probes)==len(history)+1+(bad_trial is not None)
    assert len(polls)==len(history)+len(probes)-2
    np.testing.assert_array_equal(probes[-1],probes[-2])
    if bad_trial:
        assert not np.array_equal(probes[1],probes[2])
    with np.load(out/'witness.npz',allow_pickle=False) as d:
        np.testing.assert_allclose(d['state'][0],1.,atol=2e-6,rtol=0.)
        np.testing.assert_array_equal(d['controls'],controls)
