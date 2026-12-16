from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import optimizer_exact_seam as seam


def candidate_fixture():
    return SimpleNamespace(
        knots=np.zeros((3,21)),commands=np.full((2,2),.2),ticks=(2,2),winding=-1,
        map_sha256='map',route_sha256='route',model_sha256='model')


def test_closure_correction_still_requires_independent_proof():
    witness=candidate_fixture()
    actual_trace=np.zeros((5,21))
    actual_trace[-1,2]=-2*np.pi
    correction=(actual_trace[0],witness.commands,actual_trace,np.zeros(21),.051)
    plant=SimpleNamespace(prove=lambda *_a,**_k: (_ for _ in ()).throw(ValueError('map rejected')))
    events=[]
    with patch.object(seam,'improve',return_value=correction), \
         patch.object(seam,'make_fixture',return_value='proposal') as make:
        output=seam.rescue_recursive_seam(plant,None,SimpleNamespace(footprint=None),witness,
                     lambda:None,lambda name,row:events.append((name,row)),seconds=10)
    assert output is None
    assert make.call_args.args[0]==witness.ticks
    assert make.call_args.args[2][-1,2]==-2*np.pi
    assert events==[('seam_repair_refused',{'reason':'map rejected'})]


def test_short_budget_does_not_run_correction():
    with patch.object(seam,'improve') as improve:
        output=seam.rescue_recursive_seam(None,None,None,candidate_fixture(),lambda:None,
                                         lambda *_:None,seconds=4)
    assert output is None and not improve.called


def test_seam_uses_actual_directed_lap_end():
    x=np.arange(21,dtype=float); end=x.copy()
    end[2]-=2*np.pi
    end[0]+=.001
    out=seam.seam(end,x,-1)
    assert np.isclose(out[0],.001)
    np.testing.assert_array_equal(out[1:],0.)


def test_success_exports_repaired_tape_at_original_clock():
    w=candidate_fixture()
    trace=np.zeros((5,21))
    trace[1:4,0]=[.1,.2,.3]
    trace[-1,2]=-2*np.pi
    controls=np.full((2,2),.3)
    correction=(trace[0],controls,trace,np.zeros(21),.051)
    checked={'lap_s':.004,'extra_mm':1.}
    def prove(candidate,authority,*,poll):
        poll()
        assert candidate=='repaired-orbit'
        assert authority=='map-authority'
        return checked
    plant=SimpleNamespace(prove=prove)
    with patch.object(seam,'improve',return_value=correction), \
         patch.object(seam,'make_fixture',return_value='repaired-orbit') as make:
        assert seam.rescue_recursive_seam(plant,'map-authority',SimpleNamespace(footprint=None),w,
                  lambda:None,lambda *_:None,seconds=10)==('repaired-orbit',checked)
    ticks, commands, knots=make.call_args.args
    assert ticks==w.ticks
    np.testing.assert_array_equal(commands,controls)
    assert knots[1,0]==.2


def test_variable_selection_allows_short_legal_orbits():
    q=np.zeros((2,23))
    q[:,22]=.2
    assert seam.variables(q)


def test_propagate_reads_the_production_sample_fields():
    from optimizer_periodic_replay import Sample
    x=[0.]*21
    x[3]=3.
    increments=[]
    def spawn(initial):
        def step(u):
            increments.append(u)
            y=list(initial)
            y[0]=.003*len(increments)
            return Sample(tuple(y),(0.,)*8,1,(0.,)*4,(0.,)*2)
        return step
    end,trace=seam.propagate(SimpleNamespace(_spawn=spawn),x,
                           ((.1,.2),(.2,.3)),(2,2),True,lambda:None)
    assert len(increments)==4
    np.testing.assert_allclose(trace[:,0],[0.,.003,.006,.009,.012])
    assert np.isclose(end[0],.012)

