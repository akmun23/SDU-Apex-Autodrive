from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from raceline_optimizer.proposals import seam_repair as seam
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


def test_only_literal_wall_failure_can_trigger_opted_in_repair(monkeypatch):
    from raceline_optimizer.search import phase_search as phases
    seen = []
    def repair(*_a, **kw):
        seen.append(kw['workers'])
        return ('same-clock-witness', 'independent-proof')

    def prove(*_a, **_kw):
        raise ValueError(reason)

    monkeypatch.setattr(phases, 'refine_literal_wall', repair)
    w, plant = SimpleNamespace(ticks=(4, 4)), SimpleNamespace(prove=prove)
    args = (w, plant, None, None, lambda: None, lambda: 9., lambda *_: None)
    reason = 'literal 50 mm proof required'
    assert phases.prove_witness(*args) is None
    assert phases.prove_witness(*args, workers=4) == ('same-clock-witness', 'independent-proof')
    reason = 'A physical trace must cross every selected route gate exactly once.'
    assert phases.prove_witness(*args, workers=4) is None
    assert seen == [4]
