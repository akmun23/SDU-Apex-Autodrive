import numpy as np
import pytest
from optimizer_wall_refinement import add_wall_probes


def test_selects_failing_turn_ticks_without_dropping_existing_samples():
    c=np.full(13,.08)
    c[0]=.049
    c[5]=.048
    c[6]=.0499
    c[9]=.0502
    probes={(1,2):.05075}
    chosen=add_wall_probes(probes,(4,4,4),c)
    assert chosen==[5,0,9]
    assert set(probes)=={(1,2),(1,1),(0,0),(2,1)}
    assert all(v>=.05075 for v in probes.values())


def test_dense_probe_can_select_the_unreset_final_tick_separately():
    c=np.full(7,.06)
    c[6]=.04999
    probes={}
    assert add_wall_probes(probes,(3,3),c)==[6]
    assert set(probes)=={(1,3)}


def test_dense_probe_rejects_bad_trace_shape():
    with pytest.raises(ValueError):
        add_wall_probes({},(3,3),[.05,.05])


def test_only_literal_wall_failure_can_trigger_opted_in_repair(monkeypatch):
    from types import SimpleNamespace
    import optimizer_phase_search as phases

    seen=[]
    def repair(*args,**kwargs):
        seen.append((args,kwargs))
        return ('same-clock-witness','independent-proof')
    monkeypatch.setattr(phases,'refine_literal_wall',repair)
    w=SimpleNamespace(ticks=(4,4))
    emit=lambda *a:None
    def verify(*a,**k):
        raise ValueError('literal 50 mm proof required')
    plant=SimpleNamespace(prove=verify)
    assert phases._prove(w,plant,None,None,lambda:None,lambda:9.,emit) is None
    assert not seen
    assert phases._prove(w,plant,None,None,lambda:None,lambda:9.,emit,workers=4)==('same-clock-witness','independent-proof')
    assert seen[-1][1]['workers']==4
    def bad_gate(*a,**k):
        raise ValueError('A physical trace must cross every selected route gate exactly once.')
    plant.prove=bad_gate
    assert phases._prove(w,plant,None,None,lambda:None,lambda:9.,emit,workers=4) is None
    assert len(seen)==1
