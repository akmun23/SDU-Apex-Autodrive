"""Contract checks for the opt-in fixed-time proposer (no native solve required)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import spatial_producer as producer
from spatial_producer_geometry import vel


def setup_contract(tmp_path, monkeypatch):
    repo = tmp_path/'checkout'
    repo.mkdir()
    command, recursive = 'a'*64, 'b'*64
    paths = producer.BASE_GATE_FILES | producer.EXTRA_GATE_FILES | {
        f'build_task/command_ocp/command_ocp_{command[:20]}.so',
        f'build_task/source_witness/lib_apex_source_{recursive[:16]}.so',
    }
    for p in paths:
        f=repo/p
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text(p)
    monkeypatch.setattr(producer, '_source_keys', lambda _: (command,recursive))
    monkeypatch.setattr(producer, '_initialize_paths', lambda repo,out:(Path(repo),Path(out)))
    gates = {p:producer._sha(repo/p) for p in paths}
    w,m=tmp_path/'witness.npz',tmp_path/'test.pgm'
    w.write_bytes(b'witness')
    m.write_bytes(b'pgm')
    m.with_suffix('.yaml').write_text('resolution: .01')
    report = dict(status='source_witness_passed', trial_lap_s=192*.025,
                  source_plant_sha256=command, map_sha256=producer._sha(m),
                  required_margin_m=.06, rear_slip_limit=.21)
    r=tmp_path/'report.json'
    r.write_text(json.dumps(report))
    bind=dict(schema=producer.BINDING_SCHEMA,witness_sha256=producer._sha(w),
              report_sha256=producer._sha(r),map_sha256=producer._sha(m),
              yaml_sha256=producer._sha(m.with_suffix('.yaml')),source_plant_sha256=command,
              required_margin_m=.06,rear_slip_limit=.21,gate_file_sha256=gates)
    b=tmp_path/'policy-binding.json'
    b.write_text(json.dumps(bind))
    kw=dict(repo=repo,witness=w,map_path=m,output=tmp_path/'run',margin=.06,rear_slip_limit=.21,
            expected_contract=dict(binding=b,binding_sha256=producer._sha(b)))
    return kw,bind,report


def test_unbound_input_refused(tmp_path):
    with pytest.raises(ValueError,match='explicit parent binding'):
        producer._inputs(tmp_path/'w.npz',tmp_path/'m.pgm',None)


def test_pinned_input_cannot_relax_policy(tmp_path,monkeypatch):
    kw,binding,report=setup_contract(tmp_path,monkeypatch)
    inputs=producer._inputs(kw['witness'],kw['map_path'],kw['expected_contract'])
    table={k:producer._sha(p) for k,p in inputs.items()}
    for margin,slip in [(.05,.21),(.06,None),(.06,.22)]:
        with pytest.raises(ValueError,match='weaken'):
            producer._policy(table,binding,report,kw['expected_contract'],margin,slip)
    producer._policy(table,binding,report,kw['expected_contract'],.07,.20)
    table['witness.npz']='0'*64
    with pytest.raises(ValueError,match='witness.npz'):
        producer._policy(table,binding,report,kw['expected_contract'],.06,.21)


def test_exact_recursive_cache_key_is_pinned(tmp_path,monkeypatch):
    kw,binding,_=setup_contract(tmp_path,monkeypatch)
    assert producer._pin_gate(kw['repo'],binding)==binding['gate_file_sha256']
    monkeypatch.setattr(producer,'_source_keys',lambda _: ('a'*64,'c'*64))
    with pytest.raises(ValueError,match='selected in this exact checkout'):
        producer._pin_gate(kw['repo'],binding)


def test_cancellation_has_no_promotable_receipt(tmp_path,monkeypatch):
    kw,_,_=setup_contract(tmp_path,monkeypatch)
    with pytest.raises(producer.SpatialProducerCancelled):
        producer.run_spatial_proposer(**kw,cancel_requested=lambda:True)
    receipt=json.loads((kw['output']/'proposal.json').read_text())
    assert receipt['result']=='cancelled' and receipt['candidate'] is None
    with pytest.raises(ValueError,match='non-terminal'):
        producer.read_proposal_receipt(**kw)


def test_forged_external_artifact_cannot_resume(tmp_path,monkeypatch):
    kw,binding,report=setup_contract(tmp_path,monkeypatch)
    out=kw['output'];frozen=out/'inputs';frozen.mkdir(parents=True)
    inputs=producer._inputs(kw['witness'],kw['map_path'],kw['expected_contract'])
    for n,p in inputs.items():
        (frozen/n).write_bytes(p.read_bytes())
    # Hashes and policy in the receipt agree, but a claimed baseline witness
    # points outside its own run. Resumption must never read that artifact.
    p=dict(schema=producer.SCHEMA,stage='done',result='no_improvement',unity_validated=False,
           runtime_promoted=False,policy=dict(margin=.06,rear_slip_limit=.21),
           inputs={n:producer._sha(f) for n,f in inputs.items()},gate_files=binding['gate_file_sha256'],
           producer_files=producer._producer_files(),source_sha256=binding['source_plant_sha256'],
           baseline=dict(passed=True,witness=str(kw['witness']),report=str(inputs['report.json']),
                         binding=str(inputs['policy-binding.json'])),candidate=None)
    (out/'proposal.json').write_text(json.dumps(p))
    with pytest.raises(ValueError,match='outside its own output'):
        producer.read_proposal_receipt(**kw)


def test_cyclic_speed_envelope_matches_independent_relaxation():
    rng=np.random.default_rng(42)
    for count in (17,53,192):
        step=rng.uniform(.015,.10,count)
        curvature=rng.uniform(-2.,2.,count)
        ours,elapsed=vel(step,curvature)
        expected=np.minimum(144.,12./np.maximum(np.abs(curvature),1e-10))
        for _ in range(count):
            for i in range(count):
                j=(i+1)%count
                expected[j]=min(expected[j],expected[i]+8*step[i])
                expected[i]=min(expected[i],expected[j]+14*step[i])
        np.testing.assert_allclose(ours**2,expected,rtol=1e-12,atol=1e-12)
        assert elapsed == pytest.approx(np.sum(2*step/(ours+np.roll(ours,-1))))
