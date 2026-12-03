"""Contract checks for the opt-in fixed-time proposer (no native solve required)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import spatial_producer as producer
from spatial_producer_geometry import vel


def write_witness(path, count, digest='a'*64, dt=.025, *, state_count=None):
    state = np.zeros((21,(count if state_count is None else state_count)+1))
    state[2,-1] = 2*np.pi
    state[3] = 2.
    controls = np.zeros((2,count))
    controls[1] = .25
    np.savez(path,state=state,controls=controls,source_sha256=digest,dt_s=dt,
             schema='production-command-ocp/v1')


def setup_contract(tmp_path, monkeypatch, count=194):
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
    write_witness(w,count,digest=command)
    m.write_bytes(b'pgm')
    m.with_suffix('.yaml').write_text('resolution: .01')
    report = dict(status='source_witness_passed', trial_lap_s=count*.025,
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
            producer._policy(table,binding,report,kw['expected_contract'],margin,slip,count=194)
    producer._policy(table,binding,report,kw['expected_contract'],.07,.20,count=194)
    table['witness.npz']='0'*64
    with pytest.raises(ValueError,match='witness.npz'):
        producer._policy(table,binding,report,kw['expected_contract'],.06,.21,count=194)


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
           runtime_promoted=False,hold_count=194,policy=dict(margin=.06,rear_slip_limit=.21),
           inputs={n:producer._sha(f) for n,f in inputs.items()},gate_files=binding['gate_file_sha256'],
           producer_files=producer._producer_files(),source_sha256=binding['source_plant_sha256'],
           baseline=dict(passed=True,witness=str(kw['witness']),report=str(inputs['report.json']),
                         binding=str(inputs['policy-binding.json'])),candidate=None)
    (out/'proposal.json').write_text(json.dumps(p))
    with pytest.raises(ValueError,match='outside its own output'):
        producer.read_proposal_receipt(**kw)


@pytest.mark.parametrize('count',[30,192,194,512])
def test_count_comes_from_commands_and_checks_candidate(tmp_path,count):
    witness=tmp_path/'a.npz'
    write_witness(witness,count)
    x,winding,n=producer._witness_arrays(witness,'a'*64)
    assert x.shape==(21,count+1) and winding==1 and n==count
    with pytest.raises(ValueError,match='candidate changes duration'):
        producer._witness_arrays(witness,'a'*64,expected_count=count+1)


@pytest.mark.parametrize('count',[29,513])
def test_count_bound_limits_dense_source_work(tmp_path,count):
    witness=tmp_path/'oversize.npz'
    write_witness(witness,count)
    with pytest.raises(ValueError,match='between 30 and 512'):
        producer._witness_arrays(witness,'a'*64)


def test_nonstandard_hold_and_inconsistent_state_count_are_rejected(tmp_path):
    witness=tmp_path/'a.npz'
    write_witness(witness,194,dt=.024)
    with pytest.raises(ValueError,match='hold period'):
        producer._witness_arrays(witness,'a'*64)
    write_witness(witness,194,state_count=192)
    with pytest.raises(ValueError,match='bad state or command dimensions'):
        producer._witness_arrays(witness,'a'*64)


def test_exactly_resealed_wrong_report_time_rejected_before_gate(tmp_path,monkeypatch):
    kw,binding,report=setup_contract(tmp_path,monkeypatch,count=194)
    report['trial_lap_s']=192*.025
    report_path=tmp_path/'report.json'
    report_path.write_text(json.dumps(report))
    bind=kw['expected_contract']['binding']
    binding['report_sha256']=producer._sha(report_path)
    bind.write_text(json.dumps(binding))
    kw['expected_contract']['binding_sha256']=producer._sha(bind)

    def dont_load_native(*_):
        raise AssertionError('wrong count should fail before pinning source gate')
    monkeypatch.setattr(producer,'_pin_gate',dont_load_native)
    with pytest.raises(ValueError,match='wrong source report duration for the exact 194-hold'):
        producer.run_spatial_proposer(**kw)
    receipt=json.loads((kw['output']/'proposal.json').read_text())
    assert receipt['result']=='error' and receipt['candidate'] is None
    # Public preflight derives the count from the exact pinned archive bytes too.
    preflight=dict(kw)
    preflight.pop('output')
    preflight['repo']=Path(producer.__file__).resolve().parents[1]
    with pytest.raises(ValueError,match='wrong source report duration for the exact 194-hold'):
        producer.preflight_spatial_parent(**preflight)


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


def rehashed_receipt_baseline(tmp_path, kw, policy, bound_report, *, change=None):
    """Disk attacker may rehash all unpinned receipt artifacts, not the original external pin."""
    out=kw['output'];frozen=out/'inputs';frozen.mkdir(parents=True)
    inputs=producer._inputs(kw['witness'],kw['map_path'],kw['expected_contract'])
    hashes={k:producer._sha(v) for k,v in inputs.items()}
    for n,p in inputs.items():
        (frozen/n).write_bytes(p.read_bytes())
    folder=out/'baseline';folder.mkdir()
    witness, report, binding=(folder/p for p in ('witness.npz','report.json','policy-binding.json'))
    with np.load(frozen/'witness.npz',allow_pickle=False) as a:
        payload={k:a[k] for k in a}
    payload['export_note']=np.array('metadata differs, not the held-command primal')
    if change == 'state':
        payload['state'][0,4] += .009
    elif change == 'controls':
        payload['controls'][1,4] += .009
    elif change == 'signed-zero':
        payload['state'][0,4] = -0.
    np.savez_compressed(witness,**payload)
    report.write_text(json.dumps({**bound_report,'rollout':{'minimum_1ms_footprint_slack_m':.002}}))
    info=dict(passed=True,witness=str(witness),report=str(report),binding=str(binding),
              artifact_sha256=producer._sha(witness),report_sha256=producer._sha(report),
              minimum_extra_margin_m=.002,lap_s=194*.025)
    binding.write_text(json.dumps({**policy,'witness_sha256':info['artifact_sha256'],
                                   'report_sha256':info['report_sha256']}))
    info['binding_sha256']=producer._sha(binding)
    receipt=dict(schema=producer.SCHEMA,stage='done',result='no_improvement',unity_validated=False,
                 runtime_promoted=False,hold_count=194,policy=dict(margin=.06,rear_slip_limit=.21),
                 inputs=hashes,gate_files=policy['gate_file_sha256'],producer_files=producer._producer_files(),
                 source_sha256=policy['source_plant_sha256'],baseline=info,candidate=None)
    (out/'proposal.json').write_text(json.dumps(receipt))


@pytest.mark.parametrize('change',[None,'state','controls','signed-zero'])
def test_fully_rehashed_baseline_must_have_exact_pinned_arrays(tmp_path,monkeypatch,change):
    kw,binding,report=setup_contract(tmp_path,monkeypatch)
    rehashed_receipt_baseline(tmp_path,kw,binding,report,change=change)
    if change is None:
        assert producer.read_proposal_receipt(**kw)['result']=='no_improvement'
    else:
        with pytest.raises(ValueError,match='baseline (state|controls) differs from the exact pinned parent'):
            producer.read_proposal_receipt(**kw)


def test_wrong_out_of_band_binding_sha_precedes_witness_decoding(tmp_path,monkeypatch):
    kw,_,_=setup_contract(tmp_path,monkeypatch)
    kw['expected_contract']['binding_sha256']='0'*64

    def dont_open(*_,**__):
        raise AssertionError('bad external binding hash should fail before compressed witness decoding')
    monkeypatch.setattr(producer,'_witness_arrays',dont_open)
    with pytest.raises(ValueError,match='wrong or missing hash for spatial input policy-binding.json'):
        producer.run_spatial_proposer(**kw)
