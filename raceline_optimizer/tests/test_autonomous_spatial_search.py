"""Focused runner contracts for explicitly pinned spatial proposals."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from autonomous_search import run_search, witness_shape
from command_campaign import file_hash
from command_ocp import save_command_checkpoint, save_json_checkpoint


def fixture_archive(path, count=192, *, command=.1, winding=-1):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = np.zeros((21, count+1))
    state[2] = np.linspace(0., winding*2*np.pi, count+1)
    held = np.full((2, count), command)
    save_command_checkpoint(path, state, held, 'current-source', 0., 0)
    return path


@pytest.fixture
def pinned(tmp_path):
    witness = fixture_archive(tmp_path/'external'/'witness.npz')
    policy = witness.with_name('report.json')
    policy.write_text('{"explicit": "independent original report bytes"}\n')
    track = tmp_path/'practice.pgm'
    track.write_bytes(b'fake raster never passed to production')
    meta = track.with_suffix('.yaml')
    meta.write_text('resolution: .05\n')
    binding = tmp_path/'external-binding.json'
    binding.write_text(json.dumps(dict(schema='sdu-certified-parent-policy/v2',
        witness_sha256=file_hash(witness), report_sha256=file_hash(policy),
        map_sha256=file_hash(track), yaml_sha256=file_hash(meta),
        source_plant_sha256='current-source', required_margin_m=.06,
        rear_slip_limit=.25)))
    repo = tmp_path/'repo'
    repo.mkdir()
    return dict(repo=repo, witness=witness, map_path=track, output=tmp_path/'search',
                digest='current-source', margin=.06, rear_slip_limit=.25, minimum=192,
                spatial_binding=binding, spatial_binding_sha256=file_hash(binding),
                spatial_preflight=lambda **_: 'current-source',
                solve=lambda **_: pytest.fail('must not run a shorter-time solve at the minimum'),
                placement=lambda **_: pytest.fail('V5 has its own same-time placement'))


class FixtureProducer:
    def __init__(self, *, count=192, offer=True, receipt_count=None, winding=-1):
        self.count, self.offer, self.calls = count, offer, []
        self.receipt_count, self.winding = receipt_count, winding

    def make(self, **kw):
        self.calls.append(kw)
        out = kw['output']
        assert not out.exists()
        out.mkdir(parents=True)
        proposal = fixture_archive(out/'proposal.npz', self.count, command=.2, winding=self.winding) if self.offer else None
        row = dict(witness=str(proposal), artifact_sha256=file_hash(proposal)) if proposal else None
        save_json_checkpoint(out/'proposal.json', dict(schema='sdu-spatial-same-time-proposal/v1',
             stage='done', result='candidate' if row else 'no_improvement', candidate=row,
             hold_count=witness_shape(kw['witness'])[0] if self.receipt_count is None else self.receipt_count))
        return proposal

    def read(self, **kw):
        return json.loads((kw['output']/'proposal.json').read_text())


def independent(repo, seed, map_path, output, margin, rear_slip_limit, *,
                reject=False, worse=False):
    output.mkdir()
    shutil.copyfile(seed, output/'witness.npz')
    spatial = seed.name == 'proposal.npz'
    passes = not spatial or not reject
    slack = -.01 if not passes else .002 if spatial and worse else .007 if spatial else .004
    r = dict(status='source_witness_passed' if passes else 'no_validated_witness',
        source_plant_sha256='current-source', original_witness_sha256=file_hash(seed),
        map_sha256=file_hash(map_path), required_margin_m=margin,
        rear_slip_limit=rear_slip_limit, trial_lap_s=.025*witness_shape(seed)[0],
        max_local_dynamic_defect=.00001, max_periodicity_defect=0.,
        rollout=dict(full_lap_xy_max_m=0., minimum_1ms_footprint_slack_m=slack))
    save_json_checkpoint(output/'report.json', r)
    return r


@pytest.mark.parametrize('mode', ['improves', 'worse', 'rejected'])
def test_spatial_runs_at_minimum_and_outer_certificate_alone_decides(pinned, mode):
    p = FixtureProducer()
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read,
        certify=lambda *a, **k: independent(*a, reject=mode=='rejected', worse=mode=='worse', **k))
    state = run_search(**settings)
    assert state['status'] == 'minimum_reached'
    row = state['spatial']
    assert state['contract']['spatial']['binding_sha256'] == pinned['spatial_binding_sha256']
    assert state['contract']['spatial']['start_count'] == 192
    assert row['status'] == 'candidate' and row['selected'] == (mode=='improves')
    assert row['certified'] == (mode!='rejected')
    assert state['best']['slack_m'] == (.007 if mode=='improves' else .004)
    assert row['parent_sha256'] == file_hash(pinned['witness'])
    assert row['receipt_sha256'] == file_hash(Path(row['directory'])/'proposal.json')
    assert len(p.calls) == 1
    assert p.calls[0]['witness'] != pinned['witness']
    assert file_hash(p.calls[0]['witness']) == file_hash(pinned['witness'])
    expected = p.calls[0]['expected_contract']
    assert file_hash(expected['policy_report']) == file_hash(pinned['witness'].with_name('report.json'))
    assert p.calls[0]['margin'] == .06 and p.calls[0]['rear_slip_limit'] == .25
    assert run_search(**settings, resume=True)['best'] == state['best']
    assert len(p.calls) == 1


def test_wrong_time_offer_fails_closed_and_keeps_baseline(pinned):
    p = FixtureProducer(count=191)
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=independent)
    with pytest.raises(ValueError, match='wrong packet count'):
        run_search(**settings)
    state = json.loads((pinned['output']/'search.json').read_text())
    assert state['status'] == 'spatial_failed'
    assert state['best']['count'] == 192 and state['best']['slack_m'] == .004
    with pytest.raises(ValueError, match='prior spatial stage failed'):
        run_search(**settings, resume=True)
    assert len(p.calls) == 1


def test_completed_producer_not_relaunched_after_interrupted_outer_certification(pinned):
    p = FixtureProducer()
    calls = []

    def checked(*args, **kwargs):
        calls.append(args[1])
        if len(calls) == 2:
            args[3].mkdir()
            (args[3]/'partial.txt').write_text('kept')
            raise KeyboardInterrupt
        return independent(*args, **kwargs)

    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=checked)
    with pytest.raises(KeyboardInterrupt):
        run_search(**settings)
    interrupted = json.loads((pinned['output']/'search.json').read_text())
    assert interrupted['status'] == 'interrupted'
    assert interrupted['active']['kind'] == 'spatial'
    assert interrupted['active']['receipt_sha256']
    resumed = run_search(**settings, resume=True)
    assert resumed['spatial']['selected'] and len(p.calls) == 1
    assert len(list((pinned['output']/'spatial').glob('outer-certificate_*'))) == 1
    assert (pinned['output']/'spatial'/'outer-certificate'/'partial.txt').read_text() == 'kept'


def test_finished_receipt_mutation_or_unpinned_binding_does_not_run_provider(pinned):
    p = FixtureProducer(offer=False)
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=independent)
    with pytest.raises(ValueError, match='binding SHA-256 mismatch'):
        run_search(**dict(settings, spatial_binding_sha256='0'*64))
    assert not p.calls and not pinned['output'].exists()
    state = run_search(**settings)
    assert state['spatial']['status'] == 'no_improvement'
    marker = Path(state['spatial']['directory'])/'proposal.json'
    marker.write_text(marker.read_text()+' ')
    with pytest.raises(ValueError, match='receipt changed'):
        run_search(**settings, resume=True)
    assert len(p.calls) == 1


def test_spatial_preflight_requires_outside_workspace_and_same_pinned_policy(pinned):
    p = FixtureProducer()
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=independent)
    with pytest.raises(ValueError, match='outside-repo'):
        run_search(**dict(settings, output=pinned['repo']/'build_task'/'spatial'))
    with pytest.raises(ValueError, match='disagrees'):
        run_search(**dict(settings, margin=.05))
    assert not p.calls


def test_bad_cache_preflight_fails_before_factory_or_independent_replay(pinned, monkeypatch):
    import autonomous_search as auto

    def unexpected_native(*args, **kwargs):
        pytest.fail('must not load a native factory or run replay before the external pin check')

    def blocked(**kwargs):
        raise ValueError('pinned spatial gate changed: command native cache')

    p = FixtureProducer()
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read,
                    spatial_preflight=blocked, certify=unexpected_native, digest=None)
    monkeypatch.setattr(auto, 'production_command_map', unexpected_native)
    with pytest.raises(ValueError, match='native cache'):
        run_search(**settings)
    assert not p.calls and not pinned['output'].exists()


def repin_count(pinned, count):
    fixture_archive(pinned['witness'], count)
    binding = pinned['spatial_binding']
    data = json.loads(binding.read_text())
    data['witness_sha256'] = file_hash(pinned['witness'])
    save_json_checkpoint(binding, data)
    return dict(pinned, spatial_binding_sha256=file_hash(binding), minimum=count)


@pytest.mark.parametrize('bad_receipt', [192, 194., True])
def test_dynamic_count_receipt_cannot_be_substituted(pinned, bad_receipt):
    pinned = repin_count(pinned, 194)
    p = FixtureProducer(count=194, receipt_count=bad_receipt)
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=independent)
    with pytest.raises(ValueError, match='receipt has the wrong packet count'):
        run_search(**settings)
    state = json.loads((pinned['output']/'search.json').read_text())
    assert state['best']['count'] == 194 and state['status'] == 'spatial_failed'


def test_dynamic_count_cannot_replace_the_externally_pinned_witness(pinned):
    fixture_archive(pinned['witness'], 194)
    p = FixtureProducer(count=194)
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=independent)
    with pytest.raises(ValueError, match='binding disagrees'):
        run_search(**settings)
    assert not p.calls and not pinned['output'].exists()


def test_dynamic_count_does_not_allow_a_different_winding(pinned):
    pinned = repin_count(pinned, 194)
    p = FixtureProducer(count=194, winding=1)
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=independent)
    with pytest.raises(ValueError, match='wrong packet count or travel direction'):
        run_search(**settings)
    assert not (pinned['output']/'spatial'/'outer-certificate').exists()


def test_previous_spatial_contract_is_not_migrated_in_place(pinned):
    p = FixtureProducer(offer=False)
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=independent)
    state = run_search(**settings)
    state['contract']['spatial'].pop('start_count')
    state['contract']['spatial']['policy'] = 'once-before-shortening/v1'
    checkpoint = pinned['output']/'search.json'
    save_json_checkpoint(checkpoint, state)
    original = checkpoint.read_bytes()
    with pytest.raises(ValueError, match='contract changed; choose a fresh output'):
        run_search(**settings, resume=True)
    assert checkpoint.read_bytes() == original and len(p.calls) == 1


@pytest.mark.parametrize('count', [192, 194])
def test_faster_certified_scout_displaces_spatial_clearance_incumbent(pinned, count):
    pinned = repin_count(pinned, count)
    p = FixtureProducer(count=count)
    solves = []

    def solve(**kw):
        solves.append(kw)
        path = kw['output']
        fixture_archive(path/'witness.npz', kw['count'], command=.25)
        save_json_checkpoint(path/'report.json', dict(status='source_witness_passed',
                                                    initial_residual=.04,
                                                    max_constraint_violation=0.))

    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=independent,
                    solve=solve, minimum=count-1)
    state = run_search(**settings)
    assert state['status'] == 'minimum_reached'
    assert state['spatial']['selected']
    assert state['best']['count'] == count-1 and state['best']['slack_m'] == .004
    assert run_search(**settings, resume=True)['best'] == state['best']
    assert state['rounds'][0]['incumbent']['slack_m'] == .007
    assert len(p.calls) == 1 and len(solves) == 2
    assert all(kw['command_seed'].parent.name == 'outer-certificate' for kw in solves)


def test_partial_cancelled_producer_gets_fresh_bounded_directory_on_resume(pinned):
    p = FixtureProducer()
    outputs = []

    def start(**kw):
        output = kw['output']
        outputs.append(output)
        if len(outputs) == 1:
            output.mkdir(parents=True)
            save_json_checkpoint(output/'proposal.json',
                                 dict(stage='cancelled', result='cancelled', candidate=None))
            raise KeyboardInterrupt
        return p.make(**kw)

    settings = dict(pinned, spatial=start, spatial_read_receipt=p.read, certify=independent)
    with pytest.raises(KeyboardInterrupt):
        run_search(**settings)
    marker = outputs[0]/'proposal.json'
    first = marker.read_bytes()
    state = run_search(**settings, resume=True)
    assert len(outputs) == 2 and outputs[1] != outputs[0]
    assert marker.read_bytes() == first
    assert state['spatial']['selected'] and state['spatial']['directory'] == str(outputs[1])


class FixturePortfolio(FixtureProducer):
    def __init__(self, *, amend=None, **kw):
        super().__init__(**kw)
        self.amend = amend

    def make(self, **kw):
        out = kw['output']
        assert not out.exists()
        self.calls.append(kw)
        out.mkdir(parents=True)
        proposal = fixture_archive(out/'proposal.npz', self.count, command=.2, winding=self.winding) if self.offer else None
        row = dict(witness=str(proposal), artifact_sha256=file_hash(proposal)) if proposal else None
        alternative = fixture_archive(out/'not-an-incumbent.npz', self.count, command=.3)
        manifest = dict(schema='sdu-spatial-portfolio/v1', stage='done',
                        result='candidate' if row else 'no_improvement', candidate=row,
                        hold_count=witness_shape(kw['witness'])[0],
                        plan_version='wall-spans-v1',
                        limits={k: kw[k] for k in ('attempts', 'wall_seconds', 'cpu_seconds')},
                        research=[dict(witness=str(alternative), artifact_sha256=file_hash(alternative))])
        if self.amend is not None:
            self.amend(manifest)
        save_json_checkpoint(out/'portfolio.json', manifest)
        return manifest

    def read(self, **kw):
        return json.loads((kw['output']/'portfolio.json').read_text())


def use_portfolio(pinned, producer, **overrides):
    return dict(pinned, spatial_portfolio=True, spatial=producer.make,
                spatial_read_receipt=producer.read, certify=independent) | overrides


@pytest.mark.parametrize('count,mode', [(192,'no_improvement'), (194,'selected'), (194,'outer_rejected')])
def test_portfolio_uses_only_outer_replay_and_never_promotes_research(pinned, count, mode):
    pinned = repin_count(pinned, count)
    p = FixturePortfolio(count=count, offer=mode != 'no_improvement')
    checked = []

    def certify(*a, **k):
        checked.append(a[1].name)
        return independent(*a, **k, reject=mode == 'outer_rejected')

    settings = use_portfolio(pinned, p, certify=certify)
    state = run_search(**settings)
    assert state['contract']['spatial']['portfolio'] == dict(receipt_schema='sdu-spatial-portfolio/v1',
        plan_version='wall-spans-v1', limits=dict(attempts=4, cpu_seconds=65., wall_seconds=85.))
    assert state['spatial']['mode'] == 'portfolio'
    assert state['spatial']['selected'] == (mode == 'selected')
    assert state['best']['slack_m'] == (.007 if mode == 'selected' else .004)
    assert checked == (['witness.npz'] if mode == 'no_improvement' else ['witness.npz', 'proposal.npz'])
    before = file_hash(Path(state['spatial']['directory'])/'portfolio.json')
    assert run_search(**settings, resume=True)['best'] == state['best']
    assert len(p.calls) == 1
    assert file_hash(Path(state['spatial']['directory'])/'portfolio.json') == before


@pytest.mark.parametrize('change,reason', [
    (lambda x: x.update(plan_version='changed'), 'changed the frozen plan'),
    (lambda x: x['limits'].update(cpu_seconds=66.), 'changed the frozen plan'),
    (lambda x: x.update(hold_count=192), 'wrong packet count'),
    (lambda x: x['candidate'].update(artifact_sha256='0'*64), 'path/hash mismatch'),
    (lambda x: x.update(stage='branch-replayed'), 'stable completed receipt')])
def test_portfolio_bad_receipts_cannot_be_promoted(pinned, change, reason):
    pinned = repin_count(pinned, 194)
    p = FixturePortfolio(count=194, amend=change)
    with pytest.raises(ValueError, match=reason):
        run_search(**use_portfolio(pinned, p))
    state = json.loads((pinned['output']/'search.json').read_text())
    assert state['best']['slack_m'] == .004 and state['status'] == 'spatial_failed'


def test_portfolio_candidate_must_preserve_actual_pinned_count_and_winding(pinned):
    pinned = repin_count(pinned, 194)
    for n, winding in ((193,-1), (194,1)):
        settings = use_portfolio(pinned, FixturePortfolio(count=n, winding=winding),
                                 output=pinned['output'].with_name(f'{n}-{winding}'))
        with pytest.raises(ValueError, match='wrong packet count or travel direction'):
            run_search(**settings)


def test_portfolio_resume_keeps_terminal_receipt_when_outer_certification_interrupted(pinned):
    p = FixturePortfolio()
    checked = []

    def certify(*a, **k):
        checked.append(a[1].name)
        if checked == ['witness.npz', 'proposal.npz']:
            raise KeyboardInterrupt
        return independent(*a, **k)

    settings = use_portfolio(pinned, p, certify=certify)
    with pytest.raises(KeyboardInterrupt):
        run_search(**settings)
    state = json.loads((pinned['output']/'search.json').read_text())
    marker = Path(state['active']['producer_dir'])/'portfolio.json'
    before = marker.read_bytes()
    assert state['status'] == 'interrupted' and state['active']['receipt_sha256']
    assert run_search(**settings, resume=True)['spatial']['selected']
    assert marker.read_bytes() == before and len(p.calls) == 1
    marker.write_bytes(before+b' ')
    with pytest.raises(ValueError, match='receipt changed'):
        run_search(**settings, resume=True)


@pytest.mark.parametrize('stage,result', [('cancelled','cancelled'), ('branch',None)])
def test_portfolio_interrupted_producer_restarts_in_a_new_immutable_directory(pinned, stage, result):
    p = FixturePortfolio()
    outputs = []

    def producer(**kw):
        target = kw['output']
        outputs.append(target)
        if len(outputs) == 1:
            target.mkdir(parents=True)
            data = dict(schema='sdu-spatial-portfolio/v1', stage=stage)
            if result is not None:
                data['result'] = result
            save_json_checkpoint(target/'portfolio.json', data)
            raise KeyboardInterrupt
        return p.make(**kw)

    settings = use_portfolio(pinned, p, spatial=producer)
    with pytest.raises(KeyboardInterrupt):
        run_search(**settings)
    before = (outputs[0]/'portfolio.json').read_bytes()
    assert run_search(**settings, resume=True)['spatial']['selected']
    assert len(outputs) == 2 and outputs[0] != outputs[1]
    assert (outputs[0]/'portfolio.json').read_bytes() == before


def test_portfolio_cannot_resume_single_arm_checkpoint(pinned):
    p = FixtureProducer()
    settings = dict(pinned, spatial=p.make, spatial_read_receipt=p.read, certify=independent)
    assert run_search(**settings)['spatial']['selected']
    portfolio = FixturePortfolio()
    with pytest.raises(ValueError, match='contract changed; choose a fresh output'):
        run_search(**use_portfolio(pinned, portfolio), resume=True)
    assert not portfolio.calls
    assert run_search(**settings, resume=True)['spatial']['selected']


def test_portfolio_shorter_certified_scout_displaces_clearance_pick(pinned):
    pinned = repin_count(pinned, 194)
    p = FixturePortfolio(count=194)
    solves = []

    def solve(**kw):
        solves.append(kw)
        path = kw['output']
        fixture_archive(path/'witness.npz', kw['count'], command=.25)
        save_json_checkpoint(path/'report.json', dict(status='source_witness_passed',
                                                    initial_residual=.04,
                                                    max_constraint_violation=0.))

    state = run_search(**use_portfolio(pinned, p, solve=solve, minimum=193))
    assert state['spatial']['selected'] and state['best']['count'] == 193
    assert state['best']['slack_m'] == .004 and len(p.calls) == 1
    assert all(kw['command_seed'].parent.name == 'outer-certificate' for kw in solves)


def test_portfolio_resume_rejects_receipt_symlink_before_reading(pinned, tmp_path):
    p = FixturePortfolio()

    def producer(**kw):
        p.make(**kw)
        raise KeyboardInterrupt

    settings = use_portfolio(pinned, p, spatial=producer)
    with pytest.raises(KeyboardInterrupt):
        run_search(**settings)
    state = json.loads((pinned['output']/'search.json').read_text())
    marker = Path(state['active']['producer_dir'])/'portfolio.json'
    external = tmp_path/'external.json'
    marker.rename(external)
    marker.symlink_to(external)
    with pytest.raises(ValueError, match='receipt must not be a symlink'):
        run_search(**settings, resume=True)
    assert len(p.calls) == 1


def test_portfolio_cooperative_stop_during_outer_certificate_does_not_change_best(pinned):
    p = FixturePortfolio()
    stopping = False

    def certify(*a, **k):
        nonlocal stopping
        report = independent(*a, **k)
        if a[1].name == 'proposal.npz':
            stopping = True
        return report

    settings = use_portfolio(pinned, p, certify=certify, cancel_requested=lambda: stopping)
    with pytest.raises(KeyboardInterrupt):
        run_search(**settings)
    state = json.loads((pinned['output']/'search.json').read_text())
    assert state['status'] == 'interrupted' and state['best']['slack_m'] == .004
    assert state['active']['receipt_sha256']
    stopping = False
    assert run_search(**settings, resume=True)['spatial']['selected']
    assert len(p.calls) == 1
