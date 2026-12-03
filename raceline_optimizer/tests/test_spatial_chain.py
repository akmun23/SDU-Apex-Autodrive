import json
from pathlib import Path
import shutil

import pytest

from command_campaign import file_hash
from spatial_chain import run_chain, read
from spatial_producer import EXTRA_GATE_FILES
from test_autonomous_spatial_search import fixture_archive
from autonomous_search import witness_shape


@pytest.fixture
def factory(tmp_path):
    repo = tmp_path/'repo'
    track = repo/'f1tenth_planning/maps/practice.pgm'
    track.parent.mkdir(parents=True)
    track.write_text('fake map')
    track.with_suffix('.yaml').write_text('fake yaml')
    parent = fixture_archive(tmp_path/'external/witness.npz')
    root_report = parent.with_name('report.json')
    root_report.write_text('{}')
    binding = tmp_path/'external/anchor.json'
    binding.write_text(json.dumps(dict(gate_file_sha256={k:'aa' for k in EXTRA_GATE_FILES},
                                      required_margin_m=.05, rear_slip_limit=None)))
    calls = []

    def preflight(*, expected_contract, **kw):
        if file_hash(expected_contract['binding']) != expected_contract['binding_sha256']:
            raise ValueError('bad external pin')
        return 'current-source'

    def certify(repo, seed, map_path, folder, margin, rear_slip_limit):
        folder.mkdir()
        shutil.copyfile(seed, folder/'witness.npz')
        n = witness_shape(seed)[0]
        if n == 192 and seed.read_bytes() != parent.read_bytes():
            slack = .008
        elif n == 192:
            slack = .004
        else:
            slack = -.001
        (folder/'report.json').write_text(json.dumps(dict(
            original_witness_sha256=file_hash(seed), source_plant_sha256='current-source',
            map_sha256=file_hash(map_path), required_margin_m=margin, rear_slip_limit=rear_slip_limit,
            trial_lap_s=.025*n, status='source_witness_passed' if slack>=0 else 'no_validated_witness',
            rollout=dict(minimum_1ms_footprint_slack_m=slack))))

    def solve(**kw):
        calls.append(('shorter',kw['count'],file_hash(kw['command_seed'])))
        fixture_archive(kw['output']/'witness.npz', kw['count'], command=.3)

    def portfolio(**kw):
        count = witness_shape(kw['witness'])[0]
        calls.append(('portfolio',count,file_hash(kw['witness'])))
        path = fixture_archive(kw['output']/'witness.npz', count, command=.2)
        (kw['output']/'portfolio.json').write_text(json.dumps(dict(
            candidate=dict(witness=str(path), artifact_sha256=file_hash(path)))))

    def read_portfolio(**kw):
        return read(kw['output']/'portfolio.json')

    def seal(**kw):
        shutil.copyfile(binding, kw['output'])
        return file_hash(kw['output'])

    return dict(repo=repo, witness=parent, binding=binding, binding_sha256=file_hash(binding),
                output=tmp_path/'work', minimum=188, preflight=preflight, certify=certify,
                seal=seal, solve=solve, portfolio=portfolio, read_portfolio=read_portfolio), calls


def test_shorter_first_certified_handoff_then_same_count_retains_depth(factory):
    settings, calls = factory
    result = run_chain(**settings)
    assert result['best']['slack'] == .008 and result['turns'] == 2
    resumed = run_chain(**settings, resume=True, jobs_per_run=1)
    assert resumed['best'] == result['best']
    assert [x[:2] for x in calls] == [('shorter',191),('portfolio',192),('shorter',190)]
    assert calls[-1][-1] == result['best']['sha256']
    assert read(settings['output']/'turn-01.json')['accepted']['count'] == 192


def test_bad_root_pin_never_bootstraps(factory):
    settings, calls = factory
    settings['binding_sha256'] = '0'*64
    with pytest.raises(ValueError, match='bad external pin'):
        run_chain(**settings)
    assert not calls and not settings['output'].exists()


def test_committed_derived_binding_cannot_be_resealed_after_corruption(factory):
    settings, calls = factory
    result = run_chain(**settings)
    child = Path(result['best']['binding'])
    child.write_text('{}')
    with pytest.raises(ValueError, match='parent artifact changed'):
        run_chain(**settings, resume=True)
    assert len(calls) == 2


def test_corrupt_portfolio_receipt_rejected_on_resume(factory):
    settings, calls = factory
    run_chain(**settings)
    event = read(settings['output']/'turn-01.json')
    (Path(event['stage'])/'portfolio.json').write_text('{}')
    with pytest.raises(ValueError, match='receipt changed'):
        run_chain(**settings, resume=True)
    assert len(calls) == 2


def test_interrupted_attempt_directories_are_preserved_and_retry_bounded(factory):
    settings, calls = factory

    def interrupt(**_):
        raise KeyboardInterrupt

    settings['solve'] = interrupt
    for resume in (False, True):
        with pytest.raises(KeyboardInterrupt):
            run_chain(**settings, resume=resume)
    with pytest.raises(ValueError, match='attempt limit'):
        run_chain(**settings, resume=True)
    assert sorted(p.name for p in settings['output'].glob('attempt-*')) == ['attempt-00','attempt-00_001']
    assert not calls


def test_forged_count_does_not_change_resume_ranking(factory):
    settings, _ = factory
    run_chain(**settings)
    edge = settings['output']/'turn-01.json'
    event = read(edge)
    event['accepted']['count'] -= 1
    edge.write_text(json.dumps(event))
    with pytest.raises(ValueError, match='differs from the planned candidate'):
        run_chain(**settings, resume=True)


def test_portfolio_resume_requires_selected_candidate_provenance(factory):
    settings, _ = factory
    run_chain(**settings)
    edge = settings['output']/'turn-01.json'
    event = read(edge)
    marker = Path(event['stage'])/'portfolio.json'
    receipt = read(marker)
    alternative = fixture_archive(Path(event['stage'])/'alternative.npz', 192, command=.4)
    receipt['candidate'].update(witness=str(alternative), artifact_sha256=file_hash(alternative))
    marker.write_text(json.dumps(receipt))
    event.update(receipt_sha256=file_hash(marker), proposed_sha256=file_hash(alternative))
    edge.write_text(json.dumps(event))
    with pytest.raises(ValueError, match='certificate does not name'):
        run_chain(**settings, resume=True)


def test_campaign_rejects_output_or_lock_symlink(factory, tmp_path):
    settings, _ = factory
    real = tmp_path/'real'
    real.mkdir()
    link = tmp_path/'link'
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match='must not be a symlink'):
        run_chain(**(settings | {'output':link}))
    work = settings['output']
    work.mkdir()
    untouched = real/'untouched'
    untouched.write_text('safe')
    (work/'.lock').symlink_to(untouched)
    with pytest.raises(OSError):
        run_chain(**(settings | {'resume':True}))
    assert untouched.read_text() == 'safe'


def test_reclassified_real_gain_cannot_consume_scout_depth(factory):
    settings, _ = factory
    run_chain(**settings)
    edge = settings['output']/'turn-01.json'
    event = read(edge)
    event.update(accepted=None, promoted_sha256=None)
    edge.write_text(json.dumps(event))
    with pytest.raises(ValueError, match='promotion decision does not reproduce'):
        run_chain(**settings, resume=True)


def test_wrong_count_rejected_scout_cannot_consume_depth(factory):
    settings, _ = factory
    run_chain(**settings, jobs_per_run=1)
    edge = settings['output']/'turn-00.json'
    event = read(edge)
    stage = Path(event['stage'])
    unrelated = fixture_archive(stage/'witness.npz', 192, command=.3)
    sha = file_hash(unrelated)
    outer_report = stage.parent/'outer-replay/report.json'
    report = read(outer_report)
    report['original_witness_sha256'] = sha
    outer_report.write_text(json.dumps(report))
    event.update(proposed_sha256=sha, outer_report_sha256=file_hash(outer_report))
    edge.write_text(json.dumps(event))
    with pytest.raises(ValueError, match='changed count or winding'):
        run_chain(**settings, resume=True)


def test_accepted_child_cannot_be_grafted_from_another_attempt(factory, tmp_path):
    settings, _ = factory
    run_chain(**settings)
    edge = settings['output']/'turn-01.json'
    event = read(edge)
    child = event['accepted']
    unrelated = settings['output']/'graft.npz'
    shutil.copyfile(child['path'], unrelated)
    child['path'] = str(unrelated)
    edge.write_text(json.dumps(event))
    with pytest.raises(ValueError, match='does not belong to its own attempt'):
        run_chain(**settings, resume=True)
