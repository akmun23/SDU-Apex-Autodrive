"""Autonomous scheduling and durability fixtures, without source-physics claims."""
import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from autonomous_search import run_search, scout_plan, witness_shape
from command_campaign import file_hash
from command_ocp import save_command_checkpoint, save_json_checkpoint


def fixture_witness(path, count, *, winding=-1, shift=0.):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = np.zeros((21, count+1))
    state[0] += shift
    state[2] = winding*np.linspace(0., 2.*math.pi, count+1)
    held = np.full((2, count), .1)
    save_command_checkpoint(path, state, held, 'current-source', 0., 0)
    return path


@pytest.fixture
def settings(tmp_path):
    seed = fixture_witness(tmp_path/'input'/'seed.npz', 42)
    map_path = tmp_path/'practice.pgm'
    map_path.write_bytes(b'fake raster never passed to production')
    map_path.with_suffix('.yaml').write_text('resolution: .05\n')
    repo = tmp_path/'repo'
    repo.mkdir()
    return dict(repo=repo, witness=seed, map_path=map_path, output=tmp_path/'search',
                digest='current-source', margin=.071, rear_slip_limit=.25)


def certificate(repo, witness, map_path, output, margin, rear_slip_limit, *,
                passed=False, drift=2., slack=-.03, defect=.08):
    report = dict(status='source_witness_passed' if passed else 'no_validated_witness',
                  original_witness_sha256=file_hash(witness),
                  source_plant_sha256='current-source', map_sha256=file_hash(map_path),
                  required_margin_m=margin, rear_slip_limit=rear_slip_limit,
                  trial_lap_s=witness_shape(witness)[0]*.025,
                  max_local_dynamic_defect=defect, max_periodicity_defect=0.,
                  rollout=dict(full_lap_xy_max_m=drift, minimum_1ms_footprint_slack_m=slack))
    output.mkdir()
    shutil.copyfile(witness, output/'witness.npz')
    save_json_checkpoint(output/'report.json', report)
    return report


def mock_solve(**kwargs):
    output = kwargs['output']
    fixture_witness(output/'witness.npz', kwargs['count'])
    name = output.parent.name
    report = dict(status='source_witness_passed', initial_residual=.40,
                  max_constraint_violation=.08 if name == '41-drop' else .18,
                  termination_reason='Maximum_Iterations_Exceeded')
    # Deliberately fake a successful solver status; independent replay decides.
    save_json_checkpoint(output/'report.json', report)
    return report


def no_gains(repo, witness, map_path, output, margin, rear_slip_limit):
    return certificate(repo, witness, map_path, output, margin, rear_slip_limit,
                       passed=witness.parent.name == 'inputs', slack=.002)


def test_deterministic_breadth_before_secondary_initializers():
    assert [(j['count'], j['method']) for j in scout_plan(42, 30)] == [
        (41, 'drop'), (40, 'dense'), (38, 'dense'), (41, 'dense'),
        (40, 'settled'), (38, 'settled')]
    assert [(j['count'], j['method']) for j in scout_plan(31, 30)] == [
        (30, 'drop'), (30, 'dense')]
    assert scout_plan(30, 30) == []
    depth0 = scout_plan(42, 30, depth=0)
    depth1 = scout_plan(42, 30, depth=1)
    assert [j['count'] for j in depth1[:3]] == [39, 36, 34]
    assert set(j['key'] for j in depth0).isdisjoint(j['key'] for j in depth1)


def test_certs_placement_selective_continuation_and_best_archive(settings):
    solves, certs, places = [], [], []

    def solve(**kw):
        solves.append(kw)
        return mock_solve(**kw)

    def verify(repo, seed, map_path, output, margin, rear_slip_limit):
        certs.append((seed, margin, rear_slip_limit))
        if seed.parent.name == 'inputs':
            return certificate(repo, seed, map_path, output, margin, rear_slip_limit,
                               passed=True, slack=.004, drift=0., defect=0.)
        if seed.name == 'placed.npz':
            return certificate(repo, seed, map_path, output, margin, rear_slip_limit,
                               passed=True, slack=.012, drift=0., defect=0.)
        if seed.parent.parent.name == '40-dense':
            return certificate(repo, seed, map_path, output, margin, rear_slip_limit,
                               drift=.08, slack=-.01, defect=.009)
        if seed.parent.parent.name == 'continue-40-dense':
            return certificate(repo, seed, map_path, output, margin, rear_slip_limit,
                               passed=True, drift=0., slack=.001, defect=0.)
        return certificate(repo, seed, map_path, output, margin, rear_slip_limit)

    def placement(**kwargs):
        places.append(kwargs)
        output = kwargs['output']
        assert not output.exists()
        return fixture_witness(output/'placed.npz', 42, shift=.01)

    configuration = dict(settings, solve=solve, certify=verify, placement=placement,
                         max_rounds=1)
    result = run_search(**configuration)
    assert result['status'] == 'round_budget_reached'
    assert [(r['count'], r['slack_m']) for r in result['certified']] == [
        (42, .004), (42, .012), (40, .001)]
    assert result['rounds'][0]['incumbent']['slack_m'] == .012
    assert result['best']['count'] == 40
    assert result['global_minimum_proven'] is result['runtime_promoted'] is False
    assert len(places) == 1
    assert [kw['count'] for kw in solves] == [41, 40, 38, 41, 40, 38, 40]
    assert [kw['iterations'] for kw in solves] == [12]*6+[60]
    assert [kw['cpu_seconds'] for kw in solves] == [8.]*6+[35.]
    assert [kw['shorten_packet'] for kw in solves] == [True]+[False]*6
    assert [kw['recondition_seed'] for kw in solves] == [False]*4+[True]*2+[False]
    assert solves[-1]['command_seed'].parent.parent.name == '40-dense'
    assert solves[-1]['command_seed'].name == 'witness.npz'
    assert all(kw['margin'] == .071 and kw['rear_slip_limit'] == .25 for kw in solves)
    assert len(certs) == 9 and all(c[1:] == (.071, .25) for c in certs)
    best = json.loads((settings['output']/'best.json').read_text())
    assert best['count'] == 40 and best['runtime_promoted'] is False
    assert run_search(**configuration, resume=True)['best'] == result['best']
    assert len(solves) == 7 and len(certs) == 9


@pytest.mark.parametrize('point', ['primal', 'replay'])
def test_interrupted_job_recovers_checkpoint_without_duplicate_finished_work(settings, point):
    solves, replays = [], []

    def solve(**kw):
        solves.append(kw)
        if point == 'primal' and len(solves) == 1:
            fixture_witness(kw['output']/'best_iterate.npz', kw['count'])
            raise KeyboardInterrupt
        return mock_solve(**kw)

    def certify(*args, **kwargs):
        replays.append(args[1])
        if point == 'replay' and len(replays) == 2:
            args[3].mkdir()
            (args[3]/'partial.txt').write_text('keep original')
            raise KeyboardInterrupt
        return no_gains(*args, **kwargs)

    configuration = dict(settings, solve=solve, certify=certify, max_rounds=1)
    with pytest.raises(KeyboardInterrupt):
        run_search(**configuration)
    partial = json.loads((settings['output']/'search.json').read_text())
    assert partial['status'] == 'interrupted'
    first = solves[0]['output']
    later = run_search(**configuration, jobs_per_run=1, resume=True)
    assert later['status'] == 'yielded' and len(later['rounds'][0]['attempts']) == 1
    assert len([p for p in replays if p.parent.name == 'inputs']) == 1
    if point == 'primal':
        assert len(solves) == 2 and solves[1]['output'] != first
        assert solves[1]['command_seed'] == first/'best_iterate.npz'
        assert not solves[1]['shorten_packet']
    else:
        assert len(solves) == 1 and (first/'report.json').is_file()
        assert len(list(first.parent.glob('certificate_*'))) == 1
        assert (first.parent/'certificate'/'partial.txt').read_text() == 'keep original'


def test_stagnation_widens_before_exhaustion_and_resumes_without_repeating(settings):
    calls, placements = [], []
    def solve(**kw):
        calls.append((kw['count'], kw['output'].parent.name))
        return mock_solve(**kw)
    def place(**kw):
        placements.append(kw)
        return None

    configuration = dict(settings, solve=solve, certify=no_gains, placement=place,
                         max_rounds=4, minimum=38)
    first = run_search(**configuration, jobs_per_run=7)
    assert first['status'] == 'yielded'
    assert len(first['rounds']) == 2 and len(calls) == 6
    result = run_search(**configuration, resume=True)
    assert result['status'] == 'search_exhausted'
    assert result['best']['count'] == 42
    assert result['global_minimum_proven'] is False
    assert len(placements) == 1
    assert [r['depth'] for r in result['rounds']] == [0,1]
    assert [len(r['attempts']) for r in result['rounds']] == [6,2]
    assert [n for n,_ in calls] == [41,40,38,41,40,38,39,39]
    assert len(set(calls)) == len(calls)
    assert all(not a['certified'] for r in result['rounds'] for a in r['attempts'])
    assert all(r['continued'] == 0 for r in result['rounds'])


def test_contract_rejects_changed_map_metadata_or_witness(settings):
    run_search(**settings, solve=mock_solve, certify=no_gains, jobs_per_run=1)
    metadata = settings['map_path'].with_suffix('.yaml')
    metadata.write_text('resolution: .08\n')
    with pytest.raises(ValueError, match='search contract changed'):
        run_search(**settings, solve=mock_solve, certify=no_gains, resume=True)
    metadata.write_text('resolution: .05\n')
    witness = settings['witness']
    fixture_witness(witness, 42, shift=.03)
    with pytest.raises(ValueError, match='search contract changed'):
        run_search(**settings, solve=mock_solve, certify=no_gains, resume=True)


def test_rejects_independent_output_that_alters_the_starting_archive(settings):
    def altered(*args, **kwargs):
        result = no_gains(*args, **kwargs)
        fixture_witness(Path(args[3])/'witness.npz', 42, shift=.1)
        return result

    with pytest.raises(ValueError, match='certificate produced a different witness'):
        run_search(**settings, solve=mock_solve, certify=altered)
    assert not (settings['output']/'best.json').exists()


def test_faster_certificate_resets_widening_depth(settings):
    visited = []
    def solve(**kw):
        visited.append((kw['output'].parent.parent.name, kw['count']))
        return mock_solve(**kw)

    def verify(repo, seed, map_path, output, margin, rear_slip_limit):
        passed = seed.parent.name == 'inputs' or (
            seed.parent.parent.name == '40-dense' and
            seed.parent.parent.parent.name == 'round-000')
        return certificate(repo, seed, map_path, output, margin, rear_slip_limit,
                           passed=passed, slack=.003 if passed else -.03,
                           drift=0. if passed else 1.)

    result = run_search(**settings, solve=solve, certify=verify, minimum=37, max_rounds=2)
    assert result['status'] == 'round_budget_reached'
    first, second = result['rounds']
    assert first['outcome'] == 'shorter_certified' and result['best']['count'] == 40
    assert (first['depth'], second['depth']) == (0, 0)
    assert second['incumbent']['count'] == 40
    assert [count for round_id, count in visited if round_id == 'round-001'] == [39,38,39,38]


def test_resume_rejects_corrupted_best_certificate(settings):
    opts = dict(settings, solve=mock_solve, certify=no_gains, max_rounds=1, jobs_per_run=1)
    first = run_search(**opts)
    path = Path(first['best']['certificate'])
    changed = json.loads(path.read_text())
    changed['rollout']['minimum_1ms_footprint_slack_m'] = .123
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='archived best certificate is missing or changed'):
        run_search(**opts, resume=True)


def test_resume_recovers_completed_placement_from_provider_journal(settings):
    calls = []

    def interrupted_placement(**kwargs):
        calls.append(kwargs)
        out = kwargs['output']
        fixture_witness(out/'certified/witness.npz', 42, shift=.01)
        save_json_checkpoint(out/'placement.json', dict(status='accepted'))
        raise KeyboardInterrupt

    def verify(repo, witness, map_path, output, margin, rear_slip_limit):
        return certificate(repo, witness, map_path, output, margin, rear_slip_limit,
                           passed=True, slack=.010 if witness.parent.name == 'certified' else .001)

    opts = dict(settings, solve=mock_solve, certify=verify, placement=interrupted_placement,
                max_rounds=1, jobs_per_run=1)
    with pytest.raises(KeyboardInterrupt):
        run_search(**opts)
    resumed = run_search(**opts, resume=True)
    assert len(calls) == 1
    assert resumed['best']['slack_m'] == pytest.approx(.010)
