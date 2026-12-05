"""Optimizer workflows for map input, checkpoint recovery and certified exports."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

import track_optimizer as optimizer
from command_campaign import run_campaign
from command_ocp import save_command_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def input_map(tmp_path):
    image, metadata = tmp_path/'new_track.pgm', tmp_path/'new_track.yaml'
    image.write_bytes(b'P5\n2 2\n255\n'+bytes([0, 255, 255, 0]))
    config = dict(image=image.name, resolution=.025, origin=[10., -8., .2],
                  negate=0, occupied_thresh=.65, free_thresh=.25)
    metadata.write_text(yaml.safe_dump(config))
    return image, metadata, config


def witness(path, count=40):
    x = np.zeros((21, count+1))
    angle = np.linspace(0., -2*np.pi, count+1)
    x[0], x[1], x[2] = np.cos(angle), np.sin(angle), angle
    x[3] = 1.
    u = np.vstack([np.full(count, .1), np.full(count, .05)])
    save_command_checkpoint(path, x, u, 'fixture', 0., 0)


def certification(repo, path, map_path, destination):
    destination.mkdir()
    with np.load(path) as data:
        count = data['controls'].shape[1]
    witness(destination/'witness.npz', count)
    (destination/'raceline.csv').write_text('# fixture only\n0,0,0\n')
    report = dict(status='source_witness_passed', source_plant_sha256='fixture',
                  trial_lap_s=count*.025,
                  reference_export=dict(path=str(destination/'raceline.csv')))
    (destination/'report.json').write_text(json.dumps(report))
    return report


def test_map_pair_and_yaml_only_preserve_metric_origin(tmp_path):
    image, metadata, config = input_map(tmp_path)
    assert optimizer.resolve_map(image, metadata) == (image, metadata, config)
    assert optimizer.resolve_map(metadata) == (image, metadata, config)
    other = tmp_path/'wrong.pgm'
    other.write_bytes(b'different track')
    with pytest.raises(ValueError, match='does not match'):
        optimizer.resolve_map(other, metadata)
    config['resolution'] = float('nan')
    metadata.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='resolution'):
        optimizer.resolve_map(image, metadata)


def test_atomic_export_never_replaces_best_with_slower_or_uncertified(tmp_path):
    source = tmp_path/'certified'
    source.mkdir()
    witness(source/'seed.npz')
    result = tmp_path/'checked'
    certification(tmp_path, source/'seed.npz', tmp_path/'map', result)
    state = dict(best_lap_s=None)
    optimizer.publish_best(tmp_path, result/'witness.npz', 1., state, source_digest='fixture')
    first = (tmp_path/'best.json').read_bytes()
    with pytest.raises(ValueError, match='differs from independent certificate'):
        optimizer.publish_best(tmp_path, result/'witness.npz', 2., state, source_digest='fixture')
    assert (tmp_path/'best.json').read_bytes() == first
    with pytest.raises(ValueError, match='stale-source'):
        optimizer.publish_best(tmp_path, result/'witness.npz', .9, state, source_digest='changed')
    assert (tmp_path/'best.json').read_bytes() == first


def test_opposite_winding_witness_rejected_by_simulator_direction_gate(tmp_path):
    witness(tmp_path/'opposite.npz')
    with pytest.raises(ValueError, match='opposite to verified Unity'):
        optimizer.require_travel_orientation(tmp_path/'opposite.npz', 1, verified=True)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    image, metadata, config = input_map(tmp_path)
    reference = tmp_path/'generated_centerline.csv'
    reference.write_text('fixture; no physics use')
    monkeypatch.setattr(optimizer, 'REPO', tmp_path)
    monkeypatch.setattr(optimizer, 'production_command_map', lambda *a: (None, 'fixture'))
    def starts(map_yaml, output, directions, cancel):
        assert directions == ('clockwise',)
        return [('map_basin', reference)]
    monkeypatch.setattr(optimizer, 'geometry_starts', starts)
    monkeypatch.setattr(optimizer, 'geometric_seed', lambda ref, path, repo, scale: witness(path))
    monkeypatch.setattr(optimizer, 'certify_witness', certification)
    calls = []
    def solve(**kw):
        calls.append(kw)
        kw['output'].mkdir()
        witness(kw['output']/'witness.npz', kw['count'])
        return dict(status='source_witness_passed', max_constraint_violation=0.,
                    rollout=dict(violating_source_ticks=[]))
    monkeypatch.setattr(optimizer, 'solve_witness', solve)
    def campaign(**kw):
        assert kw['target_seconds'] is None
        assert kw['coarse_fraction'] == .1
        assert kw['seed'].is_file()
        return dict(status='plateau')
    monkeypatch.setattr(optimizer, 'run_campaign', campaign)
    return dict(image=image, metadata=metadata, config=config, output=tmp_path/'out'), calls


def test_map_only_full_workflow_needs_no_bags_reference_or_time_target(pipeline):
    settings, calls = pipeline
    state = optimizer.run_track(**settings, workers=1)
    assert state['status'] == 'plateau' and state['best_lap_s'] == 1.
    assert len(calls) == 1
    assert calls[0]['cpu_seconds'] == 1.e20
    bundled = json.loads((settings['output']/'input/map.yaml').read_text())
    assert bundled['origin'] == [10., -8., .2]
    assert (settings['output']/'best.json').is_file()
    assert not state['global_minimum_proven'] and not state['runtime_promoted']
    # Restart reuses completed bootstrap, without running it again.
    optimizer.run_track(**settings, workers=1)
    assert len(calls) == 1
    with pytest.raises(ValueError, match='settings changed'):
        optimizer.run_track(**settings, workers=2)


def test_reserves_reach_bootstrap_certifier_campaign_and_resume_guard(pipeline, monkeypatch):
    settings, solves = pipeline
    margins, certifications, campaigns = [], [], []
    original_starts = optimizer.geometry_starts
    def starts(*args, margin=.05):
        margins.append(margin)
        return original_starts(*args)
    def certify(*args, **kwargs):
        certifications.append(kwargs)
        return certification(*args)
    def campaign(**kwargs):
        campaigns.append(kwargs)
        return dict(status='plateau')
    monkeypatch.setattr(optimizer, 'geometry_starts', starts)
    monkeypatch.setattr(optimizer, 'certify_witness', certify)
    monkeypatch.setattr(optimizer, 'run_campaign', campaign)
    state = optimizer.run_track(**settings, workers=1, margin=.092, rear_slip_limit=.008)
    assert margins == [.092]
    assert state['contract']['required_margin_m'] == .092
    assert state['contract']['rear_slip_limit'] == .008
    for call in [*solves, *certifications, *campaigns]:
        assert call['margin'] == .092
        assert call['rear_slip_limit'] == .008
    for changed in (dict(margin=.093, rear_slip_limit=.008),
                    dict(margin=.092, rear_slip_limit=None)):
        with pytest.raises(ValueError, match='settings changed'):
            optimizer.run_track(**settings, workers=1, **changed)


def test_interrupted_bootstrap_resumes_its_durable_best(pipeline, monkeypatch):
    settings, calls = pipeline
    def interrupt(**kw):
        kw['output'].mkdir()
        witness(kw['output']/'best_iterate.npz', kw['count'])
        raise KeyboardInterrupt
    real_solve = optimizer.solve_witness
    monkeypatch.setattr(optimizer, 'solve_witness', interrupt)
    with pytest.raises(KeyboardInterrupt):
        optimizer.run_track(**settings, workers=1)
    state = json.loads((settings['output']/'optimizer.json').read_text())
    assert state['status'] == 'interrupted'
    assert not (settings['output']/'best.json').exists()
    monkeypatch.setattr(optimizer, 'solve_witness', real_solve)
    optimizer.run_track(**settings, workers=1)
    assert calls[0]['command_seed'].name == 'best_iterate.npz'


def fixture_witness(path, count):
    x = np.zeros((21, count+1))
    x[0] = np.linspace(0., 1., count+1)
    x[2] = np.linspace(0., 2*np.pi, count+1)
    x[3] = 5.
    x[0, -1] = 0.
    u = np.vstack([np.linspace(-.2, .2, count), np.linspace(.1, .2, count)])
    save_command_checkpoint(path, x, u, 'fixture', 0., 0)

@pytest.fixture
def campaign_args(tmp_path):
    seed, grid = tmp_path/'seed.npz', tmp_path/'map.pgm'
    fixture_witness(seed, 40)
    grid.write_bytes(b'fixture map; never passed to a physics evaluator')
    return dict(repo=tmp_path, seed=seed, map_path=grid, output=tmp_path/'campaign',
        target_seconds=.975, phases=2, workers=1, iterations=100,
        stagnation_iterations=20, digest='fixture-source')

def checked(repo, seed, map_path, destination):
    destination.mkdir()
    with np.load(seed, allow_pickle=False) as data:
        save_command_checkpoint(destination/'witness.npz', data['state'], data['controls'],
                                'fixture', 0., 0)
        count = data['controls'].shape[1]
    report = dict(status='source_witness_passed', trial_lap_s=count*.025)
    (destination/'report.json').write_text(json.dumps(report))
    return report

def solver_report(kwargs, *, passed, residual=1.e-7, cuts=()):
    destination, count = kwargs['output'], kwargs['count']
    destination.mkdir()
    fixture_witness(destination/'witness.npz', count)
    report = dict(status='source_witness_passed' if passed else 'no_validated_witness',
        trial_lap_s=count*.025, max_constraint_violation=residual,
        ipopt_status='Solve_Succeeded', rollout=dict(full_lap_xy_max_m=.001,
            violating_source_ticks=[dict(interval=i, tick=t) for i, t in cuts]))
    (destination/'report.json').write_text(json.dumps(report))
    return report

def test_source_wall_cuts_feed_exact_primal_back_to_ipopt_then_keep_faster(campaign_args):
    calls = []
    def solve(**kwargs):
        calls.append(kwargs)
        return solver_report(kwargs, passed=len(calls)>1, cuts=((1, 7),))
    state = run_campaign(**campaign_args, solve=solve, certify=checked)
    assert state['status'] == 'target_reached'
    assert state['best_lap_s'] == pytest.approx(.975)
    assert len(calls) == 2
    assert calls[1]['clearance_cuts'] == [(1, 7)]
    assert calls[1]['command_seed'] == calls[0]['output']/'witness.npz'
    assert all(c['cpu_seconds'] == 1.e20 for c in calls)
    assert all(c['early_clearance_target_m'] == 0. for c in calls)
    assert not state['runtime_promoted'] and not state['unity_validated']

def test_interruption_resumes_saved_primal_not_original_bad_seed(campaign_args):
    first = []
    def interrupt(**kwargs):
        kwargs['output'].mkdir()
        fixture_witness(kwargs['output']/'best_iterate.npz', kwargs['count'])
        first.append(kwargs)
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run_campaign(**campaign_args, solve=interrupt, certify=checked)
    state = json.loads((campaign_args['output']/'campaign.json').read_text())
    assert state['status'] == 'interrupted'
    resumed = []
    def solve(**kwargs):
        resumed.append(kwargs)
        return solver_report(kwargs, passed=True)
    state = run_campaign(**campaign_args, solve=solve, certify=checked, resume=True)
    assert state['status'] == 'target_reached'
    assert resumed[0]['command_seed'] == first[0]['output']/'best_iterate.npz'
    assert resumed[0]['output'] != first[0]['output']

def test_second_independent_source_gate_cannot_be_bypassed(campaign_args):
    calls = []
    def certify(repo, seed, map_path, out):
        report = checked(repo, seed, map_path, out)
        calls.append(out)
        if len(calls)>1: report['status'] = 'no_validated_witness'
        return report
    state = run_campaign(**campaign_args,
        solve=lambda **kw: solver_report(kw, passed=True), certify=certify)
    assert state['status'] == 'plateau' and state['best_lap_s'] == 1.
    assert all(not a['certified'] for a in state['attempts'])

def test_existing_campaign_is_never_overwritten_and_source_changes_fail_closed(campaign_args):
    solve = lambda **kw: solver_report(kw, passed=True)
    run_campaign(**campaign_args, solve=solve, certify=checked)
    with pytest.raises(FileExistsError):
        run_campaign(**campaign_args, solve=solve, certify=checked)
    changed = dict(campaign_args, digest='different-source')
    with pytest.raises(ValueError, match='source/map/settings changed'):
        run_campaign(**changed, solve=solve, certify=checked, resume=True)


def test_exact_research_bytes_preserve_the_old_private_job_resume_pin(tmp_path, monkeypatch):
    import optimizer_input_campaign as app

    # Restore byte identity, not an exception to the existing code pin.
    restored = {'start_diversity.py':'a8d56c7996ff10a1fc48eb687b8fc3a577739fa43d2c9410a270d4eaa2a70e15',
                'start_selection_ab.py':'1f570aef380676aeb66ecf587f0dc5bea7badc8fc316ecc8feb3b45bd545e482'}
    for name,pin in restored.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==pin
    package_root=ROOT.parent
    pgm=package_root/'f1tenth_planning/maps/practice.pgm'
    upload=(pgm.read_bytes(),pgm.with_suffix('.yaml').read_bytes())
    # Virtual checkout closure for the exact mode transition; never delete from
    # the real checkout. The real manager builds and validates all manifests.
    source=tmp_path/'source'
    paths={p.relative_to(package_root) for p in ROOT.glob('*.py')}
    paths.update(map(Path,app.SOURCE_FILES))
    paths.update((Path('raceline_optimizer/command_ocp_kernel.cpp'),
                  Path('raceline_optimizer/clearance_policy.json')))
    for name in paths:
        dst=source/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((package_root/name).read_bytes())
    monkeypatch.setattr(app,'HERE',source/'raceline_optimizer')
    monkeypatch.setattr(app,'REPO',source)
    pinned_code=app._files_digest()
    started=[]
    def record_spawn(manager,fd,token):
        started.append((manager.root,token))
    def no_native(*a,**kw):
        pytest.fail('must not launch a process in the compatibility regression')
    monkeypatch.setattr(app.InputCampaignManager,'_spawn',record_spawn)
    monkeypatch.setattr(app.subprocess,'Popen',no_native)

    old=app.InputCampaignManager(tmp_path/'old-private-job')
    ready=old.create(*upload,direction='clockwise')
    assert ready['phase']=='ready'
    original_manifest=(old.bundle/'manifest.json').read_bytes()
    assert app.read_json(old.bundle/'manifest.json')['code']==pinned_code
    old.action('start')
    assert len(started)==1 and old.status()['phase']=='paused'
    original_state=old.state.read_bytes()
    original_clock=(old.job/'clock.json').read_bytes()

    # Exact PR32 change to the globbed inputs: only these two were removed.
    for name in restored:
        (app.HERE/name).unlink()
    assert app._files_digest()!=pinned_code
    reopened=app.InputCampaignManager(old.root)
    with pytest.raises(ValueError,match='optimizer changed; prepare a new revision'):
        reopened.action('resume')
    assert len(started)==1 and reopened.state.read_bytes()==original_state
    assert (reopened.bundle/'manifest.json').read_bytes()==original_manifest
    assert (reopened.job/'clock.json').read_bytes()==original_clock

    for name in restored:
        (app.HERE/name).write_bytes((ROOT/name).read_bytes())
    assert app._files_digest()==pinned_code
    result=app.InputCampaignManager(old.root).action('resume')
    assert result['phase']=='running' and result['id']==ready['id']
    assert len(started)==2
    assert (reopened.bundle/'manifest.json').read_bytes()==original_manifest
    assert (reopened.job/'clock.json').read_bytes()==original_clock
    assert not list(reopened.work.iterdir()) and not (reopened.engine/'build_task').exists()
