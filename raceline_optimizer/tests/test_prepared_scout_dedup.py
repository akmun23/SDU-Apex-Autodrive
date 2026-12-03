"""Exact pre-graph identity and opt-in campaign integration."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

import command_ocp
from autonomous_search import run_search
from scout_dedup import prepared_fingerprint
from test_autonomous_search import mock_solve, no_gains, settings, fixture_witness


def dummy_grid():
    return SimpleNamespace(origin=[-1., 2.], resolution=.05, yaw=.2, clearance=np.ones((4,4)))


def test_exact_preparation_and_policy_identity(settings):
    first = np.arange(21*43, dtype=float).reshape((21,43))
    controls = np.full((2,42), .1)
    policy = dict(workers=1, margin=.05, rear_slip=.25, count=42, winding=-1,
                  cuts=[(7, 9)], objective_mode='repair',
                  solver_options={'max_iter': 18, 'max_cpu_time': 10.})
    grid = dummy_grid()
    state_scales, control_scales = command_ocp.STATE_SCALES, command_ocp.CONTROL_SCALES
    def signature(x=first, u=controls, cfg=policy, map_grid=grid):
        return prepared_fingerprint(x, u, state_scales, control_scales, map_grid,
                                    settings['map_path'], policy=cfg)
    baseline = signature()
    assert baseline == signature(np.asfortranarray(first), np.asfortranarray(controls))
    shifted = first.copy()
    shifted[3,1] = np.nextafter(shifted[3,1], np.inf)
    assert baseline != signature(x=shifted)
    different = controls.copy()
    different[0,0] = np.nextafter(different[0,0], np.inf)
    assert baseline != signature(u=different)
    for k, v in dict(workers=2, margin=.06, rear_slip=.26, count=41, winding=1,
                     cuts=[(8,9)], objective_mode='smooth',
                     solver_options={'max_iter': 18, 'max_cpu_time': 11.}).items():
        assert baseline != signature(cfg={**policy, k:v})
    other_grid = dummy_grid()
    other_grid.origin = [-1., 2.1]
    assert baseline != signature(map_grid=other_grid)
    settings['map_path'].with_suffix('.yaml').write_text('resolution: .08\n')
    assert baseline != signature()


def test_gate_receives_effective_cuts_and_stops_before_graph(settings, monkeypatch):
    x, u = np.zeros((21,43)), np.full((2,42), .1)
    seen = []
    original = command_ocp.prepared_fingerprint
    monkeypatch.setattr(command_ocp, 'native_backend_identity', lambda _: {'test': 'ipopt'})
    monkeypatch.setattr(command_ocp, 'production_command_map', lambda *args: (None,'current-source'))
    monkeypatch.setattr(command_ocp, 'load_command_seed', lambda *args: (x,u,-1,42*.025))
    monkeypatch.setattr(command_ocp.MapGrid, 'load', lambda *args: dummy_grid())
    monkeypatch.setattr(command_ocp, 'inherited_clearance_cuts', lambda *args: [(3,9)])
    def fingerprint(*args, policy):
        seen.append(policy)
        return original(*args, policy=policy)
    monkeypatch.setattr(command_ocp, 'prepared_fingerprint', fingerprint)
    monkeypatch.setattr(command_ocp, 'command_problem',
                        lambda *a, **k: pytest.fail('must not construct graph for duplicate'))
    seed = settings['witness']
    command_ocp.save_json_checkpoint(seed.with_name('clearance_refinement.json'),
        dict(source_plant_sha256='current-source', intervals=42,
             map_sha256=command_ocp.hashlib.sha256(settings['map_path'].read_bytes()).hexdigest(),
             required_margin_m=.05, new_cuts=[[4,7]]))
    p = dict(settings)
    p.pop('witness'); p.pop('digest'); p.pop('margin')
    marker = command_ocp.solve_witness(**p, count=42, checkpoint=None, mesh=None, audit=None,
        command_seed=seed, clearance_cuts=[(2,8)], prepared_scout_gate=lambda _: {'round':0,'key':'42-dense'})
    assert seen[0]['cuts'] == [(2,8),(3,9),(4,7)]
    assert seen[0]['solver_options']['max_iter'] == 80
    assert marker['status'] == 'duplicate_prepared_scout'
    assert not (settings['output']/'witness.npz').exists()


def fake_producer(launched, *, skip_interrupt=False, identity_suffix=''):
    """Treat 40-settled as truly distinct and 41/38 as exact prepared repeats."""
    def solve(**kw):
        output = kw['output']
        identity = f"prepared-count-{kw['count']}{identity_suffix}"
        if output.parent.name == '40-settled':
            identity += '-different'
        gate = kw.get('prepared_scout_gate')
        if gate is not None:
            repeated = gate(identity)
            if repeated is not None:
                output.mkdir()
                command_ocp.save_json_checkpoint(output/'report.json',
                    dict(status='duplicate_prepared_scout', duplicate_of=repeated,
                         prepared_scout_identity=identity, trial_lap_s=kw['count']*.025))
                if skip_interrupt:
                    raise KeyboardInterrupt
                return
        launched.append((output.parent.name, gate is not None))
        result = mock_solve(**kw)
        if gate is not None:
            result['prepared_scout_identity'] = identity
            command_ocp.save_json_checkpoint(output/'report.json', result)
    return solve


@pytest.mark.parametrize('enabled,retries,expected_calls', [(False,0,6),(True,0,4),(True,1,6)])
def test_dedup_preserves_distinct_scouts_and_explicit_repeats(settings, enabled, retries, expected_calls):
    launched = []
    result = run_search(**settings, solve=fake_producer(launched), certify=no_gains, max_rounds=1,
                        deduplicate_scouts=enabled, duplicate_scout_retries=retries)
    attempts = result['rounds'][0]['attempts']
    assert len(attempts) == 6 and len(launched) == expected_calls
    assert {a['count'] for a in attempts} == {38,40,41}
    assert [a['key'] for a in attempts if 'duplicate_of' in a] == (
        ['41-dense','38-settled'] if enabled and not retries else [])
    assert result['best']['count'] == 42


def test_resume_recomputes_pending_omission_but_does_not_run_graph(settings):
    launched = []
    opts = dict(settings, certify=no_gains, max_rounds=1, deduplicate_scouts=True)
    with pytest.raises(KeyboardInterrupt):
        run_search(**opts, solve=fake_producer(launched, skip_interrupt=True))
    assert len(launched) == 3
    result = run_search(**opts, solve=fake_producer(launched), resume=True)
    assert len(launched) == 4
    first = result['rounds'][0]['attempts'][3]
    assert first['duplicate_of'] == dict(round=0,key='41-drop')
    assert first['replay']['status'] == 'not_run'
    assert Path(first['solve_report']).parent.name == 'solve_001'


def test_interrupted_prepared_scout_restarts_as_warm_start_not_omission(settings):
    calls = []
    def solve(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            fixture_witness(kwargs['output']/'best_iterate.npz', kwargs['count'])
            raise KeyboardInterrupt
        return mock_solve(**kwargs)
    opts = dict(settings, certify=no_gains, solve=solve, max_rounds=1, deduplicate_scouts=True)
    with pytest.raises(KeyboardInterrupt):
        run_search(**opts)
    result = run_search(**opts, resume=True, jobs_per_run=1)
    assert result['status'] == 'yielded'
    assert calls[0].get('prepared_scout_gate') is not None
    assert 'prepared_scout_gate' not in calls[1]
    assert calls[1]['command_seed'].name == 'best_iterate.npz'


def test_unknown_native_backend_cannot_enable_omission(tmp_path, monkeypatch):
    import scout_dedup
    from scout_dedup import native_backend_identity
    monkeypatch.setattr(scout_dedup, '_STARTUP_LOADER_OVERRIDE', False)
    for name in ('LD_LIBRARY_PATH', 'LD_PRELOAD', 'LD_AUDIT', 'CASADIPATH'):
        monkeypatch.delenv(name, raising=False)
    fake_casadi = SimpleNamespace(__file__=str(tmp_path/'__init__.py'), __version__='unit',
        GlobalOptions=SimpleNamespace(getCasadiPath=lambda: str(tmp_path)))
    assert native_backend_identity(fake_casadi) is None
    for name in ('libcasadi.so', 'libcasadi_nlpsol_ipopt.so', 'libipopt.so',
                 'libcoinmumps.so', 'libcoinmetis.so', 'libcasadi-tp-openblas.so', 'libz.so.1'):
        (tmp_path/name).write_bytes(b'fake bundled test binary')
    original = native_backend_identity(fake_casadi)
    assert original is not None
    (tmp_path/'libipopt.so').write_bytes(b'changed test binary')
    assert native_backend_identity(fake_casadi) != original
    with monkeypatch.context() as environment:
        environment.chdir(tmp_path)
        (tmp_path/'ipopt.opt').write_text('max_iter 3\n')
        assert native_backend_identity(fake_casadi) is None
    monkeypatch.setenv('CASADIPATH', '/unknown/path')
    assert native_backend_identity(fake_casadi) is None


def test_dedup_never_omits_selected_longer_continuation(settings):
    from test_autonomous_search import certificate
    launched = []
    def verify(repo, witness, map_path, output, margin, rear_slip_limit):
        return certificate(repo, witness, map_path, output, margin, rear_slip_limit,
            passed=witness.parent.name == 'inputs', slack=.002, drift=.01, defect=.01)
    result = run_search(**settings, solve=fake_producer(launched), certify=verify, max_rounds=1,
                        deduplicate_scouts=True, max_extensions=1)
    final = result['rounds'][0]['attempts'][-1]
    assert final['kind'] == 'continue' and 'duplicate_of' not in final
    assert launched[-1] == (final['key'], False)


def test_missing_old_replay_is_not_an_omission_witness(settings):
    launched = []
    opts = dict(settings, solve=fake_producer(launched), certify=no_gains, max_rounds=1,
                deduplicate_scouts=True)
    first = run_search(**opts, jobs_per_run=3)
    Path(first['rounds'][0]['attempts'][0]['replay_report']).unlink()
    final = run_search(**opts, resume=True)
    assert 'duplicate_of' not in final['rounds'][0]['attempts'][3]
    assert ('41-dense', True) in launched


def test_mismatched_state_identity_cannot_suppress_distinct_scout(settings):
    launched = []
    opts = dict(settings, solve=fake_producer(launched), certify=no_gains, max_rounds=1,
                deduplicate_scouts=True)
    state = run_search(**opts, jobs_per_run=3)
    state['rounds'][0]['attempts'][0]['prepared_scout_identity'] = 'prepared-count-40-different'
    command_ocp.save_json_checkpoint(settings['output']/'search.json', state)
    final = run_search(**opts, resume=True)
    assert 'duplicate_of' not in final['rounds'][0]['attempts'][4]
    assert ('40-settled', True) in launched


def test_resume_pending_omission_with_changed_solver_policy_runs_new_scout(settings):
    launched = []
    opts = dict(settings, certify=no_gains, max_rounds=1, deduplicate_scouts=True)
    with pytest.raises(KeyboardInterrupt):
        run_search(**opts, solve=fake_producer(launched, skip_interrupt=True))
    assert len(launched) == 3
    result = run_search(**opts, solve=fake_producer(launched, identity_suffix='-new-policy'),
                        resume=True, jobs_per_run=1)
    first = result['rounds'][0]['attempts'][3]
    assert first['key'] == '41-dense' and 'duplicate_of' not in first
    assert launched[-1] == ('41-dense', True)
