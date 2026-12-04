import ast
from collections import defaultdict
import inspect
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

import command_ocp as ocp


_STOCK = dict(max_iter=80, max_cpu_time=120., hessian_approximation='limited-memory',
              mu_strategy='adaptive', bound_relax_factor=0., tol=1.e-6,
              acceptable_tol=1.e-5, print_level=5)
_EXTENDED = dict(limited_memory_aug_solver='extended', linear_solver='mumps', option_file_name='')


def test_stock_checkpoint_layout_preserved_and_opt_in_recorded(monkeypatch):
    saved = {}
    monkeypatch.setattr(ocp, 'save_npz_checkpoint', lambda _path, **kw: saved.update(kw))
    payload = (None, np.zeros((21, 3)), np.zeros((2, 2)), 'source', 3.e-7, 5)
    ocp.save_command_checkpoint(*payload)
    assert set(saved) == {'schema', 'state', 'controls', 'dt_s', 'lap_time_s',
                          'source_sha256', 'max_constraint_violation', 'iteration'}
    saved.clear()
    ocp.save_command_checkpoint(*payload, limited_memory_aug_solver='extended')
    stream = BytesIO()
    np.savez_compressed(stream, **saved)
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as archive:
        assert archive['schema'].item() == 'production-command-ocp/v1'
        assert {k: archive[k].item() for k in _EXTENDED} == _EXTENDED


class _NoDiskOutput:
    def __init__(self, path='fake', created=None):
        self.path = Path(path)
        self.created = [] if created is None else created

    @property
    def name(self):
        return self.path.name

    def __truediv__(self, s):
        return _NoDiskOutput(self.path / s, self.created)

    def exists(self):
        return False

    def mkdir(self, *, parents):
        self.created.append(self.path)

    def resolve(self):
        return self.path.resolve()


def test_rejects_untrusted_value_before_creating_output(monkeypatch):
    output = _NoDiskOutput()
    for bad in ('auto', {}, None, 1, 'extended\nmax_iter 0'):
        with pytest.raises(ValueError, match='unsupported command limited-memory augmentation'):
            ocp.solve_witness(repo=None, checkpoint=None, mesh=None, audit=None, map_path=None,
                              output=output, limited_memory_aug_solver=bad)
    assert not output.created


def _inputs(monkeypatch):
    engine = Path(ocp.__file__).parent
    map_file = engine / 'map_track.py'  # stable bytes only; the geometry is mocked
    seed = engine / 'command_ocp.py'  # stable initializer hash for the report
    states = np.zeros((21, 3))
    states[2, -1] = 2*np.pi
    controls = np.ones((2, 2))
    grid = SimpleNamespace(resolution=.05, yaw=0., origin=(0., 0.),
                           clearance=np.ones((1, 1)))
    monkeypatch.setattr(ocp, 'Path', lambda p: SimpleNamespace(exists=lambda: False,
        is_symlink=lambda: False) if p == 'ipopt.opt' else Path(p))
    monkeypatch.setattr(ocp, 'production_command_map', lambda *_: (None, 'source'))
    monkeypatch.setattr(ocp, 'load_command_seed', lambda *_: (states, controls, 1, .05))
    monkeypatch.setattr(ocp, 'inherited_clearance_cuts', lambda *_: [])
    monkeypatch.setattr(ocp, 'MapGrid', SimpleNamespace(load=lambda _path: grid))
    setup = dict(repo=engine.parent, checkpoint=None, mesh=None, audit=None,
                 map_path=map_file, command_seed=seed, count=2)
    return states, controls, setup


def test_prepared_identity_does_not_mix_solver_policies(monkeypatch):
    _, _, setup = _inputs(monkeypatch)
    monkeypatch.setattr(ocp, 'native_backend_identity', lambda _: {'backend': 'mock'})
    seen = []
    observed_options = []
    actual = ocp.prepared_fingerprint

    def fingerprint(*args, **kw):
        observed_options.append(dict(kw['policy']['solver_options']))
        return actual(*args, **kw)

    monkeypatch.setattr(ocp, 'prepared_fingerprint', fingerprint)
    monkeypatch.setattr(ocp, 'save_json_checkpoint', lambda *_: None)
    # This gate returns a duplicate mechanically to avoid EVER building Opti.
    def duplicate(digest):
        seen.append(digest)
        return 'prior-replayed-identity'

    cfg = (_STOCK, _STOCK, dict(_STOCK, **_EXTENDED))
    for i, mode in enumerate(({}, {'limited_memory_aug_solver': 'sherman-morrison'},
                              {'limited_memory_aug_solver': 'extended'})):
        report = ocp.solve_witness(**setup, output=_NoDiskOutput(f'candidate-{i}'),
                                   prepared_scout_gate=duplicate, **mode)
        assert report['status'] == 'duplicate_prepared_scout'
        assert report.get('limited_memory_aug_solver') == cfg[i].get('limited_memory_aug_solver')
    assert observed_options == list(cfg)
    assert seen[0] == seen[1] and seen[1] != seen[2]


def test_options_dispatch_and_durable_refinement_keep_provenance(monkeypatch):
    states, controls, setup = _inputs(monkeypatch)
    archives = defaultdict(list)
    reports = {}
    getter = {'all-x': np.zeros(2), 'state': states, 'control': controls}.__getitem__
    opti = SimpleNamespace(x='all-x', g='all-g', f='objective', lbg='lower', ubg='upper',
                           nx=2, ng=1, initial=lambda: None,
                           value=lambda *_: np.zeros(1),
                           debug=SimpleNamespace(value=getter),
                           stats=lambda: {'return_status': 'User_Requested_Stop', 'iter_count': 0})
    monkeypatch.setattr(ocp, 'ca', SimpleNamespace(
        Function=lambda name, *_: (lambda _: 1.) if name == 'command_objective' else
        (lambda _: np.zeros(1))))
    monkeypatch.setattr(ocp, 'command_problem', lambda *args, **kw: (opti, 'state', 'control', None))
    monkeypatch.setattr(ocp, 'save_npz_checkpoint', lambda p, **kw: archives[p.name].append(kw))
    monkeypatch.setattr(ocp, 'save_json_checkpoint', lambda p, data: reports.update({p.name: data}))
    monkeypatch.setattr(ocp, 'check_full_witness', lambda *args, **kw: dict(
        full_lap_xy_max_m=.0001, minimum_1ms_footprint_slack_m=-.01))
    monkeypatch.setattr(ocp, 'source_clearance_refinement', lambda *_: [(1, 7)])
    monkeypatch.setattr(ocp, 'witness_quality', lambda *_: {})

    # Main has no lazy keyword. The independently reviewed PR28 seam enables it.
    expected_lazy = any(isinstance(n, ast.keyword) and n.arg == 'lazy_primal'
                        and isinstance(n.value, ast.Constant) and n.value.value is True
                        for n in ast.walk(ast.parse(inspect.getsource(ocp.solve_witness))))
    monkeypatch.setenv('IPOPT_DEFAULT_LINEAR_SOLVER', 'unrelated-solver')

    def prohibit_ambient_file_probe(p):
        assert p != 'ipopt.opt'  # disable native file load rather than depending on a CWD check
        return Path(p)

    monkeypatch.setattr(ocp, 'Path', prohibit_ambient_file_probe)

    def dispatch(p, callback, options, *, lazy_primal=False):
        assert p is opti and lazy_primal is expected_lazy
        assert options == dict(_STOCK, **_EXTENDED)
        reason = callback(0, getter)
        assert reason == 'source_clearance_refinement'
        return SimpleNamespace(error=None, reason=reason, initialization={}, options=options,
                               native_bounds=True, stop_iteration=0)

    monkeypatch.setattr(ocp, 'solve_with_controlled_stop', dispatch)
    report = ocp.solve_witness(**setup, output=_NoDiskOutput(), limited_memory_aug_solver='extended')
    assert report['status'] == 'no_validated_witness'
    assert {k: report['ipopt_options'][k] for k in _EXTENDED} == _EXTENDED
    assert report['requested_source_clearance_cuts'] == [[1, 7]]
    assert list(archives) == ['best_iterate.npz', 'witness.npz']
    assert len(archives['best_iterate.npz']) == 2  # initial save plus kept post-replay primal
    assert all({k: q[k] for k in _EXTENDED} == _EXTENDED
               for records in archives.values() for q in records)
    assert {k: reports['clearance_refinement.json'][k] for k in _EXTENDED} == _EXTENDED

    def unavailable(*args, **kwargs):
        return SimpleNamespace(error='backend not linked', options=dict(_STOCK, **_EXTENDED))

    archives.clear()
    reports.clear()
    monkeypatch.setattr(ocp, 'solve_with_controlled_stop', unavailable)
    with pytest.raises(RuntimeError, match='did not return usable output'):
        ocp.solve_witness(**setup, output=_NoDiskOutput(), limited_memory_aug_solver='extended')
    assert not archives and not reports


def test_cli_scopes_option_to_direct_generator(monkeypatch):
    captured = []
    def solve(**kw):
        captured.append(kw)
        return {'status': 'source_witness_passed'}

    monkeypatch.setattr(ocp, 'solve_witness', solve)
    baseline = ['command_ocp.py', '--map', 'map', '--output',
                './.command-aug-test-output-do-not-create/run', '--command-seed', 'seed']
    for extra in ([], ['--limited-memory-aug-solver', 'sherman-morrison'],
                  ['--limited-memory-aug-solver', 'extended']):
        monkeypatch.setattr(sys, 'argv', baseline + extra)
        ocp.main()
    assert captured[0] == captured[1]
    assert captured[2] == dict(captured[0], limited_memory_aug_solver='extended')
    for bad in ('--time-predictor', '--validate-only'):
        monkeypatch.setattr(sys, 'argv', baseline + [bad, '--limited-memory-aug-solver', 'extended'])
        with pytest.raises(SystemExit) as exc:
            ocp.main()
        assert exc.value.code == 2
    assert len(captured) == 3
