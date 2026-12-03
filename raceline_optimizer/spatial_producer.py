"""Opt-in, same-duration spatial candidate generation. No publication or promotion.

A caller must supply a trusted parent policy binding and its out-of-band digest.
The producer replays the parent and every candidate on frozen map bytes. Its
receipt is only a proposal; the outer runner owns independent replay and ranking.
Use a trusted, immutable checkout, native build cache, and dependency environment.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from collections.abc import Mapping

import numpy as np

SCHEMA = 'sdu-spatial-same-time-proposal/v1'
BINDING_SCHEMA = 'sdu-certified-parent-policy/v2'
# Keep the existing source-solver floor, with a producer-specific upper bound
# on full-state projection, recursive replay and the number of dense samples.
# Neither end changes source certification or claims a feasible time floor.
MIN_HOLDS = 30
MAX_HOLDS = 512
HOLD_DT = .025
SOURCE_DT = .001
TICKS_PER_HOLD = 25
HEXDIGEST = re.compile(r'[a-f0-9]{64}')
PLANT_SOURCE_PATHS = ('f1tenth_mpc/src/unity_source_plant.cpp',
                      'f1tenth_mpc/src/unity_source_plant_c.cpp',
                      'f1tenth_mpc/include/unity_source_plant.hpp',
                      'f1tenth_mpc/include/unity_source_plant_c.h')
COMMAND_KERNEL_PATH = 'raceline_optimizer/command_ocp_kernel.cpp'
BASE_GATE_FILES = {
    'raceline_optimizer/' + name for name in (
        'command_ocp.py', 'command_ocp_kernel.cpp', 'clearance_policy.json',
        'map_track.py', 'optimizer_solver.py', 'track_optimizer.py',
        'plant_library.py', 'rigid_pose_polish.py', 'path_frame.py',
    )
} | {
    'f1tenth_mpc/' + name for name in (
        'src/unity_source_plant.cpp', 'src/unity_source_plant_c.cpp',
        'include/unity_source_plant.hpp', 'include/unity_source_plant_c.h',
    )
}
EXTRA_GATE_FILES = {
    'raceline_optimizer/command_realizability.py',
    'raceline_optimizer/vehicle_model.py',
}


class SpatialProducerCancelled(KeyboardInterrupt):
    """The caller stopped the bounded spatial attempt cooperatively."""


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def _inside(path, directory):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(Path(directory).resolve(strict=True)):
        raise ValueError('proposal artifact is outside its own output directory')
    return path


def _path_sha(table, path, digest):
    if not isinstance(digest, str) or not HEXDIGEST.fullmatch(digest) or table[path] != digest:
        raise ValueError(f'wrong or missing hash for spatial input {path}')


def _source_keys(repo):
    # Mirror the unchanged command and recursive source factories, without a
    # native load until both exact library bytes have passed their trusted pins.
    compiler = subprocess.check_output(['g++', '--version'], timeout=5)
    command_hash = hashlib.sha256(compiler+b'-O3 -ffp-contract=off')
    recursive_hash = hashlib.sha256()
    for name in PLANT_SOURCE_PATHS:
        path = repo/name
        contents = path.read_bytes()
        command_hash.update(contents)
        recursive_hash.update(str(path).encode())
        recursive_hash.update(contents)
    command_hash.update((repo/COMMAND_KERNEL_PATH).read_bytes())
    return command_hash.hexdigest(), recursive_hash.hexdigest()


def _module_origins(repo):
    modules = [Path(p).stem for p in BASE_GATE_FILES | EXTRA_GATE_FILES if p.endswith('.py')]
    modules.extend(('spatial_producer_geometry','spatial_producer_projection','placement_search'))
    for name in modules:
        loaded = sys.modules.get(name)
        if loaded is not None and Path(loaded.__file__).resolve() != repo/'raceline_optimizer'/f'{name}.py':
            raise ValueError(f'optimizer module loaded from a different checkout: {name}')


def _pin_gate(repo, binding):
    """Accept the exact reviewed v2 gate set, with optional extended closure."""
    gate = binding.get('gate_file_sha256')
    d = binding.get('source_plant_sha256')
    if not isinstance(gate, dict) or not isinstance(d, str) or not HEXDIGEST.fullmatch(d):
        raise ValueError('malformed pinned spatial gate')
    native = [k for k in gate if re.fullmatch(
        r'build_task/source_witness/lib_apex_source_[a-f0-9]{16}\.so', k)]
    if len(native) != 1:
        raise ValueError('spatial gate must pin one native recursive verifier')
    exact = BASE_GATE_FILES | {native[0], f'build_task/command_ocp/command_ocp_{d[:20]}.so'}
    if set(gate) not in (exact, exact | EXTRA_GATE_FILES):
        raise ValueError('incomplete or unknown spatial gate file set')
    for path in exact | EXTRA_GATE_FILES:
        resolved = (repo/path).resolve(strict=True)
        if resolved != repo/path:
            raise ValueError('spatial gate files must not be symlinks')
        if path in gate and _sha(resolved) != gate[path]:
            raise ValueError(f'pinned spatial gate changed: {path}')
    source_key, recursive_key = _source_keys(repo)
    if d != source_key or native[0] != f'build_task/source_witness/lib_apex_source_{recursive_key[:16]}.so':
        raise ValueError('pinned gate does not match the libraries selected in this exact checkout')
    # New bindings retain the transitive source hashes even on legacy-v2 input.
    return {path: _sha(repo/path) for path in sorted(exact | EXTRA_GATE_FILES)}


def _inputs(witness, map_path, expected_contract):
    if not isinstance(expected_contract, Mapping) or not {'binding','binding_sha256'} <= expected_contract.keys():
        raise ValueError('spatial producer requires an explicit parent binding and trusted SHA-256')
    if set(expected_contract) - {'binding', 'binding_sha256', 'policy_report'}:
        raise ValueError('unknown spatial contract keys')
    return {
        'witness.npz': Path(witness),
        'track.pgm': Path(map_path),
        'track.yaml': Path(map_path).with_suffix('.yaml'),
        'policy-binding.json': Path(expected_contract['binding']),
        'report.json': Path(expected_contract.get('policy_report') or Path(witness).with_name('report.json')),
    }


def _require_report_duration(report, count):
    if report.get('trial_lap_s') != count * HOLD_DT:
        raise ValueError(f'wrong source report duration for the exact {count}-hold archive')


def _policy(table, binding, report, expected_contract, margin, rear_slip_limit, *, count):
    _path_sha(table, 'policy-binding.json', expected_contract['binding_sha256'])
    if binding.get('schema') != BINDING_SCHEMA or report.get('status') != 'source_witness_passed':
        raise ValueError('spatial input needs v2 binding to a passing parent report')
    for name, key in [('witness.npz', 'witness_sha256'), ('track.pgm','map_sha256'),
                      ('track.yaml','yaml_sha256'), ('report.json','report_sha256')]:
        _path_sha(table, name, binding.get(key))
    if (report.get('source_plant_sha256') != binding.get('source_plant_sha256')
            or report.get('map_sha256') != binding['map_sha256']
            or report.get('required_margin_m') != binding.get('required_margin_m')
            or 'rear_slip_limit' not in report or 'rear_slip_limit' not in binding
            or report['rear_slip_limit'] != binding['rear_slip_limit']):
        raise ValueError('bound report disagrees with spatial input policy')
    _require_report_duration(report, count)
    floor = float(binding['required_margin_m'])
    cap = binding['rear_slip_limit']
    if (not math.isfinite(floor) or not math.isfinite(margin) or margin < max(.05, floor)
            or (cap is not None and (not math.isfinite(cap) or cap <= 0))
            or (rear_slip_limit is not None and (not math.isfinite(rear_slip_limit) or rear_slip_limit <= 0))
            or (cap is not None and (rear_slip_limit is None or rear_slip_limit > cap))):
        raise ValueError('spatial request would weaken or invalidate the bound parent policy')


def _witness_arrays(archive, expected_digest, *, expected_count=None):
    """Derive count from exact archive commands, never from duration metadata."""
    with np.load(archive, allow_pickle=False) as data:
        if (str(data['schema'].item()) != 'production-command-ocp/v1'
                or float(data['dt_s']) != HOLD_DT
                or str(data['source_sha256'].item()) != expected_digest):
            raise ValueError('spatial parent has incompatible schema, hold period, or plant')
        x, u = np.asarray(data['state']), np.asarray(data['controls'])
    if u.ndim != 2 or u.shape[0] != 2:
        raise ValueError('spatial witness must contain two full held commands per interval')
    count = u.shape[1]
    if not MIN_HOLDS <= count <= MAX_HOLDS:
        raise ValueError(f'spatial hold count must be between {MIN_HOLDS} and {MAX_HOLDS} inclusive')
    if expected_count is not None and count != expected_count:
        raise ValueError(f'spatial candidate changes duration: {count} holds instead of {expected_count}')
    if x.shape != (21, count + 1) or not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError('spatial witness has bad state or command dimensions or non-finite values')
    guard = [(u[0], -np.pi/6, np.pi/6), (u[1], .001, 1), (x[3], .35, 16),
             (x[12], -np.pi/3, np.pi/3), (x[14], -np.pi/3, np.pi/3),
             (x[10], -.1, .1), (x[16], -np.pi/6, np.pi/6)]
    if any(v.min() < lo-1e-10 or v.max() > hi+1e-10 for v, lo, hi in guard):
        raise ValueError('spatial witness violates existing source solver bounds')
    winding = round((x[2,-1] - x[2,0]) / (2*np.pi))
    if abs(winding) != 1:
        raise ValueError('spatial parent is not exactly one winding')
    return x, winding, count


def _require_exact_baseline_arrays(parent_archive, baseline_archive):
    """Match the pinned source primal, ignoring archive metadata and compression."""
    with np.load(parent_archive, allow_pickle=False) as parent, np.load(baseline_archive, allow_pickle=False) as baseline:
        for name in ('state','controls'):
            expected, actual = parent[name], baseline[name]
            if (actual.shape != expected.shape or actual.dtype != expected.dtype
                    or actual.tobytes(order='C') != expected.tobytes(order='C')):
                raise ValueError(f'spatial receipt baseline {name} differs from the exact pinned parent')


def _initialize_paths(repo, output):
    original_output = Path(output)
    if original_output.is_symlink():
        raise ValueError('spatial output may not be a symlink')
    repo, output = Path(repo).resolve(strict=True), original_output.resolve()
    if repo != Path(__file__).resolve().parents[1]:
        raise ValueError('use the spatial producer from the exact selected repository')
    if output.is_relative_to(repo):
        raise ValueError('spatial output must be outside the repository')
    return repo, output


def _atomic(path, obj):
    from tempfile import NamedTemporaryFile
    import os
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(obj, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def run_spatial_proposer(*, repo, witness, map_path, output, margin, rear_slip_limit=None,
                         cancel_requested=None, expected_contract=None,
                         seed=3261, basin=2, scale=.08, wall_seconds=240., focus=()):
    """Return a strictly better same-time source proposal, or None after a completed search.

    Rejected attempts, errors, and cancellations never return an artifact.
    The same-duration attempt is manual opt-in through the campaign. It uses no
    IPOPT budget or deployment knobs. Preserve output to examine the receipt.
    """
    repo, output = _initialize_paths(repo, output)
    if not (isinstance(seed, int) and 0 <= seed < 2**32 and isinstance(basin, int)
            and 0 <= basin <= 5 and 0 < scale <= .25):
        raise ValueError('invalid fixed-time spatial proposal seed or scale')
    focus = tuple(tuple(item) for item in focus)
    if len(focus)>6 or any(len(item)!=3 or not all(math.isfinite(x) for x in item)
                           or not (0 <= item[0] < 1 and .015 <= item[1] <= .20 and abs(item[2]) <= .12)
                           for item in focus):
        raise ValueError('invalid focus spans for spatial proposal')
    if not math.isfinite(wall_seconds) or wall_seconds <= 0:
        raise ValueError('spatial wall budget must be positive and finite')
    deadline = time.monotonic() + wall_seconds
    inputs = _inputs(witness, map_path, expected_contract)
    output.mkdir(parents=True, exist_ok=False)
    state = dict(schema=SCHEMA, result='running', stage='initializing', candidate=None,
                 unity_validated=False, runtime_promoted=False,
                 policy=dict(margin=margin, rear_slip_limit=rear_slip_limit))
    receipt = output/'proposal.json'

    def journal(stage, **fields):
        state.update(stage=stage, **fields)
        _atomic(receipt, state)

    def stop():
        return time.monotonic() >= deadline or (cancel_requested is not None and cancel_requested())

    def poll():
        if stop():
            raise SpatialProducerCancelled('spatial wall budget expired' if time.monotonic()>=deadline
                                           else 'spatial proposal cancelled')

    journal('freezing-input')
    try:
        poll()
        frozen = output/'inputs'
        frozen.mkdir(mode=0o700)
        for name, original in inputs.items():
            (frozen/name).write_bytes(original.read_bytes())
        hashes = {name: _sha(frozen/name) for name in inputs}
        _path_sha(hashes, 'policy-binding.json', expected_contract['binding_sha256'])
        binding, parent_report = (_json(frozen/name) for name in ('policy-binding.json','report.json'))
        _path_sha(hashes, 'witness.npz', binding.get('witness_sha256'))
        xs, turn, count = _witness_arrays(frozen/'witness.npz', binding.get('source_plant_sha256'))
        _policy(hashes, binding, parent_report, expected_contract, margin, rear_slip_limit, count=count)
        gates = _pin_gate(repo, binding)
        _module_origins(repo)
        # Native/cache allowlist and policy were checked before calling or loading repo code.
        from command_ocp import certify_witness, production_command_map, save_command_checkpoint, seed_dynamic_defect
        from spatial_producer_geometry import scout, initializer
        from spatial_producer_projection import project
        from placement_search import search_certified_placement

        _module_origins(repo)
        model, digest = production_command_map(repo, repo/'build_task/command_ocp')
        if binding['source_plant_sha256'] != digest or _pin_gate(repo, binding) != gates:
            raise ValueError('bound source gate changed during model load')
        producers = _producer_files()
        journal('recertifying-input', inputs=hashes, gate_files=gates, source_sha256=digest,
                hold_count=count, configuration=dict(seed=seed, basin=basin, scale=scale, wall_seconds=wall_seconds, focus=focus), producer_files=producers)

        def evaluate(candidate, folder):
            poll()
            x, winding, _ = _witness_arrays(candidate, digest, expected_count=count)
            if winding != turn or np.max(np.linalg.norm(x[:2] - xs[:2], axis=0)) > .50:
                raise ValueError('candidate departed the ordered parent geometry basin')
            data = certify_witness(repo, candidate, frozen/'track.pgm', folder,
                                   margin=margin, rear_slip_limit=rear_slip_limit)
            poll()
            _require_report_duration(data, count)
            raw = float(data['rollout']['minimum_1ms_footprint_slack_m'])
            accepted = (
                data['status'] == 'source_witness_passed' and raw >= 0 and math.isfinite(raw)
                and data['source_plant_sha256'] == digest and data['map_sha256'] == hashes['track.pgm']
                and data['required_margin_m'] == margin and data['rear_slip_limit'] == rear_slip_limit
            )
            entry = dict(
                passed=accepted, raw_status=data['status'], lap_s=data['trial_lap_s'],
                minimum_extra_margin_m=raw, recursion_xy_max_m=data['rollout']['full_lap_xy_max_m'],
                witness=str(folder/'witness.npz'), artifact_sha256=_sha(folder/'witness.npz'),
                report=str(folder/'report.json'), report_sha256=_sha(folder/'report.json'),
            )
            if accepted:
                bp = folder/'policy-binding.json'
                _atomic(bp, dict(schema=BINDING_SCHEMA, witness_sha256=entry['artifact_sha256'],
                                 report_sha256=entry['report_sha256'], gate_file_sha256=gates,
                                 source_plant_sha256=digest, required_margin_m=margin,
                                 rear_slip_limit=rear_slip_limit, map_sha256=hashes['track.pgm'],
                                 yaml_sha256=hashes['track.yaml']))
                entry.update(binding=str(bp), binding_sha256=_sha(bp))
            return entry

        baseline_path = output/'baseline'
        baseline = evaluate(frozen/'witness.npz', baseline_path)
        if not baseline['passed']:
            raise ValueError('pinned spatial parent failed fresh source replay')
        with np.load(baseline_path/'source_trace.npz',allow_pickle=False) as trace, np.load(frozen/'witness.npz',allow_pickle=False) as parent:
            if (float(trace['dt_s']) != SOURCE_DT or float(trace['command_dt_s']) != HOLD_DT
                    or trace['state'].shape != (21, count*TICKS_PER_HOLD+1)
                    or not np.isfinite(trace['state']).all()
                    or not np.array_equal(trace['commands'],parent['controls'])
                    or not np.allclose(trace['state'][:,0],xs[:,0],atol=1e-12,rtol=0.)):
                raise ValueError('fresh spatial source trace does not match pinned parent')

        floor = baseline['minimum_extra_margin_m']
        journal('scouting', baseline=baseline)
        trajectory, knots, coefficients, stats = scout(
            baseline_path/'source_trace.npz', frozen/'track.pgm', margin,
            max(.018, floor+.008), seed, basin, poll, focus=focus,
        )
        _atomic(output/'scout.json', stats)
        trials = []
        winner = None
        if np.any(coefficients):
            x,u,actual_digest = initializer(trajectory, knots, coefficients, scale, baseline_path, repo)
            if actual_digest != digest:
                raise ValueError('spatial initializer source changed')
            start = output/'spatial-initializer.npz'
            save_command_checkpoint(start, x, u, digest, seed_dynamic_defect(model,x,u,1), -1)
            for i in range(4):
                poll()
                stage = 'projection' if i == 0 else f'tick-correction-{i}'
                journal(stage, trials=trials)
                dest = output/stage
                trace = None if i == 0 else start.with_name('source_trace.npz')
                project(start, dest, repo=repo, map_path=frozen/'track.pgm', margin=margin,
                        trace=trace, reserve=max(.0015, floor+.0015), poll=poll)
                result = evaluate(dest/'witness.npz', output/(stage+'-replay'))
                trials.append(result)
                if result['passed'] and result['minimum_extra_margin_m'] > floor:
                    winner = result
                    break
                if result['recursion_xy_max_m'] > .05:
                    break
                start = Path(result['witness'])
        poll()
        journal('canonical-placement', trials=trials)
        parent = winner if winner is not None else baseline
        def placement_poll():
            poll()
            return False

        placed = search_certified_placement(
            repo=repo, witness=Path(parent['witness']), map_path=frozen/'track.pgm',
            output=output/'placement', margin=margin, rear_slip_limit=rear_slip_limit,
            cancel_requested=placement_poll,
        )
        if placed is not None:
            checked = evaluate(placed, output/'placement-replay')
            trials.append(checked)
            if checked['passed'] and checked['minimum_extra_margin_m'] > parent['minimum_extra_margin_m']:
                winner = checked
        poll()
        if producers != _producer_files() or (_pin_gate(repo, binding) != gates or hashes != {name:_sha(frozen/name) for name in inputs}):
            raise ValueError('certification inputs changed during spatial proposal')
        journal('done', result='candidate' if winner else 'no_improvement', trials=trials, candidate=winner)
        read_proposal_receipt(output=output, repo=repo, witness=witness, map_path=map_path,
                              margin=margin, rear_slip_limit=rear_slip_limit, expected_contract=expected_contract)
        return Path(winner['witness']) if winner else None
    except KeyboardInterrupt:
        journal('cancelled', result='cancelled', candidate=None,
                stopped_reason='wall-budget' if time.monotonic()>=deadline else 'cancelled')
        raise
    except Exception as exc:
        journal('error', result='error', candidate=None, error=f'{type(exc).__name__}: {exc}')
        raise


def read_proposal_receipt(*, output, repo, witness, map_path, margin,
                          rear_slip_limit=None, expected_contract=None):
    """Check a finished artifact receipt for exact inputs, hashes and containment.

    This checks persisted evidence, not a new physics run. A separate caller
    replay of the returned witness is still necessary before adoption.
    """
    repo, output = _initialize_paths(repo, output)
    data = _json(_inside(output/'proposal.json',output))
    if (data.get('schema') != SCHEMA or data.get('stage') != 'done'
            or data.get('result') not in ('candidate','no_improvement')
            or data.get('policy') != dict(margin=margin,rear_slip_limit=rear_slip_limit)
            or data.get('runtime_promoted') is not False or data.get('unity_validated') is not False):
        raise ValueError('spatial receipt is non-terminal, unsupported, or has different policy')
    inputs = _inputs(witness, map_path, expected_contract)
    frozen = output/'inputs'
    hashes = {name: _sha(path) for name, path in inputs.items()}
    if data['inputs'] != hashes or hashes != {name:_sha(_inside(frozen/name,output)) for name in inputs}:
        raise ValueError('spatial receipt input mismatch')
    _path_sha(hashes, 'policy-binding.json', expected_contract['binding_sha256'])
    binding, report = (_json(frozen/name) for name in ('policy-binding.json','report.json'))
    _path_sha(hashes, 'witness.npz', binding.get('witness_sha256'))
    _, turn, count = _witness_arrays(frozen/'witness.npz', binding.get('source_plant_sha256'))
    _policy(hashes,binding,report,expected_contract,margin,rear_slip_limit,count=count)
    if type(data.get('hold_count')) is not int or data['hold_count'] != count:
        raise ValueError('spatial receipt hold count disagrees with the exact bound witness')
    gates = _pin_gate(repo,binding)
    if data['gate_files'] != gates or data['source_sha256'] != binding['source_plant_sha256']:
        raise ValueError('spatial receipt gate mismatch')
    if data['producer_files'] != _producer_files():
        raise ValueError('spatial producer implementation changed since receipt creation')

    def check(entry, *, baseline=False):
        if not isinstance(entry,dict) or not entry.get('passed'):
            raise ValueError('spatial receipt lost a passing source record')
        ww,rr,bb = [_inside(entry[k],output) for k in ('witness','report','binding')]
        if [_sha(p) for p in (ww,rr,bb)] != [entry[k] for k in ('artifact_sha256','report_sha256','binding_sha256')]:
            raise ValueError('spatial receipt artifact hash mismatch')
        _, proposed_turn, _ = _witness_arrays(ww, data['source_sha256'], expected_count=count)
        if baseline:
            _require_exact_baseline_arrays(frozen/'witness.npz', ww)
        if proposed_turn != turn:
            raise ValueError('spatial receipt artifact reversed parent winding')
        r,b = _json(rr),_json(bb)
        _require_report_duration(r, count)
        if b != dict(schema=BINDING_SCHEMA,witness_sha256=entry['artifact_sha256'],
                     report_sha256=entry['report_sha256'],map_sha256=hashes['track.pgm'],
                     yaml_sha256=hashes['track.yaml'],source_plant_sha256=data['source_sha256'],
                     required_margin_m=margin,rear_slip_limit=rear_slip_limit,gate_file_sha256=gates):
            raise ValueError('spatial receipt output binding mismatch')
        measured = r['rollout']['minimum_1ms_footprint_slack_m']
        if (r['status'] != 'source_witness_passed' or not math.isfinite(measured) or measured < 0
                or measured != entry['minimum_extra_margin_m'] or entry.get('lap_s') != count * HOLD_DT
                or r['source_plant_sha256'] != data['source_sha256'] or r['map_sha256'] != hashes['track.pgm']
                or r['required_margin_m'] != margin or r['rear_slip_limit'] != rear_slip_limit):
            raise ValueError('spatial receipt failed stored source certificate integrity')
        return measured

    floor = check(data['baseline'], baseline=True)
    selected = data['candidate']
    if data['result'] == 'candidate':
        if selected not in data['trials'] or check(selected) <= floor:
            raise ValueError('spatial receipt candidate not a strict source improvement')
    elif selected is not None:
        raise ValueError('spatial no-improvement receipt cannot return an artifact')
    return data


def _producer_files():
    return {name:_sha(Path(__file__).with_name(name)) for name in (
        'spatial_producer.py','spatial_producer_geometry.py','spatial_producer_projection.py',
        'placement_search.py',
    )}


def preflight_spatial_parent(*,repo,witness,map_path,margin,rear_slip_limit=None,expected_contract=None):
    """Stop a runner before any source model load if the explicit pin is wrong."""
    repo = Path(repo).resolve(strict=True)
    if repo != Path(__file__).resolve().parents[1]:
        raise ValueError('use the spatial producer from the exact selected repository')
    paths = _inputs(witness,map_path,expected_contract)
    raw = {key:path.read_bytes() for key,path in paths.items()}
    hashes = {key:hashlib.sha256(value).hexdigest() for key,value in raw.items()}
    _path_sha(hashes,'policy-binding.json',expected_contract['binding_sha256'])
    binding = json.loads(raw['policy-binding.json'])
    report = json.loads(raw['report.json'])
    _path_sha(hashes, 'witness.npz', binding.get('witness_sha256'))
    _, _, count = _witness_arrays(BytesIO(raw['witness.npz']), binding.get('source_plant_sha256'))
    _policy(hashes,binding,report,expected_contract,margin,rear_slip_limit,count=count)
    _pin_gate(repo,binding)
    return binding['source_plant_sha256']


def seal_spatial_parent(*,repo,witness,map_path,report,output,margin,rear_slip_limit=None):
    """Explicit trusted bootstrap only. This is intentionally never called by the runner."""
    from tempfile import TemporaryDirectory
    import os

    repo, output = _initialize_paths(repo, output)
    if output.exists() or output.is_symlink():
        raise FileExistsError('will not overwrite a parent policy binding')
    origin = {'witness.npz':Path(witness), 'track.pgm':Path(map_path), 'report.json':Path(report),
              'track.yaml':Path(map_path).with_suffix('.yaml')}
    digest, recursive = _source_keys(repo)
    gateset = BASE_GATE_FILES | EXTRA_GATE_FILES | {
        f'build_task/command_ocp/command_ocp_{digest[:20]}.so',
        f'build_task/source_witness/lib_apex_source_{recursive[:16]}.so',
    }
    # The explicit bootstrap requires the ordinary validation command was
    # already run on this trusted checkout so it has both source cache files.
    gates = {name:_sha(repo/name) for name in sorted(gateset)}
    with TemporaryDirectory(prefix='.spatial-bind-',dir=output.parent) as temp:
        temp = Path(temp)
        for name,path in origin.items():
            (temp/name).write_bytes(path.read_bytes())
        hashes = {name:_sha(temp/name) for name in origin}
        previous = _json(temp/'report.json')
        _, _, count = _witness_arrays(temp/'witness.npz',digest)
        _require_report_duration(previous, count)
        binding = dict(
            schema=BINDING_SCHEMA,witness_sha256=hashes['witness.npz'],
            report_sha256=hashes['report.json'],map_sha256=hashes['track.pgm'],
            yaml_sha256=hashes['track.yaml'],source_plant_sha256=digest, required_margin_m=margin,
            rear_slip_limit=rear_slip_limit,gate_file_sha256=gates,
        )
        if (previous.get('status') != 'source_witness_passed'
                or previous.get('source_plant_sha256') != digest
                or previous.get('map_sha256') != hashes['track.pgm']
                or previous.get('required_margin_m') != margin
                or 'rear_slip_limit' not in previous or previous['rear_slip_limit'] != rear_slip_limit
                or not math.isfinite(margin) or margin < .05
                or (rear_slip_limit is not None and (not math.isfinite(rear_slip_limit) or rear_slip_limit <= 0))):
            raise ValueError('report and gate must describe the same passing command parent and policy')
        _pin_gate(repo,binding)
        _module_origins(repo)
        from command_ocp import certify_witness
        _module_origins(repo)
        fresh = certify_witness(repo,temp/'witness.npz',temp/'track.pgm',temp/'recertification',
                                margin=margin,rear_slip_limit=rear_slip_limit)
        _require_report_duration(fresh, count)
        if (fresh.get('status') != 'source_witness_passed'
                or not math.isfinite(float(fresh['rollout']['minimum_1ms_footprint_slack_m']))
                or fresh['rollout']['minimum_1ms_footprint_slack_m'] < 0):
            raise ValueError('candidate failed fresh independent source replay')
        # Official replay exports the same arrays in a newly decorated archive,
        # so a canonical report can reference the pre-export input or exact exports.
        keys=('sha256','source_witness_sha256')
        if previous.get('original_witness_sha256')!=hashes['witness.npz']:
            a,b=previous.get('reference_export') or {}, fresh.get('reference_export') or {}
            if not all(isinstance(a.get(k),str) and HEXDIGEST.fullmatch(a[k]) and a[k]==b.get(k) for k in keys):
                raise ValueError('supplied report does not name this witness or its exact source exports')
        if gates != _pin_gate(repo,binding) or {n:_sha(p) for n,p in origin.items()} != hashes:
            raise ValueError('input or gate changed while explicitly sealing spatial parent')
        confirmed = temp/'binding.json'
        _atomic(confirmed,binding)
        os.link(confirmed,output)  # Atomic no-overwrite publication to this requested local path.
        fd = os.open(output.parent,os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return _sha(output)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='command',required=True)
    seal = command.add_parser('seal',help='explicitly create a new offline v2 parent pin')
    seal.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[1])
    seal.add_argument('--witness',type=Path,required=True)
    seal.add_argument('--map',type=Path,required=True)
    seal.add_argument('--report',type=Path,required=True)
    seal.add_argument('--output',type=Path,required=True)
    seal.add_argument('--margin',type=float,required=True)
    seal.add_argument('--rear-slip-limit',type=float)
    a = parser.parse_args()
    digest = seal_spatial_parent(repo=a.repo_root,witness=a.witness,map_path=a.map,report=a.report,
                                 output=a.output,margin=a.margin,rear_slip_limit=a.rear_slip_limit)
    print(json.dumps(dict(binding=str(a.output.resolve()),binding_sha256=digest)))


if __name__ == '__main__':
    main()
