"""Opt-in bounded Practice-only campaign; never promotes runtime artifacts."""
from __future__ import annotations

import argparse
import fcntl
import json
import hashlib
import math
import os
import stat
from pathlib import Path
import tempfile

import numpy as np

from autonomous_search import witness_shape
from command_campaign import file_hash, unused_directory
from command_ocp import certify_witness, solve_witness
from spatial_producer import preflight_spatial_parent, seal_spatial_parent
from spatial_producer_portfolio import read_spatial_portfolio_receipt, run_spatial_portfolio

SCHEMA = 'sdu-practice-spatial-chain/v1'
SCOUTS = ((1, 'drop'), (2, 'dense'), (1, 'dense'), (4, 'dense'), (2, 'settled'))
PORTFOLIO = dict(attempts=4, cpu_seconds=65., wall_seconds=85.)
CLEARANCE_GAIN = .00025
MAX_TURNS, NO_GAIN_LIMIT = 6, 4


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'not an exact local campaign file: {path.name}')
    return json.loads(path.read_text())


def commit(path, data):
    """Atomic, durable, no-overwrite publication; orphan temporary files are harmless."""
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent) as tmp:
        json.dump(data, tmp, sort_keys=True, allow_nan=False)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def exact_arrays(a, b):
    with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
        for key in ('state', 'controls'):
            x, y = left[key], right[key]
            if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
                raise ValueError('independent source replay changed the exact held archive')


def next_turn(history, parent, minimum):
    if len(history) >= MAX_TURNS or parent['count'] <= minimum:
        return None
    if len(history) >= NO_GAIN_LIMIT and not any(e['accepted'] for e in history[-NO_GAIN_LIMIT:]):
        return None
    seen = {e['turn']['depth'] for e in history if e['turn']['kind'] == 'shorter'
            and e['parent_count'] == parent['count']}
    scout = next((dict(kind='shorter', depth=i, count=parent['count'] - delta, method=method)
                  for i, (delta, method) in enumerate(SCOUTS)
                  if i not in seen and parent['count'] - delta >= minimum), None)
    tried_portfolio = any(e['turn']['kind'] == 'portfolio' and e['parent_sha256'] == parent['sha256']
                          for e in history)
    portfolio = None if tried_portfolio else dict(kind='portfolio', count=parent['count'])
    # Never run two portfolios back-to-back while a shorter slot remains.
    if not history or history[-1]['turn']['kind'] == 'portfolio':
        return scout or portfolio
    return portfolio or scout


def run_chain(*, repo, witness, binding, binding_sha256, output, minimum,
              margin=.05, rear_slip_limit=None, resume=False, jobs_per_run=2,
              cancel_requested=None, preflight=preflight_spatial_parent,
              certify=certify_witness, seal=seal_spatial_parent, solve=solve_witness,
              portfolio=run_spatial_portfolio, read_portfolio=read_spatial_portfolio_receipt):
    original_output = Path(output)
    if original_output.is_symlink():
        raise ValueError('campaign workspace must not be a symlink')
    repo, witness, binding, output = (Path(p).resolve() for p in (repo, witness, binding, output))
    if repo.is_relative_to(output) or output.is_relative_to(repo):
        raise ValueError('campaign workspace must be separate from the trusted checkout')
    map_path = repo/'f1tenth_planning/maps/practice.pgm'
    yaml = map_path.with_suffix('.yaml')
    caps = dict(margin=margin, rear_slip_limit=rear_slip_limit)
    count, winding = witness_shape(witness)
    if type(minimum) is not int or not 30 <= minimum <= count <= 512:
        raise ValueError('invalid Practice packet limits')
    if type(jobs_per_run) is not int or not 1 <= jobs_per_run <= MAX_TURNS:
        raise ValueError('invalid campaign job budget')
    root_report = witness.with_name('report.json')
    expected = dict(binding=binding, binding_sha256=binding_sha256, policy_report=root_report)
    source = preflight(repo=repo, witness=witness, map_path=map_path, expected_contract=expected, **caps)
    anchor = read(binding)
    # Strictly equal, not merely a non-weaker override. Require the modern
    # externally pinned full source/native gate for any unattended handoff.
    from spatial_producer import EXTRA_GATE_FILES
    gates = anchor.get('gate_file_sha256') or {}
    if (anchor.get('required_margin_m') != margin or anchor.get('rear_slip_limit') != rear_slip_limit
            or not EXTRA_GATE_FILES <= gates.keys()):
        raise ValueError('Practice chain needs the full current gate and exactly the sealed policy')
    code = tuple(Path(__file__).with_name(name) for name in (
        'spatial_chain.py', 'spatial_producer.py', 'spatial_producer_geometry.py',
        'spatial_producer_projection.py', 'spatial_producer_portfolio.py'))
    campaign = dict(schema=SCHEMA, anchor=binding_sha256, witness=file_hash(witness),
                    code={p.name:file_hash(p) for p in code},
                    report=file_hash(root_report), map=file_hash(map_path), yaml=file_hash(yaml),
                    count=count, winding=winding, source=source, minimum=minimum, **caps,
                    portfolio=PORTFOLIO, minimum_gain=CLEARANCE_GAIN, max_turns=MAX_TURNS,
                    no_gain_limit=NO_GAIN_LIMIT, scouts=[list(v) for v in SCOUTS])
    if output.exists() and not resume:
        raise FileExistsError('campaign already exists; explicitly resume it')
    if resume and not output.is_dir():
        raise FileNotFoundError('missing campaign; will not bootstrap during resume')
    output.mkdir(parents=True, exist_ok=True)

    def stop():
        if cancel_requested is not None and cancel_requested():
            raise KeyboardInterrupt('Practice campaign cancelled')

    def check_root():
        if (preflight(repo=repo, witness=witness, map_path=map_path, expected_contract=expected, **caps) != source
                or file_hash(yaml) != campaign['yaml'] or file_hash(map_path) != campaign['map']
                or file_hash(root_report) != campaign['report'] or file_hash(witness) != campaign['witness']
                or {p.name:file_hash(p) for p in code} != campaign['code']):
            raise ValueError('external anchor or sealed campaign gate changed')

    def check(proposed, target, folder):
        stop()
        check_root()
        if witness_shape(proposed) != (target, winding):
            raise ValueError('proposed archive changed count or winding')
        sha = file_hash(proposed)
        certify(repo, proposed, map_path, folder, **caps)
        stop()
        check_root()
        report = read(folder/'report.json')
        if (report.get('original_witness_sha256') != sha or file_hash(proposed) != sha
                or report.get('source_plant_sha256') != source
                or report.get('map_sha256') != campaign['map']
                or report.get('required_margin_m') != margin
                or report.get('rear_slip_limit') != rear_slip_limit
                or report.get('trial_lap_s') != .025*target):
            raise ValueError('independent replay does not match the exact candidate and policy')
        if report['status'] == 'no_validated_witness':
            return None
        slack = report['rollout']['minimum_1ms_footprint_slack_m']
        if report['status'] != 'source_witness_passed' or not math.isfinite(slack) or slack < 0:
            raise ValueError('invalid passing independent replay')
        export = folder/'witness.npz'
        exact_arrays(proposed, export)
        if witness_shape(export) != (target, winding):
            raise ValueError('independent review exported the wrong count or winding')
        return dict(path=str(export), sha256=file_hash(export), report=str(folder/'report.json'),
                    report_sha256=file_hash(folder/'report.json'), count=target, slack=slack)

    def check_local(parent):
        for name, sha in (('path','sha256'), ('report','report_sha256'), ('binding','binding_sha256')):
            local = Path(parent[name])
            if local.is_symlink() or not local.resolve().is_relative_to(output) or file_hash(local) != parent[sha]:
                raise ValueError('committed Practice parent artifact changed')

    def child_contract(parent):
        check_local(parent)
        pin = dict(binding=Path(parent['binding']), binding_sha256=parent['binding_sha256'],
                   policy_report=Path(parent['report']))
        child_binding = read(pin['binding'])
        if (child_binding.get('gate_file_sha256') != gates
                or child_binding.get('required_margin_m') != margin
                or 'rear_slip_limit' not in child_binding or child_binding['rear_slip_limit'] != rear_slip_limit
                or preflight(repo=repo, witness=Path(parent['path']), map_path=map_path,
                          expected_contract=pin, **caps) != source):
            raise ValueError('derived parent differs from original native gate')
        return pin

    def handoff(record, attempt):
        stop()
        check_root()
        path = attempt/'derived-parent.json'
        sha = seal(repo=repo, witness=Path(record['path']), report=Path(record['report']),
                   map_path=map_path, output=path, **caps)
        result = dict(record, binding=str(path), binding_sha256=sha)
        child_contract(result)
        stop()
        return result

    # Creating the directory is the only pre-lock change. No producer runs
    # and no derived parent is written before the original pin is verified.
    fd = os.open(output/'.lock', os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, 'w') as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError('campaign lock is not a regular file')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output/'campaign.json'
        if resume:
            if read(manifest) != campaign:
                raise ValueError('campaign manifest differs from externally anchored contract')
        else:
            if any(p.name != '.lock' for p in output.iterdir()):
                raise ValueError('unrecognized existing campaign contents')
            commit(manifest, campaign)
        audit_dir = unused_directory(output/'recheck')
        root = check(witness, count, audit_dir)
        if root is None:
            raise ValueError('externally pinned starting witness failed fresh independent replay')
        parent = dict(root, path=str(witness), sha256=campaign['witness'], report=str(root_report),
                      report_sha256=campaign['report'])
        is_root = True
        history, head = [], digest(campaign)
        # Reconstruct the path from the external anchor. Replay every promoted
        # exact archive again on resume; a journal hash alone is not authority.
        for index in range(MAX_TURNS):
            edge = output/f'turn-{index:02d}.json'
            if not edge.exists() and not edge.is_symlink():
                if any(output.glob('turn-*.json')) and any(
                        p.name not in {f'turn-{i:02d}.json' for i in range(index)} for p in output.glob('turn-*.json')):
                    raise ValueError('campaign journal has a gap')
                break
            event = read(edge)
            planned = next_turn(history, parent, minimum)
            if (planned is None or event['prior'] != head or event['turn'] != planned
                    or event['parent_sha256'] != parent['sha256'] or event['parent_count'] != parent['count']):
                raise ValueError('campaign journal is not the deterministic anchored sequence')
            stage = Path(event['stage'])
            if (stage.resolve() != stage or stage.parent.parent != output
                    or stage.parent.name not in {f'attempt-{index:02d}', f'attempt-{index:02d}_001'}
                    or stage.name != 'proposal'):
                raise ValueError('journal stage is outside the committed Practice attempt')
            proposed_sha = event['proposed_sha256']
            if planned['kind'] == 'portfolio':
                marker = stage/'portfolio.json'
                if (marker.is_symlink() or event['receipt_sha256'] is None
                        or file_hash(marker) != event['receipt_sha256']):
                    raise ValueError('committed Practice portfolio receipt changed')
                receipt = read_portfolio(repo=repo, witness=Path(parent['path']), map_path=map_path,
                    output=stage, expected_contract=expected if is_root else child_contract(parent),
                    **caps, **PORTFOLIO)
                row = receipt['candidate']
                proposed = Path(row['witness']) if row else None
                if (row['artifact_sha256'] if row else None) != proposed_sha:
                    raise ValueError('journal changed the exact selected portfolio witness')
            else:
                proposed = stage/'witness.npz'
            if (proposed is not None and (proposed.is_symlink()
                    or not proposed.resolve().is_relative_to(stage) or file_hash(proposed) != proposed_sha)
                    or proposed is None and proposed_sha is not None):
                raise ValueError('journal candidate archive changed')
            outer_report = stage.parent/'outer-replay/report.json'
            fresh = None
            if proposed is not None:
                if (outer_report.resolve() != outer_report
                        or file_hash(outer_report) != event['outer_report_sha256']):
                    raise ValueError('committed independent replay report changed')
                outer = read(outer_report)
                if outer.get('original_witness_sha256') != proposed_sha:
                    raise ValueError('committed certificate does not name the exact selected witness')
                fresh_dir = unused_directory(output/'recheck')
                fresh = check(proposed, planned['count'], fresh_dir)
                if read(fresh_dir/'report.json')['status'] != outer['status']:
                    raise ValueError('committed independent replay status does not reproduce')
            elif event['outer_report_sha256'] is not None:
                raise ValueError('a no-proposal portfolio turn cannot have replay evidence')
            qualifies = fresh is not None and better(fresh, parent)
            child = event['accepted']
            if (child is not None) != qualifies or (
                    child is None and event['promoted_sha256'] is not None):
                raise ValueError('committed promotion decision does not reproduce')
            if child is not None:
                if (type(child['count']) is not int or planned['count'] != child['count']
                        or event['promoted_sha256'] != child['sha256']):
                    raise ValueError('committed promotion differs from the planned candidate')
                if (Path(child['path']) != outer_report.with_name('witness.npz')
                        or Path(child['report']) != outer_report
                        or Path(child['binding']) != stage.parent/'derived-parent.json'):
                    raise ValueError('committed child does not belong to its own attempt')
                child_contract(child)
                exact_arrays(proposed, Path(child['path']))
                if fresh['slack'] != child['slack']:
                    raise ValueError('committed Practice promotion failed independent recheck')
                parent, is_root = child, False
            history.append(event)
            head = digest(event)

        for _ in range(jobs_per_run):
            stop()
            turn = next_turn(history, parent, minimum)
            if turn is None:
                break
            check_root()
            entry = output/f'attempt-{len(history):02d}'
            # An incomplete attempt is diagnostic only. At most one restart
            # per committed turn; an interrupted run cannot reset the budget.
            if (output/f'{entry.name}_001').exists():
                raise ValueError('interrupted Practice turn already reached its attempt limit')
            attempt = unused_directory(entry)
            attempt.mkdir()
            stage = attempt/'proposal'
            seed = Path(parent['path'])
            receipt_sha = None
            if turn['kind'] == 'shorter':
                solve(repo=repo, checkpoint=None, mesh=None, audit=None, map_path=map_path,
                      output=stage, count=turn['count'], command_seed=seed, workers=1,
                      iterations=12, cpu_seconds=8.,
                      shorten_packet=turn['method']=='drop', recondition_seed=turn['method']=='settled',
                      cancel_requested=cancel_requested, **caps)
                proposed = stage/'witness.npz'
            else:
                args = dict(repo=repo, witness=seed, map_path=map_path, output=stage,
                            expected_contract=expected if is_root else child_contract(parent),
                            **caps, **PORTFOLIO)
                portfolio(cancel_requested=cancel_requested, **args)
                marker = stage/'portfolio.json'
                if marker.is_symlink():
                    raise ValueError('portfolio terminal receipt must not be a symlink')
                receipt_sha = file_hash(marker)
                receipt = read_portfolio(**args)
                proposed = Path(receipt['candidate']['witness']) if receipt['candidate'] else None
            proposed_sha = None
            if proposed is not None:
                if proposed.is_symlink() or not proposed.resolve().is_relative_to(stage):
                    raise ValueError('proposal is outside its own attempt')
                proposed_sha = file_hash(proposed)
                if turn['kind']=='portfolio' and proposed_sha != receipt['candidate']['artifact_sha256']:
                    raise ValueError('portfolio proposal hash mismatch')
                record = check(proposed, turn['count'], attempt/'outer-replay')
            else:
                record = None
            if receipt_sha is not None and (file_hash(marker) != receipt_sha or read_portfolio(**args) != receipt):
                raise ValueError('portfolio terminal receipt changed during independent replay')
            accepted = handoff(record, attempt) if record is not None and better(record, parent) else None
            stop()
            event = dict(prior=head, turn=turn, parent_sha256=parent['sha256'], parent_count=parent['count'],
                         stage=str(stage), proposed_sha256=proposed_sha,
                         outer_report_sha256=file_hash(attempt/'outer-replay/report.json')
                         if proposed is not None else None,
                         promoted_sha256=accepted['sha256'] if accepted else None,
                         receipt_sha256=receipt_sha, accepted=accepted)
            commit(output/f'turn-{len(history):02d}.json', event)
            history.append(event)
            head = digest(event)
            if accepted:
                parent, is_root = accepted, False
        return dict(head=head, turns=len(history), best=parent, source_only=True, runtime_promoted=False,
                    status='stopped' if next_turn(history, parent, minimum) is None else 'yielded')


def better(child, parent):
    return child['count'] < parent['count'] or (
        child['count'] == parent['count'] and child['slack'] - parent['slack'] >= CLEARANCE_GAIN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('witness','binding','output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--binding-sha256', required=True)
    parser.add_argument('--minimum', required=True, type=int)
    parser.add_argument('--margin', type=float, default=.05)
    parser.add_argument('--rear-slip-limit', type=float)
    parser.add_argument('--jobs-per-run', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    try:
        print(json.dumps(run_chain(**vars(parser.parse_args())), indent=2))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
