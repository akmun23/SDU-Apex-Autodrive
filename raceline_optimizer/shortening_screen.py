"""Research-only Practice contraction screen using unchanged independent source replay."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile

import numpy as np

from command_campaign import file_hash, unused_directory
from command_ocp import (STATE_SCALES, certify_witness, mapped_transition, production_command_map,
                         save_command_checkpoint, validate_margin, validate_rear_slip_limit)
from spatial_producer import (EXTRA_GATE_FILES, preflight_spatial_parent, _module_origins,
                              _require_exact_baseline_arrays)

SCHEMA = 'sdu-practice-shortening-screen/v1'
PARENT_COUNT, HOLD_TICKS, MAX_PARENTS = 192, 25, 4
HOLD_DT, TICK_DT = .025, .001
STATION_SPACING, SECTORS = .12, 4
LOCAL_LIMIT, RECURSIVE_XY_LIMIT = 1.e-5, .05


def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def array_hash(values):
    return hashlib.sha256(values.dtype.str.encode() + repr(values.shape).encode()
                          + values.tobytes(order='C')).hexdigest()


def exact_file(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'not an exact local evidence file: {path.name}')
    return path


def read(path):
    return json.loads(exact_file(path).read_text())


def commit(path, data):
    """Atomic no-overwrite publication; uncommitted attempt directories are not evidence."""
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent) as tmp:
        json.dump(data, tmp, sort_keys=True, allow_nan=False, indent=2)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def witness_arrays(path, count, source):
    with np.load(exact_file(path), allow_pickle=False) as data:
        x, u = data['state'], data['controls']
        if (str(data['schema'].item()) != 'production-command-ocp/v1'
                or str(data['source_sha256'].item()) != source
                or float(data['dt_s']) != HOLD_DT or float(data['lap_time_s']) != count * HOLD_DT
                or x.shape != (21, count+1) or u.shape != (2, count)
                or not np.isfinite(x).all() or not np.isfinite(u).all()
                or abs(round((x[2,-1] - x[2,0]) / (2 * math.pi))) != 1):
            raise ValueError(f'archive is not an exact {count}-hold Practice source witness')
    return x, u


def trace_states(path, x, u):
    with np.load(exact_file(path), allow_pickle=False) as data:
        states = data['state']
        if (states.shape != (21, HOLD_TICKS*u.shape[1]+1) or not np.isfinite(states).all()
                or float(data['dt_s']) != TICK_DT or float(data['command_dt_s']) != HOLD_DT
                or array_hash(data['commands']) != array_hash(u)
                or array_hash(states[:,0]) != array_hash(x[:,0])):
            raise ValueError('dense no-reset trace disagrees with exact shooting start or held commands')
        return states


def station_representatives(station, gaps):
    """Legacy minimum local bridge, then deterministic separated physical sectors."""
    station, gaps = np.asarray(station), np.asarray(gaps)
    if (station.ndim != 1 or station.shape != gaps.shape or len(station) < 2
            or not np.isfinite(station).all() or not np.isfinite(gaps).all()
            or np.any(np.diff(station) <= 0.) or station[0] != 0. or station[-1] >= 1.):
        raise ValueError('invalid physical station or local defect input')
    selected = [int(np.argmin(gaps))]
    for sector in range(SECTORS):
        candidates = [i for i in range(len(station)) if sector/SECTORS <= station[i] < (sector+1)/SECTORS
                      and all(min(abs(station[i]-station[j]),1.-abs(station[i]-station[j]))
                              >= STATION_SPACING for j in selected)]
        if candidates:
            selected.append(min(candidates,key=lambda i:(gaps[i],i)))
    return selected


def make_plan(x,u,dense,local_bridges,parent_sha,policy_sha,source,map_sha):
    stations = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(dense[:2],axis=1),axis=0))]
    if not np.isfinite(stations[-1]) or stations[-1] <= 0.:
        raise ValueError('starting archive has degenerate measured progress')
    starts = stations[::HOLD_TICKS][:-2]
    selected = station_representatives(starts/stations[-1], local_bridges)
    for i,k in enumerate(selected):
        states, controls = np.delete(x,k+1,axis=1), np.delete(u,k,axis=1)
        payload = dict(state=array_hash(states),holds=array_hash(controls),source=source,map=map_sha,
                       policy=policy_sha,count=controls.shape[1],hold_tick_count=HOLD_TICKS)
        plan = dict(parent_sha256=parent_sha,policy_sha256=policy_sha,payload=payload,
                    payload_sha256=object_hash(payload),removed_packet=k,
                    station_m=float(starts[k]),station_fraction=float(starts[k]/stations[-1]),
                    phase_xy_m=x[:2,k].tolist(),local_bridge_defect=float(local_bridges[k]),
                    legacy_local_minimum=(i==0))
        yield plan, states, controls


def verify_report(report,x,u,raw,folder,policy):
    roll = report['rollout']
    if (file_hash(exact_file(raw)) != report['original_witness_sha256']
            or report['source_plant_sha256'] != policy['source']
            or report['map_sha256'] != policy['map']
            or report['required_margin_m'] != policy['margin']
            or report['rear_slip_limit'] != policy['rear_slip_limit']
            or report['trial_lap_s'] != u.shape[1]*HOLD_DT
            or report['status'] not in ('source_witness_passed','no_validated_witness')
            or roll['recursive_start_only'] is not True or type(roll['reset_count']) is not int
            or roll['reset_count'] != 0 or roll['source_trace'] != str(folder/'source_trace.npz')):
        raise ValueError('independent source replay changed policy, exact input or no-reset contract')
    _require_exact_baseline_arrays(raw,exact_file(folder/'witness.npz'))
    return trace_states(folder/'source_trace.npz',x,u)


def comparable_report(report, folder):
    # Only location fields emitted by the current official certifier may be
    # mapped. Never discard metric values, status, thresholds or other fields.
    comparable=dict(report,rollout=dict(report['rollout']))
    trace=str(folder/'source_trace.npz')
    if comparable['rollout']['source_trace']!=trace:
        raise ValueError('replay report names a different dense trace')
    comparable['rollout']['source_trace']='source_trace.npz'
    if 'reference_export' in comparable:
        export=dict(comparable['reference_export'])
        names=dict(path='source_command_raceline.csv',source_trace='source_trace.npz',
                   source_witness_csv='source_command_raceline_with_witness.csv')
        for key,name in names.items():
            if export[key]!=str(folder/name):
                raise ValueError('replay report names a different source export')
            export[key]=name
        for key,h in (('path','sha256'),('source_witness_csv','source_witness_sha256')):
            if file_hash(exact_file(folder/export[key]))!=export[h]:
                raise ValueError('archived source export differs from independent hash')
        comparable['reference_export']=export
    return comparable


def diagnostics(report,x,dense):
    roll = report['rollout']
    deviations = np.linalg.norm(dense[:2,::HOLD_TICKS]-x[:2],axis=0)
    wall = roll['minimum_1ms_footprint_slack_m']
    rows = roll['violating_source_samples']
    count = x.shape[1]-1
    # The unchanged source checker emits EVERY failing dense tick, not only
    # one worst tick per packet. Area below its numerical gate uses all rows.
    seen = set()
    for r in rows:
        k,t,s = r['interval'],r['tick'],r['slack_m']
        if (type(k) is not int or type(t) is not int or not 0 <= k < count or not 1 <= t <= HOLD_TICKS
                or not math.isfinite(s) or s >= 0. or (k,t) in seen):
            raise ValueError('invalid dense violation report')
        seen.add((k,t))
    if (rows and min(r['slack_m'] for r in rows) != wall
            or roll['source_tick_perimeter_validated'] is not (not rows)):
        raise ValueError('independent wall result disagrees with its literal dense sample list')
    metrics = dict(source_status=report['status'], local_defect=report['max_local_dynamic_defect'],
                   periodic_defect=report['max_periodicity_defect'], dense_recursive_xy_max_m=float(max(deviations)),
                   dense_recursive_xy_terminal_m=float(deviations[-1]),
                   dense_seam_xy_m=float(np.linalg.norm(dense[:2,-1]-dense[:2,0])),
                   source_map_recursive_xy_max_m=roll['full_lap_xy_max_m'],
                   minimum_wall_slack_m=wall, wall_violation_area_m_s=TICK_DT*math.fsum(-r['slack_m'] for r in rows),
                   wall_violating_ticks=len(rows), source_wall_pass=not rows,
                   source_slip_pass=report['rear_slip_limit'] is None
                   or roll.get('source_tick_rear_slip_validated') is True)
    if not all(math.isfinite(v) for v in metrics.values() if not isinstance(v,str)):
        raise ValueError('nonfinite source evidence cannot be ranked')
    xy = max(metrics['dense_recursive_xy_max_m'], metrics['source_map_recursive_xy_max_m'])
    metrics['closure_within_screen_limits'] = (xy <= RECURSIVE_XY_LIMIT
            and max(metrics['local_defect'],metrics['periodic_defect']) <= LOCAL_LIMIT)
    return metrics


def rank(records):
    """Deterministic Pareto fronts followed by true excursion-first ordering."""
    def measure(r):
        m = r['exact_replay']
        band = (0 if m['source_status']=='source_witness_passed' else
                1 if m['closure_within_screen_limits'] and m['source_slip_pass'] else
                2 if m['source_wall_pass'] and m['source_slip_pass'] else 3)
        return band, (max(m['dense_recursive_xy_max_m'],m['source_map_recursive_xy_max_m']),
            m['dense_seam_xy_m'], -m['minimum_wall_slack_m'], m['wall_violation_area_m_s'],
            max(m['local_defect'],m['periodic_defect']))
    def dominates(a, b):
        return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
    categories=('source-replay-pass','closure-safe-wall-limited','wall-safe-not-closed',
                'other-replayed-failure')
    remaining=[(r,*measure(r)) for r in records]
    ordered=[]
    for tier in range(len(categories)):
        group=[(r,m) for r,b,m in remaining if b==tier]
        front=0
        while group:
            front+=1
            nondominated=[(r,a) for r,a in group if not any(dominates(b,a) for _,b in group)]
            for r,metric in sorted(nondominated,key=lambda row:(row[1],row[0]['plan']['payload_sha256'])):
                ordered.append(dict(payload_sha256=r['plan']['payload_sha256'],category=categories[tier],
                                    pareto_front=front,record=r['index']))
            ids={r['plan']['payload_sha256'] for r,_ in nondominated}
            group=[(r,m) for r,m in group if r['plan']['payload_sha256'] not in ids]
    return ordered


def screen(*, repo_root, output, parent, margin=.05, rear_slip_limit=None, resume=False, records_per_run=None):
    repo = Path(repo_root).resolve(strict=True)
    if repo != Path(__file__).resolve().parents[1]:
        raise ValueError('use shortening_screen from the exact selected checkout')
    base = Path(output).absolute()
    if base.resolve()!=base or base.is_relative_to(repo) or repo.is_relative_to(base):
        raise ValueError('screen output must be outside the trusted checkout and not a symlink')
    if not 1 <= len(parent) <= MAX_PARENTS:
        raise ValueError('supply one to four independently sealed Practice parent archives')
    if records_per_run is not None and (type(records_per_run) is not int or records_per_run<1):
        raise ValueError('records-per-run must be a positive count')
    margin, rear_slip_limit = validate_margin(margin), validate_rear_slip_limit(rear_slip_limit)
    pgm = exact_file(repo/'f1tenth_planning/maps/practice.pgm')
    yaml = exact_file(pgm.with_suffix('.yaml'))
    code = ['shortening_screen.py','command_campaign.py','spatial_producer.py']
    code_paths = [exact_file(repo/'raceline_optimizer'/p) for p in code]
    policy = dict(map=file_hash(pgm),yaml=file_hash(yaml),margin=margin,rear_slip_limit=rear_slip_limit)
    code_hashes = {p.name:file_hash(p) for p in code_paths}

    def preflight():
        gate = None
        for w,b,h in parent:
            w,b = exact_file(Path(w).absolute()), exact_file(Path(b).absolute())
            report = exact_file(w.with_name('report.json'))
            expected=dict(binding=b,binding_sha256=h,policy_report=report)
            src=preflight_spatial_parent(repo=repo,witness=w,map_path=pgm,expected_contract=expected,
                                         margin=margin,rear_slip_limit=rear_slip_limit)
            sealed=read(b)
            if (sealed.get('required_margin_m') != margin or sealed.get('rear_slip_limit') != rear_slip_limit
                    or not EXTRA_GATE_FILES <= sealed['gate_file_sha256'].keys()):
                raise ValueError('shortening screen requires a full current seal and exact same policy')
            candidate=(src,sealed['gate_file_sha256'])
            if gate is not None and gate!=candidate:
                raise ValueError('screen parents have different exact physics')
            gate=candidate
            record=dict(witness=str(w),report=str(report),binding=str(b),binding_sha256=h,
                        witness_sha256=file_hash(w),report_sha256=file_hash(report))
            yield record,gate
    starting=list(preflight())
    _module_origins(repo)
    roots=sorted((r for r,g in starting),key=lambda p:p['witness_sha256'])
    policy['source'], policy['gate']=starting[0][1]
    policy_sha=object_hash(policy)
    if len({r['witness_sha256'] for r in roots})!=len(roots):
        raise ValueError('duplicate exact parent archive')
    windings=set()
    for root in roots:
        x,_=witness_arrays(Path(root['witness']),PARENT_COUNT,policy['source'])
        windings.add(round((x[2,-1]-x[2,0])/(2*math.pi)))
    if len(windings)!=1:
        raise ValueError('screen parents have different travel directions')

    def recheck_inputs():
        if (list(preflight())!=starting or file_hash(pgm)!=policy['map'] or file_hash(yaml)!=policy['yaml']
                or {p.name:file_hash(p) for p in code_paths}!=code_hashes):
            raise ValueError('sealed source input or executing screen changed during replay')

    contract=dict(schema=SCHEMA,roots=roots,policy=policy,code=code_hashes,sectors=SECTORS,
                  station_spacing_fraction=STATION_SPACING,source_research_only=True,
                  local_screen_limit=LOCAL_LIMIT,recursive_xy_screen_limit_m=RECURSIVE_XY_LIMIT)

    if base.exists() and not resume:
        raise FileExistsError('explicitly --resume an existing screen')
    if resume and not base.is_dir():
        raise FileNotFoundError('missing screen to resume')
    base.mkdir(parents=True,exist_ok=True)
    fd=os.open(base/'.lock',os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW|os.O_NONBLOCK,0o600)
    with os.fdopen(fd,'w') as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError('screen lock is not a regular file')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=base/'campaign.json'
        if resume:
            if read(manifest)!=contract:
                raise ValueError('screen manifest differs from externally anchored contract')
        else:
            if any(p.name!='.lock' for p in base.iterdir()):
                raise ValueError('screen output is not empty')
            commit(manifest,contract)
        function,actual_digest=production_command_map(repo,repo/'build_task/command_ocp')
        if actual_digest!=policy['source']:
            raise ValueError('loaded command map disagrees with exact pinned source')
        work=[]
        for i,root in enumerate(roots):
            path=Path(root['witness'])
            x,u=witness_arrays(path,PARENT_COUNT,actual_digest)
            folder=unused_directory(base/f'parent-recheck-{i:02d}')
            recheck_inputs()
            certify_witness(repo,path,pgm,folder,margin=margin,rear_slip_limit=rear_slip_limit)
            report=read(folder/'report.json')
            dense=verify_report(report,x,u,path,folder,policy)
            if report['status']!='source_witness_passed':
                raise ValueError('sealed parent failed independent fresh source replay')
            predicted=np.asarray(mapped_transition(function,PARENT_COUNT-1,1)(np.vstack([x[:,:-2],u[:,1:]])))
            gaps=np.max(np.abs((predicted-x[:,2:])/STATE_SCALES[:,None]),axis=0)
            work.extend(make_plan(x,u,dense,gaps,root['witness_sha256'],policy_sha,actual_digest,policy['map']))
        recheck_inputs()
        plans=[p for p,x,u in work]
        if len({p['payload_sha256'] for p in plans})!=len(plans):
            raise ValueError('duplicate exact contraction payload (state, holds, model and policy)')
        plan_path=base/'plan.json'
        plan=dict(campaign_sha256=file_hash(manifest),plans=plans)
        if plan_path.exists() or plan_path.is_symlink():
            if read(plan_path)!=plan:
                raise ValueError('immutable screen plan changed')
        else:
            if list(base.glob('record-*.json')):
                raise ValueError('screen records exist without their immutable plan')
            commit(plan_path,plan)

        plan_sha=file_hash(plan_path)
        records, launched = [], 0
        existing={p.name for p in base.glob('record-*.json')}
        if existing!={f'record-{i:02d}.json' for i in range(len(existing))} or len(existing)>len(work):
            raise ValueError('screen records are not a contiguous exact plan prefix')
        summary=base/'summary.json'
        if len(existing)!=len(work) and (summary.exists() or summary.is_symlink()):
            raise ValueError('screen has a summary without a complete record prefix')
        for index,(item,x,u) in enumerate(work):
            journal=base/f'record-{index:02d}.json'
            previous=read(journal) if journal.name in existing else None
            if previous is None and records_per_run is not None and launched>=records_per_run:
                break
            if previous is None:
                attempt=unused_directory(base/f'candidate-{index:02d}')
                attempt.mkdir()
            else:
                name=previous['artifact_directory']
                if (not isinstance(name,str) or not (name==f'candidate-{index:02d}' or
                        (name.startswith(f'candidate-{index:02d}_') and
                         name.removeprefix(f'candidate-{index:02d}_').isdigit()))):
                    raise ValueError('screen record does not own its evidence directory')
                attempt=base/name
            raw=attempt/'witness.npz'
            folder=attempt/'replay'
            if previous is None:
                recheck_inputs()
                save_command_checkpoint(raw,x,u,actual_digest,item['local_bridge_defect'],0)
                certify_witness(repo,raw,pgm,folder,margin=margin,rear_slip_limit=rear_slip_limit)
                recheck_inputs()
                launched+=1
            x0,u0=witness_arrays(raw,PARENT_COUNT-1,actual_digest)
            if array_hash(x0)!=item['payload']['state'] or array_hash(u0)!=item['payload']['holds']:
                raise ValueError('corrupt prepared Practice state or command archive')
            report=read(folder/'report.json')
            dense=verify_report(report,x0,u0,raw,folder,policy)
            if previous is not None:
                # The local hash chain isn't external authorization. A coherent
                # rewrite of a trace or verdict must still fail actual physics.
                prior_trace_sha=file_hash(folder/'source_trace.npz')
                prior_report_sha=file_hash(folder/'report.json')
                prior_raw_sha=file_hash(raw)
                with tempfile.TemporaryDirectory(prefix='.independent-recheck-',dir=base) as temp:
                    fresh=Path(temp)/'replay'
                    recheck_inputs()
                    certify_witness(repo,raw,pgm,fresh,margin=margin,rear_slip_limit=rear_slip_limit)
                    recheck_inputs()
                    new=read(fresh/'report.json')
                    verify_report(new,x0,u0,raw,fresh,policy)
                    if (comparable_report(report,folder)!=comparable_report(new,fresh)
                            or file_hash(fresh/'source_trace.npz')!=prior_trace_sha
                            or file_hash(folder/'source_trace.npz')!=prior_trace_sha
                            or file_hash(folder/'report.json')!=prior_report_sha
                            or file_hash(raw)!=prior_raw_sha):
                        raise ValueError('stored shortening replay does not reproduce independently')
            record=dict(index=index,plan=item,plan_sha256=plan_sha,artifact_directory=attempt.name,
                        raw_sha256=file_hash(raw),trace_sha256=file_hash(folder/'source_trace.npz'),
                        report_sha256=file_hash(folder/'report.json'),
                        exact_replay=diagnostics(report,x0,dense),prior=(None if not records else object_hash(records[-1])))
            if previous is None:
                commit(journal,record)
            elif previous!=record:
                raise ValueError('changed screen replay evidence or prepared archive')
            records.append(record)
        recheck_inputs()
        final=dict(schema=SCHEMA,plan_sha256=plan_sha,records=len(records),planned=len(work),ordering=rank(records),
                   status='complete' if len(records)==len(work) else 'yielded',
                   research_only=True,optimizer_runs=0,promoted=False,global_optimum_proven=False)
        if final['status']=='complete':
            if summary.exists() or summary.is_symlink():
                if read(summary)!=final:
                    raise ValueError('completed screen summary changed')
            else:
                commit(summary,final)
        return final


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--parent',required=True,action='append',nargs=3,metavar=('WITNESS','BINDING','SHA256'))
    parser.add_argument('--margin',type=float,default=.05)
    parser.add_argument('--rear-slip-limit',type=float)
    parser.add_argument('--records-per-run',type=int)
    parser.add_argument('--resume',action='store_true')
    try:
        print(json.dumps(screen(**vars(parser.parse_args()))))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__=='__main__':
    raise SystemExit(main())
