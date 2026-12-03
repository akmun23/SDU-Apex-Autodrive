"""Explicit opt-in portfolio of same-duration, source-only spatial proposals.

It picks basins from actual parent footprint data on the supplied map. It cannot
change a command period, lower a verification gate or promote a line. The outer
caller still owns replay and adoption; research alternatives never become winners
solely because a selected corner looks better.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from spatial_producer import (
    HOLD_DT, SOURCE_DT, TICKS_PER_HOLD, SpatialProducerCancelled,
    _atomic, _initialize_paths, _inputs, _inside, _json, _module_origins, _pin_gate,
    _policy, _producer_files, _require_exact_baseline_arrays, _require_report_duration,
    _sha, _witness_arrays, preflight_spatial_parent, read_proposal_receipt,
    run_spatial_proposer,
)

SCHEMA = 'sdu-spatial-portfolio/v1'
PLAN_VERSION = 'wall-spans-v1'
MIN_GEOMETRY_DIVERSITY_M = .002
SECTOR_GAIN_M = .00025


def _ring_delta(values, center):
    return (values-center+.5)%1.-.5


def _exact_bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes(order='C')==b.tobytes(order='C')


def _trace_data(witness,count):
    folder=Path(witness).resolve(strict=True).parent
    trace=_inside(folder/'source_trace.npz',folder)
    if trace!=folder/'source_trace.npz':
        raise ValueError('portfolio trace must be the exact local sibling')
    with np.load(trace,allow_pickle=False) as dat, np.load(witness,allow_pickle=False) as pinned:
        states=dat['state']
        if (states.shape != (21,count*TICKS_PER_HOLD+1) or not np.isfinite(states).all()
                or float(dat['dt_s']) != SOURCE_DT or float(dat['command_dt_s']) != HOLD_DT
                or not _exact_bits(dat['commands'],pinned['controls'])
                or not _exact_bits(states[:,0],pinned['state'][:,0])):
            raise ValueError('portfolio dense source trace must match exact held controls and initial state')
    return states


def _run_bounded_branch(propose,kwargs):
    # A branch deadline is recoverable; a real keyboard interrupt must halt the
    # portfolio, even for direct callers with no cancellation callback.
    try:
        propose(**kwargs)
    except SpatialProducerCancelled:
        return False
    return True


def _parent_coordinates(states):
    xy=states[:2,:-1].T
    ds=np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)
    length=float(ds.sum())
    tangent=np.roll(xy,-1,axis=0)-np.roll(xy,1,axis=0)
    speed=np.linalg.norm(tangent,axis=1)
    if not math.isfinite(length) or length<=0 or np.any(speed<=1e-8):
        raise ValueError('ambiguous parent spatial stations')
    normal=np.c_[-tangent[:,1],tangent[:,0]] / speed[:,None]
    return xy, np.r_[0,np.cumsum(ds[:-1])]/length, normal


def choose_wall_spans(station, slack, plus_slack, minus_slack, *, max_spans=6):
    """Choose deterministic spatially separated contact spans and the signed wall gradient."""
    station,slack,plus_slack,minus_slack=map(lambda x:np.asarray(x,dtype=float),
                                          (station,slack,plus_slack,minus_slack))
    if (station.ndim != 1 or len(station)<30 or np.any(np.diff(station)<=0.)
            or station.min()<0. or station.max()>=1.
            or not all(x.shape==station.shape and np.isfinite(x).all()
                       for x in (station,slack,plus_slack,minus_slack))
            or not 1<=max_spans<=6):
        raise ValueError('invalid wall-span samples')
    chosen=[]
    floor=float(slack.min())
    for i in np.argsort(slack,kind='stable'):
        if slack[i]>floor+.014 and chosen:
            break
        q=float(station[i])
        if any(abs(_ring_delta(q,p['station_fraction']))<.10 for p in chosen):
            continue
        neighborhood=np.abs(_ring_delta(station,q))<=.030
        side=float(np.min(plus_slack[neighborhood])-np.min(minus_slack[neighborhood]))
        widths=np.abs(_ring_delta(station[slack<=slack[i]+.004],q))
        half=float(np.clip((widths[widths<=.045].max(initial=0.)+.028),.045,.075))
        chosen.append(dict(station_fraction=q,reference_source_index=int(i),support_fraction=half,
                           comparison_radius_fraction=.030,parent_minimum_m=float(slack[neighborhood].min()),
                           wallward_gradient_difference_m=side,away_sign=-1 if side<0. else 1))
        if len(chosen)>=max_spans:
            break
    return chosen


def diversify(spans, *, attempts, seed_material):
    """One neutral control, one multiwall pattern, then spatially separated variants."""
    if not 2<=attempts<=6 or not spans:
        raise ValueError('need wall spans and a bounded portfolio of 2–6')
    # Runtime never depends on manually chosen map turns, packet indexes or repeated same seed offsets.
    ordered=list(spans)
    def focus(span,amplitude):
        return (span['station_fraction'], span['support_fraction'], span['away_sign']*amplitude)
    configs=[('neutral',(),.08)]
    configs.append(('multiwall',tuple(focus(s,.055) for s in ordered[:4]),.08))
    for k in range(attempts-2):
        s=ordered[k%len(ordered)]
        inner=.075 if k<len(ordered) else -.050
        support=focus(s,inner)
        neighbors=[focus(x,.026) for x in ordered if x is not s][:2]
        configs.append((f'focused-{k}',(support,*neighbors),.11 if k%2==0 else .06))
    seeds=[int.from_bytes(hashlib.sha256(f'{seed_material}|{i}'.encode()).digest()[:4],'big')
           for i in range(len(configs))]
    return [dict(kind=kind,focus=anchors,scale=scale,seed=seed,basin=i%6)
            for i,((kind,anchors,scale),seed) in enumerate(zip(configs,seeds))]


def _diagnostics(candidate, parent_xy, parent_station, tree, spans, slack):
    xy=candidate[:2,:-1].T
    direct,station_index=tree.query(xy)
    reverse=cKDTree(xy).query(parent_xy)[0]
    values=[]
    for span in spans:
        matched=np.abs(_ring_delta(parent_station[station_index],span['station_fraction'])) <= span['comparison_radius_fraction']
        if not np.any(matched):
            raise ValueError('proposal does not cover a selected parent wall span')
        values.append(float(slack[matched].min()))
    return dict(parent_hausdorff_m=float(max(direct.max(),reverse.max())),sector_minimum_m=values)


def select_portfolio(records, *, baseline_lap_s, baseline_clearance_m, baseline_sectors):
    """Global comparison and separate nondominated sector tradeoffs."""
    viable=[r for r in records if r['certified'] and r['same_policy']
            and r['lap_s']==baseline_lap_s and math.isfinite(r['clearance_m']) and r['clearance_m']>=0.
            and len(r['sector_minimum_m'])==len(baseline_sectors)
            and all(math.isfinite(x) for x in r['sector_minimum_m'])]
    ranked=sorted(viable,key=lambda row:(row['lap_s'],-row['clearance_m'],row['artifact_sha256']))
    winner=next((x for x in ranked if x['clearance_m']>baseline_clearance_m),None)
    def dominates(a,b):
        aa=np.r_[a['clearance_m'],a['sector_minimum_m']]
        bb=np.r_[b['clearance_m'],b['sector_minimum_m']]
        return np.all(aa>=bb-1e-9) and np.any(aa>bb+1e-9)
    research=[]
    for r in ranked:
        if (r is winner or r['parent_hausdorff_m'] < MIN_GEOMETRY_DIVERSITY_M
                or not any(a>b+SECTOR_GAIN_M for a,b in zip(r['sector_minimum_m'],baseline_sectors))
                or any(dominates(o,r) for o in ranked if o is not r)):
            continue
        research.append(r)
    return winner,research


def run_spatial_portfolio(*, repo, witness, map_path, output, margin, rear_slip_limit=None,
                          expected_contract, attempts=4, cpu_seconds=65., wall_seconds=85.,
                          cancel_requested=None):
    """Explicit bounded producer API. Return a manifest, never promote on its behalf.

    Time limits are cooperative between native calls; the outer runner can use
    a process timeout if hard preemption is needed. The result is not resumable:
    it archives branch receipts, exact controls, solver/journal policy, and
    conservative diagnostic decisions for later review and independent replay.
    """
    repo,output=_initialize_paths(repo,output)
    if type(attempts) is not int or not 2<=attempts<=6:
        raise ValueError('spatial portfolio needs 2–6 planned basins')
    if not all(math.isfinite(x) and x>0 for x in (cpu_seconds,wall_seconds)):
        raise ValueError('spatial portfolio budgets must be finite and positive')
    wall0, cpu0=time.monotonic(), time.process_time()
    output.mkdir(parents=True,exist_ok=False)
    args=_inputs(witness,map_path,expected_contract)
    journal=output/'portfolio.json'
    result=dict(schema=SCHEMA,plan_version=PLAN_VERSION,stage='freezing-parent',candidate=None,research=[],
                attempts=[],policy=dict(margin=margin,rear_slip_limit=rear_slip_limit),
                limits=dict(attempts=attempts,wall_seconds=wall_seconds,cpu_seconds=cpu_seconds),
                unity_validated=False,runtime_promoted=False)
    def publish(stage,**fields):
        result.update(stage=stage,elapsed_wall_s=time.monotonic()-wall0,
                      elapsed_cpu_s=time.process_time()-cpu0,**fields)
        _atomic(journal,result)
    def budget_exhausted():
        return time.monotonic()-wall0 >= wall_seconds or time.process_time()-cpu0 >= cpu_seconds
    def stopped():
        return budget_exhausted() or (cancel_requested is not None and cancel_requested())
    def cancel():
        if cancel_requested is not None and cancel_requested():
            raise SpatialProducerCancelled('spatial portfolio cancelled')
    def require_room():
        cancel()
        if budget_exhausted():
            raise SpatialProducerCancelled('spatial portfolio budget exhausted')

    export_scope=None
    publish('freezing-parent')
    try:
        require_room()
        frozen=output/'inputs';frozen.mkdir(mode=0o700)
        for name,path in args.items():
            (frozen/name).write_bytes(path.read_bytes())
        hashes={name:_sha(frozen/name) for name in args}
        frozen_contract=dict(binding=frozen/'policy-binding.json',binding_sha256=expected_contract['binding_sha256'])
        working=dict(repo=repo,witness=frozen/'witness.npz',map_path=frozen/'track.pgm',
                     margin=margin,rear_slip_limit=rear_slip_limit,expected_contract=frozen_contract)
        digest=preflight_spatial_parent(**working)
        binding=_json(frozen/'policy-binding.json')
        _policy(hashes,binding,_json(frozen/'report.json'),frozen_contract,margin,rear_slip_limit,
                count=_witness_arrays(frozen/'witness.npz',digest)[2])
        gates=_pin_gate(repo,binding)
        fingerprints=dict(_producer_files(),**{'spatial_producer_portfolio.py':_sha(Path(__file__))})
        _,turn,count=_witness_arrays(frozen/'witness.npz',digest)
        _module_origins(repo)
        from command_ocp import certify_witness,_portfolio_reference_export_scope
        from map_track import MapGrid,_FOOTPRINT_UNSAMPLED_CORRECTION
        from rigid_pose_polish import footprint_points
        _module_origins(repo)
        export_scope=_portfolio_reference_export_scope()
        export_scope.__enter__()
        def replay(candidate,folder):
            _,direction,_=_witness_arrays(candidate,digest,expected_count=count)
            if direction!=turn:
                raise ValueError('portfolio proposal changed parent winding')
            original_sha=_sha(candidate)
            r=certify_witness(repo,candidate,working['map_path'],folder,margin=margin,rear_slip_limit=rear_slip_limit)
            if r.get('original_witness_sha256')!=original_sha or _sha(candidate)!=original_sha:
                raise ValueError('portfolio replay is not bound to the exact input archive')
            _require_exact_baseline_arrays(candidate,folder/'witness.npz')
            _require_report_duration(r,count)
            if (r['source_plant_sha256']!=digest or r['map_sha256']!=hashes['track.pgm']
                    or r['required_margin_m']!=margin or r['rear_slip_limit']!=rear_slip_limit):
                raise ValueError('portfolio replay changed the source policy')
            clearance=float(r['rollout']['minimum_1ms_footprint_slack_m'])
            accepted=r['status']=='source_witness_passed' and math.isfinite(clearance) and clearance>=0
            return r,clearance,accepted
        publish('certifying-parent',input_hashes=hashes,gate_files=gates,
                producer_files=fingerprints,hold_count=count,source_sha256=digest)
        base=output/'baseline'
        before,floor,passed=replay(working['witness'],base)
        if not passed:raise ValueError('pinned portfolio parent failed fresh replay')
        _require_exact_baseline_arrays(working['witness'],base/'witness.npz')
        source=_trace_data(base/'witness.npz',count)
        grid=MapGrid.load(working['map_path'])
        xy,station,normals=_parent_coordinates(source)
        tree=cKDTree(xy)
        def slack(states, offset=None):
            probes=footprint_points(states[:,:-1])
            if offset is not None:probes+=offset[:,None,:]
            return grid.distance(probes).min(axis=1)-_FOOTPRINT_UNSAMPLED_CORRECTION-margin
        parent=slack(source)
        spans=choose_wall_spans(station,parent,slack(source,.003*normals),slack(source,-.003*normals))
        base_sectors=[s['parent_minimum_m'] for s in spans]
        records=[];trajectories=[]
        # Hash exact held command inputs and map rather than path names or wall clock.
        seed=f"{hashes['witness.npz']}:{hashes['track.pgm']}:{hashes['track.yaml']}"
        plan=diversify(spans,attempts=attempts,seed_material=seed)
        publish('planned',baseline=dict(report=str(base/'report.json'),clearance_m=floor,
                lap_s=before['trial_lap_s'],sector_minimum_m=base_sectors,
                report_sha256=_sha(base/'report.json'),artifact_sha256=_sha(base/'witness.npz')),
                wall_spans=spans, plan=plan)
        for i,config in enumerate(plan):
            cancel()
            if stopped():break
            remaining=wall_seconds-(time.monotonic()-wall0)
            if remaining<1.:break
            # Reserve enough time for independent replays and give each remaining
            # basin a turn instead of spending the available budget on the first.
            branch_wall=min(30.,remaining/max(1,len(plan)-i)*.80)
            folder=output/f'branch-{i:02d}'
            item=dict(branch=i,proposal=str(folder/'proposal.json'),allocation_wall_s=branch_wall,
                      state='running',replays=[])
            result['attempts'].append(item)
            publish('branch')
            completed=_run_bounded_branch(run_spatial_proposer,dict(
                **working,output=folder,cancel_requested=stopped,seed=config['seed'],
                basin=config['basin'],scale=config['scale'],focus=config['focus'],
                wall_seconds=branch_wall,
            ))
            if not completed:
                cancel()
                item['state']='bounded'
                publish('branch-ended')
                continue
            cert=read_proposal_receipt(**working,output=folder)
            if cert['hold_count']!=count:raise ValueError('portfolio branch changed parent hold count')
            item.update(state=cert['result'])
            # Independently re-run every passing branch trial that adds distinct
            # geometry, except duplicate certificates with weaker global slack.
            rows=sorted((r for r in cert['trials'] if r['passed']),
                        key=lambda r:(-r['minimum_extra_margin_m'],r['artifact_sha256']))
            for j,row in enumerate(rows):
                cancel()
                if stopped():break
                candidate=Path(row['witness']).resolve(strict=True)
                if (not candidate.is_relative_to(folder.resolve())
                        or _sha(candidate)!=row['artifact_sha256']):
                    raise ValueError('portfolio trial has invalid artifact provenance')
                curr=_trace_data(candidate,count)
                proto=_diagnostics(curr,xy,station,tree,spans,slack(curr))
                better=row['minimum_extra_margin_m']>floor
                if not better and (proto['parent_hausdorff_m']<MIN_GEOMETRY_DIVERSITY_M or not any(
                        a>b+SECTOR_GAIN_M for a,b in zip(proto['sector_minimum_m'],base_sectors))):
                    continue
                curt=curr[:2,:-1].T
                duplicates=[]
                for k,other in enumerate(trajectories):
                    gap=max(cKDTree(other).query(curt)[0].max(),cKDTree(curt).query(other)[0].max())
                    if gap<MIN_GEOMETRY_DIVERSITY_M:duplicates.append(k)
                if any(records[k]['clearance_m']>=row['minimum_extra_margin_m'] for k in duplicates):
                    continue
                independent=output/f'verified-{i:02d}-{j:02d}'
                now,raw,passes=replay(candidate,independent)
                item['replays'].append(dict(status=now['status'],report=str(independent/'report.json')))
                if not passes:continue
                if abs(raw-row['minimum_extra_margin_m'])>1e-8:
                    raise ValueError('proposal and independent clearance differ')
                trace=_trace_data(independent/'witness.npz',count)
                actual=_diagnostics(trace,xy,station,tree,spans,slack(trace))
                independent_witness=independent/'witness.npz'
                record=dict(branch=i,trial=j,certified=True,same_policy=True,lap_s=now['trial_lap_s'],
                            clearance_m=raw, artifact_sha256=_sha(independent_witness),
                            report_sha256=_sha(independent/'report.json'),witness=str(independent_witness),
                            report=str(independent/'report.json'),source_archive=str(candidate),
                            source_archive_sha256=row['artifact_sha256'],**actual)
                for k in reversed(duplicates):
                    records.pop(k);trajectories.pop(k)
                records.append(record);trajectories.append(trace[:2,:-1].T)
                best,research=select_portfolio(records,baseline_lap_s=before['trial_lap_s'],
                                               baseline_clearance_m=floor,baseline_sectors=base_sectors)
                # Provisional progress is never eligible for caller promotion.
                publish('branch-replayed',provisional_candidate=best,provisional_research=research)
            publish('branch-ended')
        cancel()
        if (hashes!={name:_sha(frozen/name) for name in args}
                or hashes!={name:_sha(path) for name,path in args.items()}
                or _pin_gate(repo,binding)!=gates
                or fingerprints!=dict(_producer_files(),**{'spatial_producer_portfolio.py':_sha(Path(__file__))})):
            raise ValueError('portfolio input, source gate, or code changed')
        best,research=select_portfolio(records,baseline_lap_s=before['trial_lap_s'],
                                       baseline_clearance_m=floor,baseline_sectors=base_sectors)
        publish('done',result='candidate' if best else 'no_improvement',candidate=best,research=research,
                independently_replayed=records,stop_reason='bounded' if budget_exhausted() or len(result['attempts'])<len(plan) else 'plan-attempted')
        return _json(journal)
    except KeyboardInterrupt:
        publish('cancelled',result='cancelled',candidate=None)
        raise
    except Exception as exc:
        publish('error',result='error',candidate=None,error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if export_scope is not None:export_scope.__exit__(None,None,None)


def read_spatial_portfolio_receipt(*,repo,witness,map_path,output,margin,rear_slip_limit=None,
                                   expected_contract,attempts=4,cpu_seconds=65.,wall_seconds=85.):
    """Verify local terminal evidence and selected artifact identity before outer replay.

    Wall spans, branch telemetry and sector reserves are saved diagnostics, not
    independent source-run evidence. The caller should pin the whole journal
    digest on completion and rerun the chosen witness before any adoption.
    """
    repo,output=_initialize_paths(repo,output)
    data=_json(_inside(output/'portfolio.json',output))
    if (data.get('schema')!=SCHEMA or data.get('plan_version')!=PLAN_VERSION
            or data.get('stage')!='done' or data.get('result') not in ('candidate','no_improvement')
            or data.get('limits')!=dict(attempts=attempts,cpu_seconds=cpu_seconds,wall_seconds=wall_seconds)
            or data.get('policy')!=dict(margin=margin,rear_slip_limit=rear_slip_limit)
            or data.get('unity_validated') is not False or data.get('runtime_promoted') is not False):
        raise ValueError('unsupported, nonterminal or different-policy spatial portfolio receipt')
    original=_inputs(witness,map_path,expected_contract)
    frozen={name:_inside(output/'inputs'/name,output) for name in original}
    hashes={name:_sha(path) for name,path in frozen.items()}
    if data['input_hashes']!=hashes or {name:_sha(path) for name,path in original.items()}!=hashes:
        raise ValueError('spatial portfolio inputs do not match exact parent pin')
    pin=dict(binding=frozen['policy-binding.json'],binding_sha256=expected_contract['binding_sha256'])
    digest=preflight_spatial_parent(repo=repo,witness=frozen['witness.npz'],map_path=frozen['track.pgm'],
                                    margin=margin,rear_slip_limit=rear_slip_limit,expected_contract=pin)
    _,turn,count=_witness_arrays(frozen['witness.npz'],digest)
    if (type(data.get('hold_count')) is not int or data['hold_count']!=count or data['source_sha256']!=digest
            or data['gate_files']!=_pin_gate(repo,_json(frozen['policy-binding.json']))
            or data['producer_files']!=dict(_producer_files(),**{'spatial_producer_portfolio.py':_sha(Path(__file__))})):
        raise ValueError('spatial portfolio count, source gate, or implementation changed')

    attempts_done=data['attempts']
    if (not isinstance(attempts_done,list) or len(attempts_done)>attempts
            or data.get('stop_reason') not in ('plan-attempted','bounded')
            or (data['stop_reason']=='plan-attempted' and len(attempts_done)!=attempts)
            or not all(isinstance(data.get(k),(float,int)) and not isinstance(data[k],bool)
                       and math.isfinite(data[k]) and data[k]>=0
                       for k in ('elapsed_wall_s','elapsed_cpu_s'))):
        raise ValueError('invalid terminal portfolio attempt telemetry')
    for i,branch in enumerate(attempts_done):
        if (type(branch.get('branch')) is not int or branch['branch']!=i
                or branch.get('state') not in ('candidate','no_improvement','bounded')
                or not math.isfinite(branch.get('allocation_wall_s',math.nan))
                or not 0<branch['allocation_wall_s']<=30):
            raise ValueError('invalid terminal portfolio branch telemetry')

    baseline_archive=_inside(output/'baseline/witness.npz',output)
    before=data['baseline']
    def archived_report(reference,archive,entry,report_file):
        report_file=_inside(report_file,output)
        if _sha(archive)!=entry['artifact_sha256'] or _sha(report_file)!=entry['report_sha256']:
            raise ValueError('spatial portfolio witness/report hash mismatch')
        r=_json(report_file)
        _require_report_duration(r,count)
        _,direction,_=_witness_arrays(archive,digest,expected_count=count)
        if (direction!=turn or r.get('status')!='source_witness_passed'
                or r['source_plant_sha256']!=digest or r['map_sha256']!=hashes['track.pgm']
                or r['required_margin_m']!=margin or r['rear_slip_limit']!=rear_slip_limit
                or r.get('original_witness_sha256')!=_sha(reference)
                or r['rollout']['minimum_1ms_footprint_slack_m']!=entry['clearance_m']
                or not math.isfinite(entry['clearance_m']) or entry['clearance_m']<0
                or entry['lap_s']!=count*HOLD_DT):
            raise ValueError('portfolio archived replay disagrees with its exact witness or policy')
        _require_exact_baseline_arrays(reference,archive)

    if _inside(before['report'],output)!=baseline_archive.with_name('report.json'):
        raise ValueError('portfolio baseline report not in exact baseline directory')
    archived_report(frozen['witness.npz'],baseline_archive,before,before['report'])
    seed=f"{hashes['witness.npz']}:{hashes['track.pgm']}:{hashes['track.yaml']}"
    expected_plan=diversify(data['wall_spans'],attempts=attempts,seed_material=seed)
    if json.loads(json.dumps(expected_plan))!=data['plan']:
        raise ValueError('spatial portfolio plan no longer agrees with receipt')
    for row in data['independently_replayed']:
        archived=_inside(row['witness'],output)
        origin=_inside(row['source_archive'],output)
        i,j=row.get('branch'),row.get('trial')
        if (type(i) is not int or not 0<=i<len(attempts_done) or type(j) is not int or not 0<=j<5
                or attempts_done[i]['state']=='bounded'
                or archived!=output/f'verified-{i:02d}-{j:02d}'/'witness.npz'
                or _inside(row['report'],output)!=archived.with_name('report.json')
                or not origin.is_relative_to(output/f'branch-{i:02d}')):
            raise ValueError('portfolio proposal artifact does not belong to its own branch and replay')
        if _sha(origin)!=row['source_archive_sha256']:
            raise ValueError('spatial portfolio original trial digest mismatch')
        archived_report(origin,archived,row,row['report'])
    best,research=select_portfolio(data['independently_replayed'],baseline_lap_s=before['lap_s'],
                                  baseline_clearance_m=before['clearance_m'],baseline_sectors=before['sector_minimum_m'])
    if data.get('candidate')!=best or data.get('research')!=research or data['result']!=('candidate' if best else 'no_improvement'):
        raise ValueError('spatial portfolio receipt ranking mismatch')
    return data
