"""Autonomous Practice route selection uses replay proof, not hand-picked turns."""
import json
from pathlib import Path

import numpy as np
import pytest

from command_campaign import file_hash
from spatial_chain import read, run_chain
from spatial_chain_policy import (
    MAX_TURNS, PORTFOLIO_TOTAL, SOLVE_CPU_TOTAL, classify, next_adaptive_turn, stop_explanation,
)
from test_spatial_chain import factory as _factory  # shared fake native entry points


@pytest.fixture
def factory(_factory):
    settings,calls=_factory
    original=settings['solve']
    def wrapped(**kw):
        original(**kw)
        stage=kw['output']
        with np.load(stage/'witness.npz',allow_pickle=False) as archive:
            x,u=archive['state'],archive['controls']
        trace=stage/'source_trace.npz';dense=np.repeat(x[:,:1],25*kw['count']+1,axis=1)
        np.savez(trace,state=dense,commands=u,dt_s=.001,command_dt_s=.025)
        (stage/'report.json').write_text(json.dumps(dict(
            schema=1,status='no_validated_witness',initializer_sha256=file_hash(kw['command_seed']),
            trial_lap_s=.025*kw['count'],source_plant_sha256='current-source',
            map_sha256=file_hash(kw['map_path']),required_margin_m=kw['margin'],
            rear_slip_limit=kw['rear_slip_limit'],
            initializer_strategy='drop-one-packet' if kw['shorten_packet'] else 'resample-or-exact-restart',
            seed_reconditioning=dict(prescribed_body_initializer=True,source_certified=False)
            if kw['recondition_seed'] else None,
            ipopt_options=dict(max_iter=kw['iterations'],max_cpu_time=kw['cpu_seconds']),
            objective_mode='repair',jacobian_workers=kw['workers'],
            source_clearance_cuts=kw.get('clearance_cuts',[]),rollout=dict(source_trace=str(trace)))))
    settings['solve']=wrapped
    return settings,calls


def _metrics(settings, *, defect, slack, drift=0.):
    certify=settings['certify']
    def wrapped(repo,seed,map_path,folder,margin,rear_slip_limit):
        certify(repo,seed,map_path,folder,margin,rear_slip_limit)
        rp=folder/'report.json'
        report=read(rp)
        if report['status']=='no_validated_witness':
            report.update(max_local_dynamic_defect=defect,max_periodicity_defect=0.)
            report['rollout'].update(minimum_1ms_footprint_slack_m=slack,full_lap_xy_max_m=drift,
                violating_source_samples=[dict(interval=7,tick=5,slack_m=slack),
                                          dict(interval=9,tick=24,slack_m=slack)])
            rp.write_text(json.dumps(report))
    settings['certify']=wrapped


def test_replay_dynamics_failure_switches_method_on_real_resume_path(factory):
    settings,calls=factory
    _metrics(settings,defect=.07,slack=-.0727,drift=1.3)
    first=run_chain(**settings,adaptive=True,jobs_per_run=1)
    second=run_chain(**settings,adaptive=True,resume=True,jobs_per_run=1)
    a,b=[read(settings['output']/f'turn-{i:02d}.json') for i in range(2)]
    assert a['diagnosis']['label']==b['diagnosis']['label']=='dynamics-limited'
    assert a['turn']['method']=='drop' and b['turn']['method']=='settled'
    assert a['turn']['count']==b['turn']['count']==191
    assert a['turn']['cpu_seconds']==5 and b['turn']['cpu_seconds']==8
    assert len(calls)==2 and first['best']==second['best'] and second['global_optimum_proven'] is False
    assert next_adaptive_turn([a,b],second['best'],settings['minimum'])['kind']=='portfolio'


def test_replay_wall_only_selects_one_exact_uncovered_cut_route(factory):
    settings,calls=factory
    _metrics(settings,defect=1e-8,slack=-.001,drift=.0004)
    solve=settings['solve'];proposed=[]
    def traced(**kw):
        proposed.append(kw)
        solve(**kw)
    settings['solve']=traced
    result=run_chain(**settings,adaptive=True,jobs_per_run=2)
    a,b=[read(settings['output']/f'turn-{i:02d}.json') for i in range(2)]
    assert a['diagnosis']['label']=='wall-cut-ready'
    assert b['turn']['method']=='cuts' and b['turn']['cuts']==[[7,5]]
    assert proposed[1]['clearance_cuts']==[(7,5)]
    assert proposed[1]['command_seed']==Path(a['stage'])/'witness.npz'
    assert proposed[1]['count']==191 and result['best']['count']==192
    assert next_adaptive_turn([a,b],result['best'],settings['minimum'])['kind']=='portfolio'


def test_completed_source_attempt_is_reused_after_interrupted_replay(factory):
    settings,calls=factory
    _metrics(settings,defect=.05,slack=-.0727,drift=1.1)
    cert=settings['certify']; interrupted=False
    def interrupt(repo,seed,map_path,folder,margin,rear_slip_limit):
        nonlocal interrupted
        # Simulate a durable candidate and an incomplete review directory.
        if folder.name=='outer-replay' and not interrupted:
            interrupted=True
            folder.mkdir()
            raise KeyboardInterrupt
        cert(repo,seed,map_path,folder,margin,rear_slip_limit)
    settings['certify']=interrupt
    with pytest.raises(KeyboardInterrupt):
        run_chain(**settings,adaptive=True,jobs_per_run=1)
    assert len(calls)==1 and (settings['output']/'attempt-00/ready.json').is_file()
    resumed=run_chain(**settings,adaptive=True,resume=True,jobs_per_run=1)
    assert resumed['turns']==1 and len(calls)==1
    e=read(settings['output']/'turn-00.json')
    assert e['review_slot']==1 and e['reused_completed_producer']
    run_chain(**settings,adaptive=True,resume=True,jobs_per_run=1)
    assert len(calls)==2


def test_ready_checkpoint_wrong_archive_hash_is_not_consumed_or_rerun(factory):
    settings,calls=factory
    cert=settings['certify']
    def interrupt(repo,seed,map_path,folder,margin,rear_slip_limit):
        if folder.name=='outer-replay':raise KeyboardInterrupt
        return cert(repo,seed,map_path,folder,margin,rear_slip_limit)
    settings['certify']=interrupt
    with pytest.raises(KeyboardInterrupt):
        run_chain(**settings,adaptive=True,jobs_per_run=1)
    candidate=settings['output']/'attempt-00/proposal/witness.npz'
    candidate.write_bytes(b'changed')
    with pytest.raises(ValueError,match='completed Practice producer archive hash changed'):
        run_chain(**settings,adaptive=True,resume=True,jobs_per_run=1)
    assert len(calls)==1 and not (settings['output']/'turn-00.json').exists()


def test_rehashed_failure_verdict_cannot_force_a_wall_repair(factory):
    settings,calls=factory
    _metrics(settings,defect=.07,slack=-.0727,drift=1.3)
    run_chain(**settings,adaptive=True,jobs_per_run=1)
    path=settings['output']/'turn-00.json';e=read(path)
    e['diagnosis'].update(label='wall-cut-ready',cuts=[[7,5]])
    path.write_text(json.dumps(e))
    with pytest.raises(ValueError,match='failure diagnosis does not reproduce'):
        run_chain(**settings,adaptive=True,resume=True,jobs_per_run=1)
    assert len(calls)==1


def test_components_never_repeat_exact_route_or_claim_exhaustion_proves_optimum():
    parent=dict(count=192,sha256='same-parent')
    history=[]; seen=set()
    while (turn:=next_adaptive_turn(history,parent,180)) is not None:
        identity=(turn['kind'],turn.get('method'),turn['count'])
        assert identity not in seen;seen.add(identity)
        history.append(dict(turn=turn,parent_sha256=parent['sha256'],
                            diagnosis=dict(label='dynamics-limited',cuts=[])))
    assert len(history)<=MAX_TURNS
    assert sum(e['turn']['cpu_seconds'] for e in history if e['turn']['kind']=='shorter')<=SOLVE_CPU_TOTAL
    assert sum(e['turn']['kind']=='portfolio' for e in history)<=PORTFOLIO_TOTAL
    assert stop_explanation(history,parent,180) in ('turn-budget','route-or-component-budget')


def test_mixed_dynamics_and_wall_never_calls_cut_builder():
    r=dict(status='no_validated_witness',max_local_dynamic_defect=.1,max_periodicity_defect=0.,
           rollout=dict(full_lap_xy_max_m=.02,minimum_1ms_footprint_slack_m=-.020))
    def fail(*_):raise AssertionError('wall cuts are not admissible for a dynamics failure')
    assert classify(r,191,accepted=False,cut_builder=fail)['label']=='dynamics-limited'


def test_naked_npz_cannot_be_a_terminal_checkpoint(factory):
    settings,calls=factory
    solve=settings['solve']
    def without_report(**kw):
        solve(**kw)
        (kw['output']/'report.json').unlink()
    settings['solve']=without_report
    with pytest.raises(ValueError,match='not an exact local campaign file'):
        run_chain(**settings,adaptive=True,jobs_per_run=1)
    attempt=settings['output']/'attempt-00'
    assert (attempt/'intent.json').is_file() and not (attempt/'ready.json').exists()
    assert len(calls)==1


def test_terminal_report_from_wrong_seed_fails_without_retry_or_replay(factory):
    settings,calls=factory
    solve=settings['solve']
    def different(**kw):
        solve(**kw)
        report=kw['output']/'report.json'
        data=read(report)
        data['initializer_sha256']='e'*64
        report.write_text(json.dumps(data))
    settings['solve']=different
    with pytest.raises(ValueError,match='terminal solver report is not from its exact Practice route'):
        run_chain(**settings,adaptive=True,jobs_per_run=1)
    attempt=settings['output']/'attempt-00'
    assert (attempt/'intent.json').is_file() and not (attempt/'ready.json').exists()
    assert not (attempt/'outer-replay').exists() and len(calls)==1


@pytest.mark.parametrize('bad',['budget','method','controls'])
def test_terminal_route_has_exact_budgets_method_and_trace(factory,bad):
    settings,calls=factory
    solve=settings['solve']
    def different(**kw):
        solve(**kw)
        stage=kw['output'];report=stage/'report.json';data=read(report)
        if bad=='budget':data['ipopt_options']['max_cpu_time']+=1
        if bad=='method':data['initializer_strategy']='resample-or-exact-restart'
        if bad=='controls':
            trace=stage/'source_trace.npz'
            with np.load(trace,allow_pickle=False) as t:raw={k:t[k] for k in t}
            raw['commands'][0,0]+=.01
            np.savez(trace,**raw)
        report.write_text(json.dumps(data))
    settings['solve']=different
    with pytest.raises(ValueError,match='terminal .*Practice'):
        run_chain(**settings,adaptive=True,jobs_per_run=1)
    attempt=settings['output']/'attempt-00'
    assert not (attempt/'ready.json').exists() and not (attempt/'outer-replay').exists()
    assert len(calls)==1
