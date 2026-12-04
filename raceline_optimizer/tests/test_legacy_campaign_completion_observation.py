"""Real command_campaign entry point with tiny mocks; no native code or certification."""
import json

import pytest

from command_campaign import _producer_stop, run_campaign
from test_command_campaign import checked, setup, solver_report, stopped_predictor


@pytest.mark.parametrize('ipopt,reason,kind', [
    ('Maximum_CpuTime_Exceeded', None, 'cpu_limit'),
    ('Maximum_WallTime_Exceeded', None, 'wall_limit'),
    ('Maximum_Iterations_Exceeded', None, 'iteration_limit'),
    ('User_Requested_Stop', 'feasibility_stagnation', 'stagnation_limit'),
    ('User_Requested_Stop', 'objective_stagnation', 'stagnation_limit'),
    ('Solve_Succeeded', None, None),
])
def test_reported_limits_never_become_independent_no_improvement_after_restart(setup, ipopt, reason, kind):
    calls = []
    def solve(**kw):
        calls.append(kw)
        report = solver_report(kw, passed=False, residual=.1)
        report.update(ipopt_status=ipopt, termination_reason=reason)
        (kw['output']/'report.json').write_text(json.dumps(report))
        return report
    opts = dict(setup, solve=solve, certify=checked)
    first = run_campaign(**opts)
    # Backward-compatible presentation status, not qualified R3 evidence.
    assert first['status'] == 'plateau'
    o = first['completion_observation']
    assert o['attempted_count'] == len(calls) == 4
    assert o['disposition'] == ('limited' if kind else 'unverified')
    assert o['limited_counts'] == ({kind:4} if kind else {})
    assert o['independent_goal_conclusion'] is False
    saved = run_campaign(**opts, resume=True)
    assert saved['completion_observation'] == o and len(calls) == 4


@pytest.mark.parametrize('stall',['objective_stagnation','feasibility_stagnation'])
def test_wrong_cap_does_not_repeat_detected_stagnation_and_correct_cap_recovers(setup, stall):
    calls = []
    def solve(**kw):
        calls.append(kw)
        residual = .9e-5 if stall == 'objective_stagnation' else .001
        report = solver_report(kw, passed=kw['stagnation_iterations']>20, residual=residual)
        if kw['stagnation_iterations'] == 20:
            report.update(ipopt_status='User_Requested_Stop', termination_reason=stall,
                          controlled_stop_reason=stall)
            (kw['output']/'report.json').write_text(json.dumps(report))
            (kw['output']/'best_iterate.npz').write_bytes((kw['output']/'witness.npz').read_bytes())
        return report
    opts=dict(setup, solve=solve, certify=checked)
    first=run_campaign(**opts)
    assert first['completion_observation']['limited_counts']=={'stagnation_limit':4}
    n=len(calls)
    opts['iterations']+=5
    same=run_campaign(**opts,resume=True)
    assert len(calls)==n and same['completion_observation']==first['completion_observation']
    opts['stagnation_iterations']+=5
    recovered=run_campaign(**opts,resume=True)
    assert len(calls)==n+1 and recovered['status']=='target_reached'
    assert 'completion_observation' not in recovered
    assert calls[-1]['command_seed'].name=='best_iterate.npz'


def test_predictor_cpu_stop_remains_telemetry_not_negative_and_is_stable(setup):
    def predict(**kw):
        return stopped_predictor(kw, 'Maximum_CpuTime_Exceeded')
    opts=dict(setup, hybrid_time=True, predict=predict, certify=checked,
              solve=lambda **kw: solver_report(kw, passed=False, residual=.1))
    first=run_campaign(**opts)
    assert first['completion_observation']['predictor_stop']=='cpu_limit'
    assert first['completion_observation']['limited_counts']=={}
    assert first['completion_observation']['independent_goal_conclusion'] is False
    assert run_campaign(**opts, resume=True)['completion_observation']==first['completion_observation']


def test_ambiguous_raw_specific_caps_are_never_claimed_as_a_certain_cap():
    assert _producer_stop(dict(termination_reason='Maximum_Iterations_Exceeded',
                               ipopt_status='Maximum_CpuTime_Exceeded'))=='ambiguous_stop'
    assert _producer_stop(dict(termination_reason={'malformed':'converged'},
                               ipopt_status='Solve_Succeeded'))=='ambiguous_stop'


def test_ambiguous_predictor_uses_same_retry_policy_as_telemetry(setup):
    calls=[]
    def predict(**kw):
        calls.append(kw)
        report=stopped_predictor(kw, 'Maximum_Iterations_Exceeded')
        report['ipopt_status']='Maximum_CpuTime_Exceeded'
        (kw['output']/'report.json').write_text(json.dumps(report))
        return report
    opts=dict(setup, hybrid_time=True, predict=predict, certify=checked,
              solve=lambda **kw: solver_report(kw,passed=False,residual=.1))
    first=run_campaign(**opts)
    assert first['completion_observation']['predictor_stop']=='ambiguous_stop'
    assert len(calls)==1
    opts['iterations']+=5
    later=run_campaign(**opts,resume=True)
    assert len(calls)==1 and 'predictor_retry' not in later
    assert later['completion_observation']['predictor_stop']=='ambiguous_stop'


@pytest.mark.parametrize('migration,expected',[
    ('objective_change',True), ('unchanged',False), ('only_elite_policy',False),
])
def test_same_cap_objective_migration_requeues_only_known_stopped_command_primal(setup, migration, expected):
    calls=[]
    stopped = ('Maximum_Iterations_Exceeded','Solve_Succeeded',
               'Maximum_CpuTime_Exceeded','Maximum_WallTime_Exceeded')
    def solve(**kw):
        n=len(calls)
        calls.append(kw)
        report=solver_report(kw,passed=n==4,residual=.1)
        if n<4:
            report.update(ipopt_status=stopped[n],termination_reason=stopped[n])
            (kw['output']/'report.json').write_text(json.dumps(report))
            (kw['output']/'best_iterate.npz').write_bytes((kw['output']/'witness.npz').read_bytes())
        return report
    opts=dict(setup,solve=solve,certify=checked)
    first=run_campaign(**opts)
    assert first['status']=='plateau' and len(calls)==4
    path=opts['output']/'campaign.json'
    if migration!='unchanged':
        archived=json.loads(path.read_text())
        if migration=='objective_change':
            archived['contract']['command_objective_scaling']='periodic-regularizer-v1'
        else:
            archived['contract']['equal_time_search']='clearance-smooth-v3'
        path.write_text(json.dumps(archived))
    result=run_campaign(**opts,resume=True)
    if expected:
        assert len(calls)==5 and result['status']=='target_reached'
        assert calls[-1]['iterations']==calls[0]['iterations']==100
        assert calls[-1]['command_seed']==calls[0]['output']/'best_iterate.npz'
        assert [x['producer_stop'] for x in result['budget_limited_history']]==['iteration_limit']
    else:
        assert len(calls)==4 and result['status']=='plateau'
        assert result.get('budget_limited_history', [])==[]
