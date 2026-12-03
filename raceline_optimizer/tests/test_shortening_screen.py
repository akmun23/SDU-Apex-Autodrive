
import numpy as np
import pytest

from shortening_screen import (array_hash, diagnostics, exact_file, make_plan, rank,
                               station_representatives, trace_states)


def test_physical_station_selection_retains_legacy_control_and_is_deterministic():
    stations=np.linspace(0.,1.,191,endpoint=False)**1.4
    gaps=np.abs(stations-.57)+.02
    ids=station_representatives(stations,gaps)
    assert ids[0]==int(np.argmin(gaps))
    assert 4<=len(ids)<=5
    for i,k in enumerate(ids):
        for j in ids[:i]:
            delta=abs(stations[k]-stations[j])
            assert min(delta,1.-delta)>=.12
    assert station_representatives(stations,gaps)==ids


@pytest.mark.parametrize('bad',[np.array([0.,.4,.4]),np.array([0.,.4,1.]),np.array([0.,.4,np.nan])])
def test_bad_physical_stations_fail_closed(bad):
    with pytest.raises(ValueError,match='invalid physical station'):
        station_representatives(bad,np.ones(len(bad)))


def test_exact_plans_distinguish_same_packet_different_controls_and_scope():
    t=np.linspace(0.,2*np.pi,4801)
    dense=np.zeros((21,len(t)))
    dense[:3]=[np.cos(t),np.sin(t),t]
    x=dense[:,::25]
    u=np.zeros((2,192))
    gap=np.abs(np.arange(191)-98)
    first=list(make_plan(x,u,dense,gap,'parent-a','frozen','plant','map'))
    second=list(make_plan(x,u,dense,gap,'parent-decorated-bytes','frozen','plant','map'))
    assert [a[0]['payload_sha256'] for a in first]==[b[0]['payload_sha256'] for b in second]
    assert all(p['removed_packet']==q['removed_packet'] for (p,*_),(q,*_) in zip(first,second))
    u[0,0]=1e-8
    changed=list(make_plan(x,u,dense,gap,'another-parent','frozen','plant','map'))
    assert changed[0][0]['payload_sha256']!=first[0][0]['payload_sha256']
    scoped=list(make_plan(x,u,dense,gap,'another-parent','different-policy','plant','map'))
    assert scoped[0][0]['payload_sha256']!=changed[0][0]['payload_sha256']
    assert array_hash(x)!=array_hash(np.ascontiguousarray(x,dtype=np.float32))


def report(*, local=.07, wall=.005):
    violations=[] if wall>=0 else [dict(interval=0,tick=5,slack_m=wall),
                                   dict(interval=0,tick=6,slack_m=wall/2)]
    return dict(status='no_validated_witness',rear_slip_limit=None,max_local_dynamic_defect=local,
                max_periodicity_defect=0.,rollout=dict(full_lap_xy_max_m=.21,
                minimum_1ms_footprint_slack_m=wall,source_tick_perimeter_validated=wall>=0,
                violating_source_samples=violations))


def test_diagnostics_do_not_confuse_seam_full_lap_terminal_or_gate():
    s=np.zeros((21,4))
    dense=np.zeros((21,76))
    dense[0,25]=.25
    dense[0,75]=.063
    dense[0,0]=.007
    row=diagnostics(report(),s,dense)
    assert row['dense_recursive_xy_max_m']==.25
    assert row['dense_recursive_xy_terminal_m']==.063
    assert row['dense_seam_xy_m']==.056
    assert row['source_wall_pass']
    assert not row['closure_within_screen_limits']
    row=diagnostics(report(wall=-.01),s,dense)
    assert row['wall_violating_ticks']==2
    assert row['wall_violation_area_m_s']==pytest.approx(.000015)


def test_endpoints_and_nonfinite_or_repeated_wall_samples_rejected():
    x,y=np.zeros((21,4)),np.zeros((21,76))
    r=report(wall=-.02)
    r['rollout']['violating_source_samples'][1]={'interval':0,'tick':5,'slack_m':-.03}
    with pytest.raises(ValueError,match='invalid dense'):
        diagnostics(r,x,y)
    r=report()
    r['rollout']['minimum_1ms_footprint_slack_m']=float('nan')
    with pytest.raises(ValueError,match='nonfinite'):
        diagnostics(r,x,y)


def test_deterministic_pareto_categories_use_replay_not_legacy_local_objective():
    x,dense=np.zeros((21,4)),np.zeros((21,76))
    base=diagnostics(report(wall=-.07),x,dense)
    wall_good=dict(base,minimum_wall_slack_m=.008,wall_violation_area_m_s=0.,
                   source_wall_pass=True,dense_recursive_xy_max_m=.19,source_map_recursive_xy_max_m=.19,
                   local_defect=.18)
    wall_worse=dict(wall_good,minimum_wall_slack_m=.006,dense_recursive_xy_max_m=.23)
    dynamics_good=dict(base,closure_within_screen_limits=True,local_defect=.000001,
                       dense_recursive_xy_max_m=.001,source_map_recursive_xy_max_m=.001)
    valid=dict(dynamics_good,source_status='source_witness_passed',source_wall_pass=True,
               minimum_wall_slack_m=.004,wall_violation_area_m_s=0.)
    def row(i,m):
        return dict(index=i,plan=dict(payload_sha256=str(i)),exact_replay=m)
    records=[row(i,m) for i,m in enumerate([base,wall_good,wall_worse,dynamics_good,valid])]
    order=rank(records)
    assert [r['record'] for r in order]==[4,3,1,2,0]
    assert [r['pareto_front'] for r in order]==[1,1,1,2,1]
    assert rank(list(reversed(records)))==order


def test_trace_must_own_exact_start_and_held_commands(tmp_path):
    p=tmp_path/'trace.npz'
    dense,x,u=np.zeros((21,76)),np.zeros((21,4)),np.ones((2,3))
    np.savez(p,state=dense,commands=u,dt_s=.001,command_dt_s=.025)
    assert array_hash(trace_states(p,x,u))==array_hash(dense)
    bad=u.copy()
    bad[0,2]=.91
    with pytest.raises(ValueError,match='dense no-reset trace'):
        trace_states(p,x,bad)
    x[10,0]=1e-12
    with pytest.raises(ValueError,match='dense no-reset trace'):
        trace_states(p,x,u)
    link=tmp_path/'linked.npz'
    link.symlink_to(p)
    with pytest.raises(ValueError,match='not an exact local evidence file'):
        exact_file(link)
