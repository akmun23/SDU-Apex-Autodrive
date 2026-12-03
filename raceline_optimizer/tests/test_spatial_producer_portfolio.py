"""Small portfolio planning/ranking contracts; no native solve required."""
import numpy as np
import pytest

from spatial_producer_portfolio import choose_wall_spans,diversify,select_portfolio,_ring_delta


def wall_fixture(station):
    centers=np.array([.007,.275,.55,.81])
    d=np.abs(_ring_delta(station[:,None],centers))
    ix=np.argmin(d,axis=1)
    raw=.007+np.array([0.,.001,.002,.003])[ix]+.45*d.min(axis=1)
    signs=np.array([-1,1,-1,1])[ix]
    return raw,raw+.003*signs,raw-.003*signs


def test_wall_selection_uses_geometric_station_and_wraps_seam():
    station=np.arange(4096)/4096.
    spans=choose_wall_spans(station,*wall_fixture(station))
    assert len(spans)==4
    np.testing.assert_allclose([s['station_fraction'] for s in spans],[.007,.275,.55,.81],atol=.002)
    assert [s['away_sign'] for s in spans]==[-1,1,-1,1]
    near_seam=[s for s in spans if abs(_ring_delta(s['station_fraction'],0.))<.10]
    assert len(near_seam)==1


def test_redistributing_dense_ticks_does_not_change_wall_spans():
    stations=[np.arange(4096)/4096.,(np.arange(3000)/3000.)**1.7]
    left,right=[choose_wall_spans(s,*wall_fixture(s)) for s in stations]
    np.testing.assert_allclose([s['station_fraction'] for s in left],
                               [s['station_fraction'] for s in right],atol=.002)
    assert [s['away_sign'] for s in left]==[s['away_sign'] for s in right]
    assert [s['reference_source_index'] for s in left]!=[s['reference_source_index'] for s in right]


def test_diverse_plan_is_seeded_and_has_separated_foci():
    station=np.arange(4096)/4096.
    spans=choose_wall_spans(station,*wall_fixture(station))
    a=diversify(spans,attempts=4,seed_material='exact parent / map')
    b=diversify(spans,attempts=4,seed_material='exact parent / map')
    assert a==b
    assert len(set(s['seed'] for s in a))==4
    assert len(a[0]['focus'])==0 and len(a[1]['focus'])>=2
    assert a[2]['focus'][0][0]!=a[3]['focus'][0][0]
    assert [np.sign(x[2]) for x in a[1]['focus']]==[-1,1,-1,1]
    with pytest.raises(ValueError):diversify(spans,attempts=7,seed_material='same')


def test_global_gate_wins_over_sector_and_incomparable_policies():
    def row(sha,clear,sectors,**kw):
        return dict(dict(artifact_sha256=sha,clearance_m=clear,sector_minimum_m=sectors,
                         certified=True,same_policy=True,lap_s=4.8,parent_hausdorff_m=.02),**kw)
    global_winner=row('A',.009,[.010,.012])
    research=row('B',.006,[.018,.006])
    dominated=row('C',.005,[.017,.005])
    retime=row('D',.006,[.010,.017],parent_hausdorff_m=.0001)
    not_certified=row('E',.020,[.020,.020],certified=False)
    wrong_cap=row('F',.021,[.021,.021],same_policy=False)
    wrong_count=row('G',.022,[.022,.022],lap_s=4.775)
    winner,alternatives=select_portfolio(
        [dominated,wrong_cap,research,not_certified,wrong_count,global_winner,retime],
        baseline_lap_s=4.8,baseline_clearance_m=.008,baseline_sectors=[.009,.009])
    assert winner is global_winner
    assert alternatives == [research]
    winner,alternatives=select_portfolio(
        [research],baseline_lap_s=4.8,baseline_clearance_m=.008,baseline_sectors=[.009,.009])
    assert winner is None and alternatives == [research]


def test_real_interrupt_is_not_a_completed_or_bounded_branch():
    from spatial_producer import SpatialProducerCancelled
    from spatial_producer_portfolio import _run_bounded_branch
    def interrupt(**_):
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):_run_bounded_branch(interrupt,{})
    def cooperative(**_):
        raise SpatialProducerCancelled()
    assert not _run_bounded_branch(cooperative,{})
    assert _run_bounded_branch(lambda **_: None,{})


@pytest.mark.parametrize('bad',[None,'controls','initial-state','symlink'])
def test_local_source_trace_identity(tmp_path,bad):
    from spatial_producer_portfolio import _trace_data
    branch=tmp_path/'branch';branch.mkdir()
    witness,trace=branch/'witness.npz',branch/'source_trace.npz'
    count=30;x=np.zeros((21,count+1));u=np.ones((2,count))
    np.savez(witness,state=x,controls=u)
    dense=np.zeros((21,25*count+1));commands=u.copy()
    if bad=='controls':commands[0,3]=.1
    if bad=='initial-state':dense[0,0]=.01
    actual=tmp_path/'outside.npz' if bad=='symlink' else trace
    np.savez(actual,state=dense,commands=commands,dt_s=.001,command_dt_s=.025)
    if bad=='symlink':trace.symlink_to(actual)
    if bad is None:assert _trace_data(witness,count).shape==dense.shape
    else:
        with pytest.raises(ValueError):_trace_data(witness,count)


@pytest.mark.parametrize('bad',['plan_version','attempts','stage'])
def test_terminal_reader_rejects_wrong_plan_or_nonterminal(tmp_path,bad):
    import json
    from pathlib import Path
    from spatial_producer_portfolio import SCHEMA,PLAN_VERSION,read_spatial_portfolio_receipt
    repo=Path(__file__).resolve().parents[2]
    data=dict(schema=SCHEMA,plan_version=PLAN_VERSION,stage='done',result='no_improvement',
              limits=dict(attempts=4,wall_seconds=85.,cpu_seconds=65.),
              policy=dict(margin=.05,rear_slip_limit=None),unity_validated=False,runtime_promoted=False)
    if bad=='plan_version':data['plan_version']='unrecognized'
    if bad=='attempts':data['limits']['attempts']=5
    if bad=='stage':data['stage']='branch-replayed'
    (tmp_path/'portfolio.json').write_text(json.dumps(data))
    with pytest.raises(ValueError,match='unsupported, nonterminal or different-policy'):
        read_spatial_portfolio_receipt(repo=repo,witness=tmp_path/'orig.npz',map_path=tmp_path/'map.pgm',
                                       output=tmp_path,margin=.05,expected_contract={})
