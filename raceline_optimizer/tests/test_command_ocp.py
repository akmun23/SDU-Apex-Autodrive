from pathlib import Path
import json

import casadi as ca
import numpy as np
import pytest

from command_ocp import (
    certify_witness, command_problem, export_reference, mapped_transition,
    production_command_map, production_fixed_prefix, save_npz_checkpoint, shorten_seed_by_packet,
)
import command_ocp
from plant_library import SourcePlant


@pytest.fixture(scope='module')
def command_build(tmp_path_factory):
    return tmp_path_factory.mktemp('command-kernel')


@pytest.fixture(scope='module')
def maps(command_build):
    root = Path(__file__).resolve().parents[2]
    build = command_build
    function, digest = production_command_map(root, build)
    z = ca.MX.sym('command_test', 23)
    derivative = ca.Function('command_derivative', [z], [ca.jacobian(function(z), z)])
    return function, derivative, SourcePlant(root, build), digest


def test_command_kernel_matches_production_map_pose_and_all_physical_states(maps):
    function, derivative, plant, _ = maps
    for speed, rack, target, q in ((3., .2, -.3, .08), (5., -.1, .25, .12),
                                  (8., -.4, -.35, .003), (12., .1, -.05, .3)):
        plant.reset(1., -2., .6, speed)
        plant.step(rack, q)  # establish genuine suspension/jounce history
        z = np.r_[plant.state.x, plant.state.y, plant.state.yaw,
                  np.array(plant.input.state[:18]), target, q]
        actual = plant.step(target, q)
        expected = np.r_[actual.x, actual.y, actual.yaw, plant.input.state[:18]]
        np.testing.assert_allclose(np.asarray(function(z)).reshape(-1), expected,
                                   atol=1.e-12, rtol=1.e-12)
        jac = np.asarray(derivative(z))
        # Check physical state, pose rotation, both controls, suspension memory.
        for column in (0, 1, 2, 3, 4, 5, 6, 12, 16, 17, 21, 22):
            dz = np.zeros(23)
            dz[column] = 1.e-6
            finite = np.asarray((function(z+dz)-function(z-dz))/(2.e-6)).reshape(-1)
            np.testing.assert_allclose(jac[:, column], finite, rtol=.005, atol=.003)


def test_all_literal_prefixes_match_independent_one_ms_production_steps(maps, command_build):
    _, _, plant, digest = maps
    root=Path(__file__).resolve().parents[2]
    for speed,rack,q in ((3.,-.25,.08),(8.,.35,.12)):
        plant.reset(1.,-2.,.7,speed)
        plant.step(rack,q)
        packed=np.r_[plant.state.x,plant.state.y,plant.state.yaw,
                     np.asarray(plant.input.state[:18]),-.1,q]
        for tick in range(1,26):
            actual=plant.step(-.1,q,duration_s=.001)
            expected=np.r_[actual.x,actual.y,actual.yaw,plant.input.state[:18]]
            prefix=production_fixed_prefix(root,command_build,digest,
                                            ca.DM(packed),tick)
            np.testing.assert_allclose(np.asarray(prefix).reshape(-1),expected,
                                       atol=1.e-10,rtol=1.e-10)


def test_real_ipopt_callback_stops_on_new_tick_and_recovers_durable_cut(
        tmp_path, monkeypatch, capsys):
    """Exercise an IPOPT callback on a small orchestration fixture."""
    objective = "repair"
    count=3
    states=np.zeros((21,count+1))
    states[2]=np.linspace(0.,2*np.pi,count+1)
    controls=np.full((2,count),.1)
    seed=tmp_path/'seed.npz'
    save_npz_checkpoint(seed,schema='production-command-ocp/v1',state=states,
                        controls=controls,dt_s=.025)
    grid=tmp_path/'map.pgm'
    grid.write_bytes(b'fixture map never used for physics')
    calls=[]
    def problem(_repo,_function,_digest,initial_x,initial_u,_winding,_grid,_margin,
                _workers,cuts,**_kwargs):
        calls.append(list(cuts))
        opti=ca.Opti()
        x=opti.variable(*initial_x.shape)
        u=opti.variable(*initial_u.shape)
        opti.set_initial(x,initial_x)
        opti.set_initial(u,initial_u)
        opti.subject_to(x==initial_x)
        opti.subject_to(u==initial_u)
        free=opti.variable()
        opti.set_initial(free,0.)
        opti.minimize(ca.sumsqr(x-initial_x)+ca.sumsqr(u-initial_u)+(free-1.)**2)
        return opti,x,u,None
    replays=[]
    def replay(_function,x,u,_grid,_margin,**_kwargs):
        replays.append((x.copy(),u.copy()))
        return dict(full_lap_xy_max_m=0.,minimum_1ms_footprint_slack_m=-.001,
                    violating_source_ticks=[dict(interval=1,tick=7,slack_m=-.001)])
    monkeypatch.setattr(command_ocp,'production_command_map',lambda *_:(object(),'fixture'))
    monkeypatch.setattr(command_ocp.MapGrid,'load',lambda *_:object())
    monkeypatch.setattr(command_ocp,'command_problem',problem)
    monkeypatch.setattr(command_ocp,'check_full_witness',replay)
    first=command_ocp.solve_witness(repo=tmp_path,checkpoint=None,mesh=None,audit=None,
        map_path=grid,output=tmp_path/'first',count=count,command_seed=seed,
        workers=1,iterations=20,objective_mode=objective)
    assert first['termination_reason']=='source_clearance_refinement'
    assert first['requested_source_clearance_cuts']==[[1,7]]
    assert first['ipopt_iterations']<20
    with np.load(tmp_path/'first/best_iterate.npz') as checkpoint:
        np.testing.assert_array_equal(checkpoint['state'],replays[0][0])
        np.testing.assert_array_equal(checkpoint['controls'],replays[0][1])
    command_ocp.solve_witness(repo=tmp_path,checkpoint=None,mesh=None,audit=None,
        map_path=grid,output=tmp_path/'second',count=count,
        command_seed=tmp_path/'first/best_iterate.npz',workers=1,iterations=20,
        objective_mode=objective)
    assert calls==[[],[(1,7)]]
    headers=[json.loads(line) for line in capsys.readouterr().out.splitlines()
             if line.startswith('{"stage": "production-command witness"')]
    assert [h['output'] for h in headers]==[
        str((tmp_path/'first').resolve()), str((tmp_path/'second').resolve())]


def test_threaded_maps_preserve_values_and_derivatives_bitwise(maps):
    function, derivative, plant, _ = maps
    plant.reset(0., 0., 0., 6.)
    plant.step(.1, .1)
    value = np.r_[0., 0., 0., plant.input.state[:18], .15, .1]
    batch = np.repeat(value[:, None], 8, axis=1)
    for f in (function, derivative):
        np.testing.assert_array_equal(mapped_transition(f, 8, 1)(batch),
                                      mapped_transition(f, 8, 2)(batch))


def test_packet_shortening_preserves_all_other_states_and_held_controls(tmp_path, maps):
    function, _, plant, _ = maps
    count = 40
    plant.reset(0., 0., 0., 5.)
    plant.step(.1, .1)
    states = np.repeat(np.r_[0., 0., 0., plant.input.state[:18]][:, None], count+1, axis=1)
    states[0] = np.arange(count+1)*.1
    states[2, -1] = 2*np.pi
    controls = np.vstack([np.linspace(.1, .3, count), np.linspace(.05, .2, count)])
    path = tmp_path/'witness.npz'
    np.savez(path, schema='production-command-ocp/v1', state=states, controls=controls, dt_s=.025)
    actual, held, winding, lap = shorten_seed_by_packet(path, count-1, function, 1)
    missing = next(k for k in range(count) if not np.any(held[0] == controls[0, k]))
    np.testing.assert_array_equal(actual, np.delete(states, missing+1, axis=1))
    np.testing.assert_array_equal(held, np.delete(controls, missing, axis=1))
    np.testing.assert_array_equal(actual[:, -1], states[:, -1])
    assert winding == 1 and lap == 1.
    with pytest.raises(ValueError, match='exactly one fewer'):
        shorten_seed_by_packet(path, count-2, function, 1)


def test_export_keeps_exact_source_positions_and_separates_time_semantics(tmp_path):
    from map_track import MapGrid
    t = np.linspace(0., 1., 1001)
    state = np.zeros((21, len(t)))
    state[0], state[1] = 3.+np.cos(2*np.pi*t), 3.+np.sin(2*np.pi*t)
    state[2], state[3] = 2*np.pi*t+np.pi/2, 2*np.pi*np.ones(len(t))
    state[5], state[16] = 3., .2
    path = tmp_path/'trace.npz'
    commands=np.vstack([.1+np.arange(40)*.001, np.full(40, .2)])
    np.savez(path, state=state, dt_s=.001, commands=commands)
    grid = MapGrid(np.full((120, 120), 255, dtype=np.uint8),
        np.ones((120, 120), dtype=bool), .05, np.zeros(2), 0., np.full((120, 120), 3.))
    report = export_reference(path, grid, tmp_path)
    table = np.loadtxt(report['path'], delimiter=',')
    assert table.shape == (1000, 9)
    np.testing.assert_allclose(table[:, 1:3], state[:2, :-1].T, atol=1.e-10, rtol=0.)
    assert report['exact_command_lap_s'] == 1.
    assert report['body_forward_reference_integral_s'] == pytest.approx(1., abs=2.e-6)
    assert not report['post_export_geometry_smoothing']
    witness=np.loadtxt(report['source_witness_csv'], delimiter=',')
    assert witness.shape == (1000, 15)
    assert Path(report['source_witness_csv']).read_text().startswith('# sdu_apex_source_witness/v1\n')
    np.testing.assert_allclose(witness[:, 10], -.15532*state[5, :-1])
    np.testing.assert_allclose(witness[:, 12], .2)
    np.testing.assert_allclose(witness[:, 13], np.repeat(commands[0], 25))
    np.testing.assert_allclose(witness[:, 14], .2)


@pytest.mark.parametrize('slack,expected',[(0.,'source_witness_passed'),
    (-5.e-7,'source_witness_passed'),(-2.e-6,'no_validated_witness'),
    (-.000172,'no_validated_witness'),(-.00109,'no_validated_witness')])
def test_certification_uses_and_reports_explicit_required_margin(tmp_path, monkeypatch,slack,expected):
    (tmp_path/'map.pgm').write_bytes(b'mocked map; no vehicle performance claim')
    count = 3
    witness = tmp_path/'witness.npz'
    states = np.zeros((21, count+1))
    states[2] = np.linspace(0., 2*np.pi, count+1)
    controls = np.zeros((2, count))
    save_npz_checkpoint(witness, schema='production-command-ocp/v1',
                        state=states, controls=controls, dt_s=.025)

    class Mapped:
        def map(self, columns, _mode):
            assert columns == count
            return lambda _packed: states[:, 1:]

    class Grid:
        @staticmethod
        def load(_path):
            return object()

    checked_margins = []
    def check(_function, _states, _controls, _grid, margin, **_kwargs):
        checked_margins.append(margin)
        return dict(full_lap_xy_max_m=0., minimum_1ms_footprint_slack_m=slack)

    monkeypatch.setattr(command_ocp, 'production_command_map', lambda *_: (Mapped(), 'source'))
    monkeypatch.setattr(command_ocp, 'MapGrid', Grid)
    monkeypatch.setattr(command_ocp, 'check_full_witness', check)
    monkeypatch.setattr(command_ocp, 'export_reference', lambda *_: dict(path='fixture'))

    report = certify_witness(tmp_path, witness, tmp_path/'map.pgm',
                             tmp_path/'certification', margin=.125)

    assert report['status'] == expected
    assert report['required_margin_m'] == .125
    assert checked_margins == [.125]
    assert report['clearance_numerical_tolerance_m']==1.e-6
    assert report['rollout']['minimum_1ms_footprint_slack_m']==slack


@pytest.mark.parametrize("time_sectors", (1, 3))
def test_time_predictor_accepts_single_and_cyclic_timing_decisions(maps, time_sectors):
    from map_track import MapGrid
    root=Path(__file__).resolve().parents[2]
    function,_,_,digest=maps
    production_command_map(root,root/'build_task/command_ocp')
    count=6
    initial_x=np.zeros((21,count+1))
    initial_x[2]=np.linspace(0,2*np.pi,count+1)
    initial_x[3]=4.
    initial_u=np.vstack([np.zeros(count),np.full(count,.1)])
    image=np.full((90,90),255,dtype=np.uint8)
    grid=MapGrid(image,image>0,.05,np.zeros(2),0.,np.full((90,90),4.))
    opti,x,u,theta=command_problem(root,function,digest,initial_x,initial_u,
        1,grid,.05,1,time_predictor=True,time_sectors=time_sectors)
    assert theta.shape == (time_sectors, 1)
    before=float(opti.value(opti.f,opti.initial()))
    assert before==pytest.approx(.15)
    opti.set_initial(theta,[0.] + [1.] * (time_sectors - 1))
    after=float(opti.value(opti.f,opti.initial()))
    if time_sectors == 1:
        assert before - after == pytest.approx(count * .001)
    else:
        assert before - after == pytest.approx(.002 - .00005 * 2 / 3)
    assert opti.ng > 0
    with pytest.raises(ValueError,match='sector timing only'):
        command_problem(root,function,digest,initial_x,initial_u,
            1,grid,.05,1,time_predictor=False,time_sectors=3)
