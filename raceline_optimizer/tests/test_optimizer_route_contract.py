"""Added map identity and actual gate checks, independent of solver internals."""
import hashlib
import json

import numpy as np
import pytest

from optimizer_route_contract import load_map_route, ordered_crossings, verify_native_trace
from track_optimizer import certify_selected_map_route


def ring(n, phase=.21):
    theta = np.linspace(phase, phase+2*np.pi, n)
    return 2*np.column_stack((np.cos(theta), np.sin(theta)))


def gates():
    return [[float(np.cos(a)), float(np.sin(a)), float(3*np.cos(a)), float(3*np.sin(a))]
            for a in 2*np.pi*np.arange(5)/5]


def route_file(tmp_path):
    p = tmp_path/'authorized.csv'
    np.savetxt(p, ring(91), delimiter=',', fmt='%.12g')
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_route_contract_pins_geometry_direction_and_gates(tmp_path):
    p, sha = route_file(tmp_path)
    a = load_map_route(p, sha, 'counterclockwise', gates())
    b = load_map_route(p, sha, 'clockwise', [g[2:]+g[:2] for g in gates()[::-1]])
    assert a.winding == 1 and b.winding == -1 and a.sha256 != b.sha256
    assert a.csv_sha256 == b.csv_sha256 == sha and len(a.xy) == 90
    with pytest.raises(ValueError, match='bytes differ'):
        load_map_route(p, '0'*64, 'counterclockwise', gates())
    with pytest.raises(ValueError, match='exact digest, direction'):
        load_map_route(p, sha, 'unity', gates())


def test_gates_measure_true_order_rotation_and_reverse():
    xy = ring(401)
    for offset in range(5):
        g = gates()[offset:]+gates()[:offset]
        events = ordered_crossings(xy, g)
        assert sorted(e['gate_index'] for e in events) == list(range(5))
    with pytest.raises(ValueError, match='reverse'):
        ordered_crossings(xy[::-1], gates())
    with pytest.raises(ValueError, match='exactly once'):
        ordered_crossings(.1*xy, gates())
    g = gates()
    with pytest.raises(ValueError, match='selected order'):
        ordered_crossings(xy, [g[0],g[2],g[1],g[3],g[4]])


def test_gates_fail_closed_on_finite_endpoint_or_skipped_phase():
    # Curve passes exactly along the boundary of each gate, not inside it.
    g = [[*a[:2], *((a[0]*2), (a[1]*2))] for a in gates()]
    xy = ring(301, phase=0.)
    with pytest.raises(ValueError):
        ordered_crossings(xy, g)
    with pytest.raises(ValueError, match='phase'):
        ordered_crossings(xy, gates())


def test_native_route_overlay_returns_no_witness_without_actual_gate_proof(tmp_path):
    p, sha = route_file(tmp_path)
    route = load_map_route(p, sha, 'counterclockwise', gates())
    expected = 30*25+1
    def fake_native(repo, path, map_path, output, **kwargs):
        output.mkdir()
        state = np.zeros((21,expected))
        state[:2] = ring(expected).T
        state[2] = np.linspace(0,2*np.pi,expected)
        if path.name.startswith('wrong'):
            state[:2] *= .1
        trace = output/'source_trace.npz'
        np.savez(trace, state=state, dt_s=.001, command_dt_s=.025)
        return dict(status='source_witness_passed', trial_lap_s=.75,
                    rollout=dict(source_trace=str(trace)))
    passed = certify_selected_map_route(fake_native, route, tmp_path, tmp_path/'seed',
                                       tmp_path/'map', tmp_path/'accepted')
    assert passed['status'] == 'source_witness_passed'
    assert passed['map_route_validation']['route_sha256'] == route.sha256
    proof = verify_native_trace(tmp_path/'accepted/source_trace.npz', route, expected)
    assert proof == passed['map_route_validation']
    rejected = certify_selected_map_route(fake_native, route, tmp_path, tmp_path/'wrong-seed',
                                         tmp_path/'map', tmp_path/'rejected')
    assert rejected['status'] == 'no_validated_witness'
    assert rejected['map_route_validation']['status'] == 'rejected'
    assert json.loads((tmp_path/'rejected/native_report.json').read_text())['status'] == 'source_witness_passed'
    assert json.loads((tmp_path/'rejected/report.json').read_text()) == rejected
