import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "analysis" / "mpc_state_error.py"
SPEC = importlib.util.spec_from_file_location("mpc_state_error", SOURCE)
state = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(state)


def test_packet_association_rejects_mismatched_position():
    unity = [{"bag_time": 30., "x": 1., "y": 2., "z": 0.},
             {"bag_time": 30.025, "x": 2., "y": 2., "z": 0.}]
    ips = [{"bag_time": 30.024, "x": 3., "y": 2., "z": 0.},
           {"bag_time": 29.999, "x": 1., "y": 2., "z": 0.}]
    _, errors, valid = state.paired_ips(ips, unity)
    np.testing.assert_array_equal(valid, [True, False])
    np.testing.assert_allclose(errors, [0., 1.])


def test_path_pose_round_trip_across_lap_line():
    track = state.PathFrame(SOURCE.parents[2] /
                           "f1tenth_planning/trajectories/competition/raceline.csv")
    station = np.asarray([.012, track.length - .015, 14.2, 34.])
    lateral = np.asarray([.025, -.023, .04, -.04])
    pose = track.world_pose(station, lateral, np.zeros(4))
    recovered, _, valid = track.project(pose)
    assert valid.all()
    np.testing.assert_allclose(recovered, station, atol=1e-8)


def test_blend_transports_through_local_odom_and_wraps_heading():
    odom = {10: np.array([0., 0., 0.]), 20: np.array([1., 0., 0.])}
    anchors = [{"stamp_ns": 10, "x": 0., "y": 0., "yaw": np.pi},
               {"stamp_ns": 20, "x": -.98, "y": .10, "yaw": -np.pi + .1}]
    blend = state.map_blend(anchors, odom, gain=.2, reset_m=.3)
    np.testing.assert_allclose(blend[20][:2], [-.996, .02], atol=1e-12)
    np.testing.assert_allclose(state.wrap(blend[20][2]), -np.pi + .02)


def test_passes_keep_signed_bias_and_scored_clearance():
    result = state.summarize_passes({
        "lap": np.array([2, 2, 3]),
        "lap_position_m": np.array([17.6, 18.5, 33.5]),
        "truth_clearance_m": np.array([.03, .04, .05]),
        "mpc_clearance_m": np.array([.02, .04, .03]),
        "replay_mpc_clearance_m": np.array([np.nan, np.nan, .05]),
        "next_packet_r_error": np.array([-.02, .04, np.nan]),
    })
    hairpin, chicane = result
    assert hairpin["lap"] == 2 and hairpin["minimum_clearance_m"] == .03
    assert hairpin["minimum_clearance"] == {
        "truth_clearance_m": .03, "mpc_clearance_m": .02, "replay_mpc_clearance_m": None,
    }
    assert hairpin["channels"]["next_packet_r_error"]["bias"] == .01
    assert chicane["channels"]["next_packet_r_error"] is None


def test_half_meter_profile_uses_truth_station_and_reports_estimate():
    profile, = state.summarize_profile({
        "lap": np.array([1, 2, 2]),
        "lap_position_m": np.array([17.6, 18.01, 18.4]),
        "truth_clearance_m": np.array([.01, .08, .05]),
        "mpc_ey_m": np.array([.04, .01, .02]),
        "mpc_pose_along_error": np.array([.03, .01, .02]),
    })
    assert profile["start_m"] == 18.
    assert profile["minimum_clearance"]["truth_clearance_m"] == .05
    assert profile["channels"]["mpc_ey_m"]["bias"] == .015
    assert profile["channels"]["mpc_pose_along_error"]["bias"] == .015


def test_packet_span_uses_travel_and_flags_stationary_intervals(monkeypatch):
    monkeypatch.setitem(sys.modules, "mpc_state_error", state)
    spec = importlib.util.spec_from_file_location("mpc_batch_trace", SOURCE.with_name("mpc_batch_trace.py"))
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    stamps = np.arange(4, dtype=np.int64) * 25_000_000
    poses = np.column_stack(([0., .06, .15, .225], np.zeros((2, 4)).T))
    velocity = np.tile([3., 0.], (4, 1))
    spans, resolved = export.packet_spans(stamps, poses, velocity)
    np.testing.assert_array_equal(spans, [20, 30, 25])
    assert resolved.all()
    spans, resolved = export.packet_spans(stamps, np.zeros_like(poses), np.zeros_like(velocity))
    np.testing.assert_array_equal(spans, [25, 25, 25])
    assert not resolved.any()
    np.testing.assert_allclose(export.solve_budget_ms(22., 18.84, 18740.), 21.9)
    assert export.solve_budget_ms(22., 18., 19000.) == 22.
    assert export.solve_budget_ms(None, 18., 18000.) is None


def test_tracking_scatter_aligns_samples_and_ignores_partial_laps():
    first = np.arange(.05, 2., .2)
    second = first + .04
    profile = state.station_tracking_scatter({
        "lap": np.repeat([2, 3, 4], [len(first), len(second), 3]),
        "lap_position_m": np.r_[first, second, first[:3]],
        "truth_ey_m": np.r_[first * .2 - .01, second * .2 + .01, [1.] * 3],
    }, 2.)
    for row in profile:
        result = row["truth_ey_at_station_m"]
        assert result["n"] == 2
        np.testing.assert_allclose(result["bias"], .2 * (row["start_m"] + .25))
        np.testing.assert_allclose(result["rms"] ** 2 - result["bias"] ** 2, .01 ** 2)


def test_hairpin_gate_uses_scored_lap_minima_and_reserve(tmp_path):
    track = state.PathFrame(SOURCE.parents[2] /
                           "f1tenth_planning/trajectories/competition/raceline.csv")
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    report = {"per_official_lap_tracking": [
        {"bag_receipt_end_s": 10 * lap} for lap in range(1, 12)], "summary": {}}
    (analysis / "report.json").write_text(json.dumps(report))
    records = []
    for lap in range(11):
        for i, (position, margin) in enumerate(((15., .063), (20., .077), (21., .001))):
            records.append({
                "bag_receipt_epoch_s": 10 * lap + i + 1,
                "payload": {"progress_m": state.LAP_LINE_M + position,
                            "solver": {"physical_minimum_corner_clearance_m": margin,
                                       "desired_clearance_reserve_satisfied": lap > 0}},
            })
    diagnostics = analysis / "diag.jsonl"
    diagnostics.write_text("\n".join(map(json.dumps, records)))
    result = state.hairpin_gate(tmp_path, track)
    assert result["passed"]
    assert result["scored_plans"] == 20
    assert result["median_minimum_physical_clearance_m"] == .063
    assert result["desired_clearance_reserve_share"] == 1.
    records[-2]["payload"]["solver"]["desired_clearance_reserve_satisfied"] = False
    diagnostics.write_text("\n".join(map(json.dumps, records)))
    assert not state.hairpin_gate(tmp_path, track)["passed"]
