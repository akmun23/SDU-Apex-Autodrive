#!/usr/bin/env python3
"""Export a bag's packet spans, callback timing and map anchor residuals."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from mpc_state_error import POSE, PathFrame, channels, interpolated_pose, rotate, wrap


def packet_spans(stamps, poses, body_velocity):
    """Infer moving-packet spans from the rear axle chord and endpoint twist."""
    yaw = poses[:-1, 2] + .5 * wrap(np.diff(poses[:, 2]))
    velocity = rotate(.5 * (body_velocity[1:] + body_velocity[:-1]), yaw)
    squared_speed = np.sum(velocity ** 2, axis=1)
    chord = np.diff(poses[:, :2], axis=0)
    request_ms = np.diff(stamps) * 1e-6
    duration_ms = np.divide(1000 * np.sum(chord * velocity, axis=1), squared_speed,
                            out=request_ms.copy(), where=squared_speed >= .8 ** 2)
    ticks = 5 * np.rint(duration_ms / 5)
    resolved = (squared_speed >= .8 ** 2) & (np.abs(ticks - duration_ms) <= 1.5)
    spans = np.where(resolved, ticks, 5 * np.rint(request_ms / 5)).astype(int)
    return spans, resolved


def solve_budget_ms(budget, gate, solve_us):
    if budget is None or solve_us is None:
        return None
    return max(0., budget - max(0., gate - solve_us / 1000.))


def export(run, world_to_map, track):
    import evaluate_mpc_bag as bag

    data = bag.read_bag(run / "run", {
        bag.GT, bag.AMCL_POSE, bag.ODOM, bag.BRIDGE_TIMING, bag.COLLISION,
    })
    requests = {row["json"].get("bridge_request_ros_stamp_ns"): row["json"]
                for row in data[bag.BRIDGE_TIMING]}
    pose_rows = sorted((row for row in data[bag.GT] if row["stamp_ns"] in requests),
                       key=lambda row: row["stamp_ns"])
    collision = next((row["bag_time"] for row in data[bag.COLLISION] if row["value"] > 0), None)
    if collision is not None:
        pose_rows = [row for row in pose_rows if row["bag_time"] < collision]
    stamps = np.array([row["stamp_ns"] for row in pose_rows], dtype=np.int64)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError(f"{run}: expected ordered, unique bridge packet epochs")
    poses = channels(pose_rows, POSE)
    poses[:, :2] = rotate(poses[:, :2], world_to_map[2]) + world_to_map[:2]
    poses[:, 2] = wrap(poses[:, 2] + world_to_map[2])
    velocity = channels(pose_rows, ("u", "v"))
    velocity[:, 1] -= bag.COM_TO_REAR_AXLE_M * np.array([row["r"] for row in pose_rows])
    spans, resolved = packet_spans(stamps, poses, velocity)
    origin = int(stamps[0])

    def relative_ms(epoch_ns):
        return (int(epoch_ns) - origin) / 1e6

    solves = {}
    initial = None
    with (run / "analysis/diag.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)["payload"]
            if initial is None and row.get("status") == "accepted_feasible":
                initial = {key: row.get(key) for key in ("state", "plant_internal_state",
                    "plant_state_flags", "progress_m", "candidate_command_stamp_ns", "nominal_controls")}
            prediction = row.get("control_time_prediction", {})
            source = prediction.get("plant_source_stamp_ns")
            control = row.get("control_ros_stamp_ns")
            gate = row.get("publication_gate_elapsed_ms")
            solve = row.get("solve_us")
            budget = row.get("end_to_end_cycle_budget_ms")
            if source and control and gate is not None and gate > 0.:
                # Elapsed gate time measures work done, not the available
                # deadline. Subtract the measured non-solve overhead from
                # the configured budget; the cycle deducts its publication
                # reserve from this deadline itself.
                remaining = solve_budget_ms(budget, gate, solve)
                solves[source] = (relative_ms(control) - relative_ms(source), gate, remaining)
    covered = set(row["stamp_ns"] for row in data[bag.ODOM])
    packets = []
    for epoch, span in zip(stamps, np.r_[0, spans]):
        request = requests[epoch]
        rtt = (request["bridge_arrival_monotonic_ns"] - request["request_monotonic_ns"]) / 1e6
        age, gate, budget = solves.get(epoch, (rtt, None, None))
        packets.append({"ms": round(relative_ms(epoch)), "span": int(span),
                        "receipt_ms": max(0, round(age)), "rtt_ms": rtt,
                        "gate_elapsed_ms": gate, "solve_budget_ms": budget,
                        "observed": bool(epoch in covered)})

    anchors = []
    anchor_truth = []
    for anchor in data[bag.AMCL_POSE]:
        stamp = anchor["stamp_ns"]
        if not stamps[0] <= stamp <= stamps[-1]:
            continue
        truth = interpolated_pose(stamps, poses, stamp)
        anchor_truth.append(truth)
        residual = rotate(np.array([anchor["x"], anchor["y"]]) - truth[:2], -truth[2])
        receipt_ms = round(relative_ms(round(anchor["bag_time"] * 1e9)))
        anchors.append({"source_ms": relative_ms(stamp), "receipt_ms": receipt_ms,
                        "body_error": [*residual, float(wrap(anchor["yaw"] - truth[2]))]})
    if not anchors:
        raise ValueError(f"{run}: no recorded map anchors in packet interval")
    station, _, _ = track.project(np.asarray(anchor_truth))
    progress = np.unwrap(station * (2 * np.pi / track.length)) * (track.length / (2 * np.pi))
    for row, s in zip(anchors, progress):
        row["progress"] = float(s)
    config = yaml.safe_load((run / "mpc_parameters.yaml").read_text())["/**"]["ros__parameters"]
    overlay = run / "mpc_overlay.yaml"
    if overlay.is_file():
        from write_run_manifest import validate_mpc_overlay
        validate_mpc_overlay(overlay)
        for node in yaml.safe_load(overlay.read_text()).values():
            config.update(node["ros__parameters"])
    return {"run": run.name, "resolved_moving_spans": int(resolved.sum()), "mpc_configuration": config,
            "initial": initial,
            "packets": packets, "anchors": anchors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--world-to-map", nargs=3, type=float, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trace = export(args.run, args.world_to_map, PathFrame(args.trajectory))
    args.output.write_text(json.dumps(trace, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
