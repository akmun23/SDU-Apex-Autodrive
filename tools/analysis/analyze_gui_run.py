#!/usr/bin/env python3
"""Summarize one recorded GUI experiment bag as JSON (run inside the controller image).

    python3 analyze_gui_run.py BAG_DIR
Needs the team message types and the MCAP storage plugin (the competition image has both).
"""
import json
import sys
from collections import Counter

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

IMU = "/autodrive/roboracer_1/imu"


def main() -> int:
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=sys.argv[1], storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    imu, commands, diagnostics, laps, collisions, lap_times = [], [], [], [], [], []
    first = None
    while reader.has_next():
        topic, raw, t = reader.read_next()
        if topic not in (IMU, "/mpc/drive_command", "/mpc/diagnostics", "/autodrive/roboracer_1/lap_count",
                         "/autodrive/roboracer_1/collision_count", "/autodrive/roboracer_1/last_lap_time"):
            continue
        if topic == "/mpc/drive_command":
            commands.append(t * 1e-9)
            continue
        message = deserialize_message(raw, get_message(types[topic]))
        if topic == IMU:
            s = message.header.stamp
            q, w, a = message.orientation, message.angular_velocity, message.linear_acceleration
            imu.append((t * 1e-9, (t - (s.sec * 1e9 + s.nanosec)) * 1e-6,
                        (q.x, q.y, q.z, q.w, w.x, w.y, w.z, a.x, a.y, a.z)))
        elif topic == "/mpc/diagnostics":
            try:
                diagnostics.append((t * 1e-9, json.loads(message.data)))
            except json.JSONDecodeError:
                pass
        elif topic.endswith("lap_count"):
            laps.append((t * 1e-9, message.data))
        elif topic.endswith("collision_count"):
            collisions.append((t * 1e-9, message.data))
        else:
            lap_times.append((t * 1e-9, message.data))
    out = {"imu_messages": len(imu), "drive_commands": len(commands)}
    if imu:
        stamps = np.array([x[0] for x in imu]); ages = np.array([x[1] for x in imu])
        gaps = np.diff(stamps) * 1e3
        payload = np.array([x[2] for x in imu])
        out["imu_repeated_packet_share"] = round(float((np.abs(np.diff(payload, axis=0)).sum(axis=1) == 0).mean()), 3)
        out.update(imu_age_p50_ms=round(float(np.percentile(ages, 50)), 1),
                   imu_age_p95_ms=round(float(np.percentile(ages, 95)), 1),
                   imu_gaps_over_60ms=int((gaps > 60).sum()), imu_gap_max_ms=round(float(gaps.max()), 0))
    if laps:
        out["laps_completed"] = int(laps[-1][1] - laps[0][1])
    if collisions:
        out["collisions"] = int(collisions[-1][1] - collisions[0][1])
    scored = [v for _, v in lap_times if v > 1.0]
    if scored:
        out["last_lap_times_s"] = sorted(set(round(v, 3) for v in scored))[:12]
    if diagnostics:
        start = next((t for t, j in diagnostics if j.get("status") == "accepted_feasible"), diagnostics[0][0])
        window = [(t, j) for t, j in diagnostics if t >= start]
        run = 0
        for t, j in window:  # first streak of 30 consecutive rejected cycles = the car has left the corridor
            run = run + 1 if j.get("status") == "rejected_nonlinear_rollout" else 0
            if run >= 30:
                out["failure_at_s_after_start"] = round(t - start, 1)
                out["failure_stage"] = j.get("nonlinear_failure_stage")
                out["failure_reason"] = j.get("nonlinear_failure_reason")
                window = [(u, k) for u, k in window if u <= t - 29 / 40.0]  # statistics: the driving part only
                break
        seconds = max(1.0, window[-1][0] - window[0][0])
        status = Counter(j.get("status") for _, j in window)
        out["driving_time_s"] = round(seconds, 1)
        out["mpc_cycles_per_s"] = round(len(window) / seconds, 1)
        for name in ("accepted_feasible", "plan_continuation", "waiting_for_solver_budget",
                     "rejected_nonlinear_rollout", "rejected_solver", "rejected_input", "state_stale_wait"):
            out["mpc_" + name + "_share"] = round(status.get(name, 0) / len(window), 3)
        solves = [j["solve_us"] / 1000 for _, j in window if isinstance(j.get("solve_us"), (int, float))]
        if solves:
            out["solve_ms_p50"] = round(float(np.percentile(solves, 50)), 1)
            out["solve_ms_p95"] = round(float(np.percentile(solves, 95)), 1)
        iterations = [j.get("sqp_iterations_accepted") for _, j in window
                      if isinstance(j.get("sqp_iterations_accepted"), (int, float))]
        if iterations:
            out["sqp_iterations_accepted_mean"] = round(float(np.mean(iterations)), 2)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
