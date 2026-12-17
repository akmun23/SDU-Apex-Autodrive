#!/usr/bin/env python3
"""Export recorded sensor epochs and Unity truth for odometry replay.

Usage (full recorder profile or cached read_bag() JSON):
    source /opt/ros/jazzy/setup.bash
    python3 f1tenth_localization/util/export_odometry_replay.py live_runs/RUN OUT.csv
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "trial_analysis"))
import analyze_trial_rosbag as bag  # noqa: E402

COLUMNS = ("stamp_ns left right ax ay yaw_rate yaw roll pitch roll_rate pitch_rate "
           "steering_command throttle_command steering_feedback_rad throttle_feedback "
           "truth_u truth_v_com logged_u quaternion_x quaternion_y quaternion_z quaternion_w az motion_complete").split()


def microseconds(message):
    return round(message["stamp"] * 1e6)


def export(run, out):
    data = (json.loads(Path(run).read_text()) if str(run).endswith(".json")
            else bag.read_bag(Path(run) / "run"))
    by_stamp = {topic: {microseconds(m): m for m in rows if "stamp" in m}
                for topic, rows in data.items()}
    plant = data[bag.PLANT]
    with open(out, "w") as f:
        f.write(",".join(COLUMNS) + "\n")
        for p in plant:
            key = microseconds(p)
            left = by_stamp[bag.LEFT_ENCODER].get(key)
            right = by_stamp[bag.RIGHT_ENCODER].get(key)
            imu = by_stamp[bag.IMU].get(key)
            truth = by_stamp.get(bag.GT, {}).get(key, {})
            complete = (left is not None and right is not None and imu is not None
                        and p["actuator_feedback_valid"])
            if not complete:
                left = right = {"angle": 0.0}
                imu = dict.fromkeys(("ax", "ay", "az", "yaw_rate", "orientation_yaw",
                                     "roll_rate", "pitch_rate", "quaternion_x",
                                     "quaternion_y", "quaternion_z"), 0.0)
                imu["quaternion_w"] = 1.0
            qx, qy, qz, qw = (imu["quaternion_" + axis] for axis in "xyzw")
            roll, pitch = bag.roll_pitch_from_quaternion(qx, qy, qz, qw)
            row = [p["stamp_ns"], left["angle"], right["angle"], imu["ax"], imu["ay"], imu["yaw_rate"],
                   imu["orientation_yaw"], roll, pitch, imu["roll_rate"], imu["pitch_rate"],
                   p["steering_command"], p["throttle_command"], p["steering_feedback"],
                   p["throttle_feedback"], truth.get("u", math.nan), truth.get("v", math.nan),
                   p["u"], imu["quaternion_x"],
                   imu["quaternion_y"], imu["quaternion_z"], imu["quaternion_w"], imu["az"], complete]
            f.write(",".join(repr(float(x)) if i else str(int(x)) for i, x in enumerate(row)) + "\n")


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
