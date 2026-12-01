"""Check replay export without ROS or a recorded bag."""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "f1tenth_localization" / "util" / "export_odometry_replay.py"
EVALUATOR = ROOT / "tools" / "analysis" / "evaluate_mpc_bag.py"


def exporter_namespace():
    tree = ast.parse(EXPORTER.read_text())
    selected = ast.Module(body=[node for node in tree.body
                               if isinstance(node, ast.FunctionDef) or
                               (isinstance(node, ast.Assign) and any(
                                   isinstance(target, ast.Name) and target.id == "COLUMNS"
                                   for target in node.targets))], type_ignores=[])
    bag = SimpleNamespace(PLANT="plant", IMU="imu", GT="truth",
                          LEFT_ENCODER="left", RIGHT_ENCODER="right")
    scope = {"bag": bag, "math": math, "json": json, "Path": Path}
    rotation = next(node for node in ast.parse(EVALUATOR.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "roll_pitch_from_quaternion")
    exec(compile(ast.Module(body=[rotation], type_ignores=[]), str(EVALUATOR), "exec"), scope)
    bag.roll_pitch_from_quaternion = scope["roll_pitch_from_quaternion"]
    exec(compile(selected, str(EXPORTER), "exec"), scope)
    return scope


class OdometryReplayTests(unittest.TestCase):
    def test_exports_all_raw_motion_channels_from_the_imu(self):
        scope = exporter_namespace()
        data = {
            "plant": [{"stamp": 1.0, "stamp_ns": 1000000000,
                       "roll": 0.8, "pitch": 0.7, "roll_rate": 8.0, "pitch_rate": 9.0,
                       "steering_command": 0.1, "throttle_command": 0.2,
                       "steering_feedback": 0.05, "throttle_feedback": 0.15,
                       "actuator_feedback_valid": True, "u": 2.0},
                      {"stamp": 1.025, "stamp_ns": 1025000000,
                       "steering_command": 0.2, "throttle_command": 0.3,
                       "steering_feedback": 0.0, "throttle_feedback": 0.0,
                       "actuator_feedback_valid": False, "u": 2.0}],
            "imu": [{"stamp": 1.0, "ax": 1.0, "ay": 2.0, "az": 3.0,
                     "roll_rate": 0.4, "pitch_rate": 0.5, "yaw_rate": 0.6,
                     "orientation_yaw": 0.0,
                     "quaternion_x": 0.0, "quaternion_y": 0.0,
                     "quaternion_z": 0.0, "quaternion_w": 1.0}],
            "left": [{"stamp": 1.0, "angle": 0.3}],
            "right": [{"stamp": 1.0, "angle": 0.4}],
            "truth": [{"stamp": 1.0, "u": 2.1, "v": 0.01}],
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sensors.json"
            target = Path(directory) / "replay.csv"
            source.write_text(json.dumps(data))
            scope["export"](source, target)
            header, values, gap_values = target.read_text().splitlines()
        columns = header.split(",")
        row = dict(zip(columns, map(float, values.split(","))))
        self.assertEqual(len(columns), 24)
        self.assertEqual(columns[-6:-1], ["quaternion_x", "quaternion_y", "quaternion_z",
                                       "quaternion_w", "az"])
        self.assertEqual([row[key] for key in ("roll", "pitch", "roll_rate", "pitch_rate")],
                         [0.0, 0.0, 0.4, 0.5])
        self.assertEqual([row[key] for key in ("left", "right", "ax", "ay", "az")],
                         [0.3, 0.4, 1.0, 2.0, 3.0])
        self.assertEqual([row[key] for key in columns[-6:-1]], [0.0, 0.0, 0.0, 1.0, 3.0])
        gap = dict(zip(columns, map(float, gap_values.split(","))))
        self.assertEqual(row["motion_complete"], 1)
        self.assertEqual(gap["motion_complete"], 0)
        self.assertEqual(gap["steering_command"], 0.2)
        self.assertTrue(math.isnan(gap["truth_u"]))


if __name__ == "__main__":
    unittest.main()
