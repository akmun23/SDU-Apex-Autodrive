"""Unit test of the bridge's once-per-second pipeline counters (no ROS, no Unity)."""
import ast
import base64
import gzip
import math
from pathlib import Path
import unittest

BRIDGE = (Path(__file__).resolve().parents[2] / "sdu_apex_autodrive" /
          "sdu_apex_autodrive" / "bridge_40hz.py")


def window_stats_class():
    tree = ast.parse(BRIDGE.read_text())
    chosen = ast.Module(body=[n for n in tree.body
                              if isinstance(n, ast.ClassDef) and n.name == "_WindowStats"],
                        type_ignores=[])
    scope = {"__annotations__": {}, "math": math, "gzip": gzip, "base64": base64}
    exec("from __future__ import annotations\n" + ast.unparse(chosen), scope)
    return scope["_WindowStats"]


def compressed_ranges(text, mtime=0):
    return base64.b64encode(gzip.compress(text.encode(), mtime=mtime)).decode()


def payload():
    return {"V1 Encoder Angles": "1 2", "V1 Orientation Quaternion": "0 0 0 1",
            "V1 Angular Velocity": "0 0 0", "V1 Linear Acceleration": "0 0 0",
            "V1 LIDAR Range Array": compressed_ranges("1\n2\n3")}


class WindowStatsTests(unittest.TestCase):
    def test_take_reports_the_window_and_starts_a_new_one(self):
        stats = window_stats_class()()
        stats.requests, stats.responses = 40, 13
        stats.sum["emit_ms"] = 20.0
        stats.sum["decode_ms"] = 26.0
        stats.note_max("pending_depth", 7)
        stats.note_max("pending_depth", 3)
        stats.last_response_ns = 123
        window = stats.take()
        self.assertEqual(window["requests"], 40)
        self.assertEqual(window["responses"], 13)
        self.assertEqual(window["pending_depth_max"], 7)
        self.assertEqual(window["emit_ms_mean"], 0.5)
        self.assertEqual(window["decode_ms_mean"], 2.0)
        again = stats.take()
        self.assertEqual((again["requests"], again["responses"]), (0, 0))
        self.assertNotIn("emit_ms_mean", again)
        self.assertEqual(stats.last_response_ns, 123)  # the gap spans windows

    def test_equal_payload_counts_cross_windows_and_reset_with_connection(self):
        stats = window_stats_class()()
        packet = payload()
        stats.note_payload(packet, 1_000_000_000)
        self.assertEqual(stats.take()["comparable_motion_packets"], 0)
        stats.note_payload(packet, 1_025_000_000)
        stats.note_payload(packet, 1_050_000_000)
        window = stats.take()
        self.assertEqual(window["comparable_motion_packets"], 2)
        self.assertEqual(window["motion_payload_equal_count"], 2)
        self.assertEqual(window["imu_payload_equal_count"], 2)
        self.assertEqual(window["encoder_pair_equal_count"], 2)
        self.assertEqual(window["motion_equal_run_max"], 2)
        self.assertEqual(window["time_since_motion_payload_changed_ms_max"], 50.0)
        self.assertEqual(window["lidar_payload_equal_count"], 2)
        stats.note_payload(packet, 1_075_000_000)
        window = stats.take()
        self.assertEqual(window["motion_equal_run_max"], 3)
        self.assertEqual(window["time_since_motion_payload_changed_ms_max"], 75.0)
        stats.reset()
        stats.note_payload(packet, 2_000_000_000)
        window = stats.take()
        self.assertEqual(window["comparable_motion_packets"], 0)
        self.assertEqual(window["comparable_lidar_packets"], 0)
        self.assertEqual(window["motion_equal_run_max"], 0)

    def test_each_motion_channel_changes_joint_equality(self):
        for key, length in (("V1 Encoder Angles", 2), ("V1 Orientation Quaternion", 4),
                            ("V1 Angular Velocity", 3), ("V1 Linear Acceleration", 3)):
            for index in range(length):
                with self.subTest(key=key, index=index):
                    stats = window_stats_class()()
                    packet = payload()
                    stats.note_payload(packet, 0)
                    values = packet[key].split()
                    values[index] = repr(float(values[index]) + 0.0001)
                    packet[key] = " ".join(values)
                    stats.note_payload(packet, 25_000_000)
                    window = stats.take()
                    self.assertEqual(window["motion_payload_equal_count"], 0)
                    self.assertEqual(window["comparable_motion_packets"], 1)
                    self.assertEqual(window["encoder_pair_equal_count"],
                                     0 if key == "V1 Encoder Angles" else 1)
                    self.assertEqual(window["imu_payload_equal_count"],
                                     1 if key == "V1 Encoder Angles" else 0)
                    self.assertEqual(window["lidar_payload_equal_count"], 1)
                    self.assertEqual(window["time_since_motion_payload_changed_ms_max"], 0)

    def test_lidar_compares_decoded_ranges_independently(self):
        stats = window_stats_class()()
        packet = payload()
        stats.note_payload(packet, 0)
        packet["V1 LIDAR Range Array"] = compressed_ranges("1.0\n2.00\n3", mtime=1)
        stats.note_payload(packet, 25_000_000)
        packet["V1 LIDAR Range Array"] = compressed_ranges("1\n2\n4")
        stats.note_payload(packet, 50_000_000)
        window = stats.take()
        self.assertEqual(window["lidar_payload_equal_count"], 1)
        self.assertEqual(window["comparable_lidar_packets"], 2)
        self.assertEqual(window["motion_payload_equal_count"], 2)

    def test_incomplete_and_nonfinite_payloads_do_not_enter_history(self):
        stats = window_stats_class()()
        stats.note_payload({}, 0)
        stats.note_payload(payload(), 25_000_000)
        for text in ("nan 0 0", "inf 0 0", "0 0"):
            packet = payload()
            packet["V1 Angular Velocity"] = text
            stats.note_payload(packet, 50_000_000)
        stats.note_payload(payload(), 75_000_000)
        window = stats.take()
        self.assertEqual(window["motion_payload_equal_count"], 1)
        self.assertEqual(window["comparable_motion_packets"], 1)
        self.assertEqual(window["time_since_motion_payload_changed_ms_max"], 50.0)
        self.assertEqual(window["comparable_lidar_packets"], 1)


if __name__ == "__main__":
    unittest.main()
