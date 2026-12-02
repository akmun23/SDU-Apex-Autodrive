"""Smoke test run by build.sh inside the freshly built image.

Publishes real IMU, odometry and map-pose messages on the topics the stack uses
and requires both readiness gates to accept them, so a consumer that cannot read
what a producer publishes fails the build instead of the first simulator run.
"""
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

rclpy.init()
node = rclpy.create_node("readiness_smoke", enable_rosout=False)
publishers = [
    (node.create_publisher(Imu, "/autodrive/roboracer_1/imu", qos_profile_sensor_data), Imu),
    (node.create_publisher(Odometry, "/odom", qos_profile_sensor_data), Odometry),
    (node.create_publisher(PoseStamped, "/current_map_pose", qos_profile_sensor_data), PoseStamped),
]


def publish():
    stamp = node.get_clock().now().to_msg()
    for publisher, message_type in publishers:
        message = message_type()
        message.header.stamp = stamp
        orientation = message.pose.orientation if message_type is PoseStamped else (
            message.pose.pose.orientation if message_type is Odometry else message.orientation)
        orientation.w = 1.0
        publisher.publish(message)


node.create_timer(0.025, publish)
gates = [subprocess.Popen([sys.executable, "-m", "sdu_apex_autodrive.competition_readiness", phase])
         for phase in ("sensors", "pose")]
deadline = time.monotonic() + 20.0
while time.monotonic() < deadline and any(gate.poll() is None for gate in gates):
    rclpy.spin_once(node, timeout_sec=0.01)
for gate in gates:
    if gate.poll() is None:
        gate.kill()
codes = [gate.returncode for gate in gates]
print("readiness gates exit codes (sensors, pose):", codes)
sys.exit(0 if codes == [0, 0] else 1)
