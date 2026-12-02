#!/usr/bin/env python3
"""Rewrite a recorded ROS 2 bag (db3 or MCAP) as one MCAP that Foxglove opens directly.

Every message is copied with its type definition embedded, so custom types such as
sdu_apex_msgs/DriveCommand are readable (a bare .db3 carries no definitions). A
/tf_static and /tf tree is added because the stack publishes none and Foxglove's 3D
panel needs one to place the lidar, odometry and pose:

    map -> odom -> base_link -> lidar / imu

map->odom is derived from /current_map_pose and /odom. The sensor mounting is the
vehicle's lidar offset (x 0.2733 m, z 0.096 m) from the rear axle.
Run inside the image: local/foxglove_bag.sh <bag directory> [output directory].
"""
import math
import sys
from pathlib import Path

import rosbag2_py
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from rclpy.serialization import deserialize_message, serialize_message
from tf2_msgs.msg import TFMessage

LIDAR_XYZ = (0.2733, 0.0, 0.096)


def pose_xyt(pose):
    q = pose.orientation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return pose.position.x, pose.position.y, yaw


def compose(a, b):
    ax, ay, at = a
    bx, by, bt = b
    c, s = math.cos(at), math.sin(at)
    return ax + c * bx - s * by, ay + s * bx + c * by, at + bt


def inverse(a):
    x, y, t = a
    c, s = math.cos(t), math.sin(t)
    return -(c * x + s * y), s * x - c * y, -t


def transform(stamp, parent, child, xyt, z=0.0):
    msg = TransformStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x, msg.transform.translation.y = xyt[0], xyt[1]
    msg.transform.translation.z = z
    msg.transform.rotation.z = math.sin(xyt[2] / 2)
    msg.transform.rotation.w = math.cos(xyt[2] / 2)
    return msg


def open_reader(path):
    storage = "mcap" if any(Path(path).glob("*.mcap")) else "sqlite3"
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=storage),
                rosbag2_py.ConverterOptions("", ""))
    return reader


def main(source, target):
    reader = open_reader(source)
    types = {t.name: t for t in reader.get_all_topics_and_types()}
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(target), storage_id="mcap",
                                          storage_preset_profile="zstd_fast"),
                rosbag2_py.ConverterOptions("", ""))
    for meta in types.values():
        writer.create_topic(meta)
    for name in ("/tf", "/tf_static"):
        writer.create_topic(rosbag2_py.TopicMetadata(
            name=name, type="tf2_msgs/msg/TFMessage", serialization_format="cdr"))
    first = True
    odom_pose = map_pose = map_to_odom = None
    while reader.has_next():
        topic, data, stamp_ns = reader.read_next()
        if first:
            static = TFMessage(transforms=[
                transform(Time(), "base_link", "lidar", (LIDAR_XYZ[0], LIDAR_XYZ[1], 0.0), LIDAR_XYZ[2]),
                transform(Time(), "base_link", "imu", (0.0, 0.0, 0.0))])
            writer.write("/tf_static", serialize_message(static), stamp_ns)
            first = False
        writer.write(topic, data, stamp_ns)
        if topic == "/odom":
            msg = deserialize_message(data, Odometry)
            odom_pose = pose_xyt(msg.pose.pose)
            frames = [transform(msg.header.stamp, "odom", "base_link", odom_pose)]
            if map_to_odom is not None:
                frames.insert(0, transform(msg.header.stamp, "map", "odom", map_to_odom))
            writer.write("/tf", serialize_message(TFMessage(transforms=frames)), stamp_ns)
        elif topic == "/current_map_pose" and odom_pose is not None:
            map_pose = pose_xyt(deserialize_message(data, PoseStamped).pose)
            map_to_odom = compose(map_pose, inverse(odom_pose))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
