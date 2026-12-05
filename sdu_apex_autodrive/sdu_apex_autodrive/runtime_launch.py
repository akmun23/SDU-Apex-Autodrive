"""Shared ROS node declarations for the racing and mapping launches."""

from launch_ros.actions import ComposableNodeContainer, LifecycleNode, Node
from launch_ros.descriptions import ComposableNode


def bridge_node(**options):
    return Node(package="sdu_apex_autodrive", executable="autodrive_bridge_40hz",
                name="autodrive_bridge", output="screen", **options)


def odometry_node(parameters, **options):
    return Node(package="f1tenth_localization", executable="sensor_odometry_node",
                name="sensor_odometry", output="screen", parameters=parameters,
                **options)


def actuator_node(parameters, **options):
    return Node(package="sdu_apex_autodrive", executable="actuator_interface",
                name="autodrive_actuator_interface", output="screen",
                parameters=parameters, **options)


def localization_nodes(map_path, ekf_parameters, amcl_parameters, *,
                       amcl_remappings=None, **options):
    ekf = Node(package="f1tenth_localization", executable="ekf_localization_node",
               name="ekf_localization", output="screen", parameters=ekf_parameters,
               **options)
    map_server = LifecycleNode(package="nav2_map_server", executable="map_server",
                               name="map_server", namespace="", output="screen",
                               parameters=[{"yaml_filename": map_path}], **options)
    lifecycle = Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                     name="lifecycle_manager_map", output="screen",
                     parameters=[{"autostart": True, "node_names": ["map_server"]}],
                     **options)
    remaps = {"remappings": amcl_remappings} if amcl_remappings is not None else {}
    amcl = Node(package="f1tenth_localization", executable="gpu_amcl_cpp_node",
                name="gpu_amcl_cpp", output="screen", parameters=amcl_parameters,
                **remaps, **options)
    return ekf, map_server, lifecycle, amcl


def mpc_container(parameters, cpu_prefix, **options):
    component = ComposableNode(
        package="f1tenth_mpc", plugin="f1tenth_mpc::MpcControllerNode",
        name="mpc_controller_node", parameters=parameters,
        remappings=[("odom", "/odom"), ("pose", "/current_map_pose")],
    )
    return ComposableNodeContainer(
        name="controller_container", namespace="", package="rclcpp_components",
        executable="component_container_mt", output="screen",
        arguments=["--ros-args", "-p", "thread_num:=4"],
        composable_node_descriptions=[component], prefix=cpu_prefix, **options,
    )
