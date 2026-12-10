"""Launches the capability. The image runs this same file, so a native
`ros2 launch` and the container start the same thing.

    ros2 launch microwave_pick microwave_pick.launch.py                          # with the orchestrator
    ros2 launch microwave_pick microwave_pick.launch.py use_orchestrator:=false  # standalone
    ros2 launch microwave_pick microwave_pick.launch.py use_orchestrator:=false allow_execute:=true  # attended
    ros2 launch microwave_pick microwave_pick.launch.py mock:=true               # no hardware
"""

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    flags = ("use_orchestrator", "true"), ("mock", "false"), ("allow_execute", "false")
    strings = ("mock_urdf", ""), ("ui_bridge_node_name", "ui_bridge_node")
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default) for name, default in flags + strings]
        + [
            Node(
                package="microwave_pick",
                executable="microwave_pick_node",
                output="screen",
                parameters=[{name: ParameterValue(LaunchConfiguration(name), value_type=bool)} for name, _ in flags]
                # arm.mock_urdf: the URDF make_sim() loads in mock runs ("" loads none)
                + [{"arm.mock_urdf": ParameterValue(LaunchConfiguration("mock_urdf"), value_type=str)}]
                + [{"ui_bridge_node_name": ParameterValue(LaunchConfiguration("ui_bridge_node_name"), value_type=str)}],
            ),
        ]
    )
