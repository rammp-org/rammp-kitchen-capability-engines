"""Launches the capability. The image runs this same file, so a native
`ros2 launch` and the container start the same thing.

    ros2 launch fridge_hook fridge_hook.launch.py                          # with the orchestrator
    ros2 launch fridge_hook fridge_hook.launch.py use_orchestrator:=false  # standalone
    ros2 launch fridge_hook fridge_hook.launch.py mock:=true               # no hardware
    ros2 launch fridge_hook fridge_hook.launch.py mock:=true mock_urdf:=/robot.urdf  # model for make_sim()
"""

from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    args = ("use_orchestrator", "true"), ("mock", "false")
    fragment = Path(get_package_share_directory("fridge_hook")) / "rammp-alternative.yaml"
    defaults = yaml.safe_load(fragment.read_text())["params"]
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default) for name, default in args]
        + [
            # arm.mock_urdf: the URDF make_sim() loads in mock runs ("" loads none)
            DeclareLaunchArgument("mock_urdf", default_value=""),
            Node(
                package="fridge_hook",
                name="fridge",
                executable="fridge_node",
                output="screen",
                parameters=[defaults]
                + [{name: ParameterValue(LaunchConfiguration(name), value_type=bool)} for name, _ in args]
                + [{"arm.mock_urdf": ParameterValue(LaunchConfiguration("mock_urdf"), value_type=str)}],
            ),
        ]
    )
