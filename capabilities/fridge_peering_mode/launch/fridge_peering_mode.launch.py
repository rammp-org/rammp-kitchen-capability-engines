"""Launches the capability. The image runs this same file, so a native
`ros2 launch` and the container start the same thing.

    L="ros2 launch fridge_peering_mode fridge_peering_mode.launch.py"
    $L                                 # with the orchestrator
    $L use_orchestrator:=false         # standalone
    $L mock:=true                      # no hardware
    $L allow_execute:=true             # the arm may move
    $L params_file:=$PWD/p.yaml        # any other parameters

A params file's top-level key is the node name, fridge_peering_mode; it overrides the
arguments above. It does not start joy_node: /joy comes from the robot's joystick node
(see docs/interface.md).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

BOOLS = (("use_orchestrator", "true"), ("mock", "false"), ("allow_execute", "false"))


def _node(context):
    params = [
        {name: ParameterValue(LaunchConfiguration(name), value_type=bool) for name, _ in BOOLS},
        # arm.mock_urdf: the URDF make_sim() loads in mock runs ("" loads none)
        {"arm.mock_urdf": ParameterValue(LaunchConfiguration("mock_urdf"), value_type=str)},
    ]
    path = LaunchConfiguration("params_file").perform(context)
    if path:
        params.append(path)  # later entries win: the file overrides the defaults above
    return [
        Node(
            package="fridge_peering_mode",
            executable="fridge_peering_mode_node",
            output="screen",
            parameters=params,
        )
    ]


def generate_launch_description():
    args = [*BOOLS, ("mock_urdf", ""), ("params_file", "")]
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default) for name, default in args]
        + [OpaqueFunction(function=_node)]
    )
