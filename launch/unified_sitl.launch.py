"""The unified controller flying an envelope scenario in SITL. PX4, Gazebo and
the uXRCE-DDS agent must already be running.

    ros2 launch tiltrotor_unified_control unified_sitl.launch.py scenario:=transition_c

The vehicle climbs to takeoff_alt from where it sits, then flies the scenario
(trajectory.h lists them). Extra controller parameters go in a yaml given as
params_file:=.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PACKAGE = 'tiltrotor_unified_control'


def _nodes(context):
    scenario = context.perform_substitution(LaunchConfiguration('scenario'))
    takeoff_alt = float(context.perform_substitution(LaunchConfiguration('takeoff_alt')))
    governor = context.perform_substitution(LaunchConfiguration('governor')) == 'true'
    params_file = context.perform_substitution(LaunchConfiguration('params_file'))
    ctrl_params = [params_file] if params_file else []
    nodes = [Node(package=PACKAGE, executable='unified_controller_node', name='unified_controller',
                  parameters=ctrl_params, output='screen')]
    if scenario == 'rc':
        # RC pilot mode: the sticks fly the unified controller (rc_pilot_node, tiltrotor_stsmc_landing;
        # docs/knowledge/rc-pilot-mode.md in the workspace).
        nodes.append(Node(package='tiltrotor_stsmc_landing', executable='rc_pilot_node', name='rc_pilot',
                          output='screen'))
    else:
        nodes.append(Node(package=PACKAGE, executable='envelope_trajectory_node', name='envelope_trajectory',
                          parameters=[{'scenario': scenario, 'takeoff_alt': takeoff_alt,
                                       'gov_enable': governor}],
                          output='screen'))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('scenario', default_value='hover',
                              description='Reference scenario (see trajectory.h), or rc (RC pilot mode).'),
        DeclareLaunchArgument('takeoff_alt', default_value='25.0',
                              description='Climb before the scenario [m].'),
        DeclareLaunchArgument('governor', default_value='true',
                              description='Reference governor on the scenario.'),
        DeclareLaunchArgument('params_file', default_value='',
                              description='Optional yaml of controller parameters.'),
        OpaqueFunction(function=_nodes),
    ])
