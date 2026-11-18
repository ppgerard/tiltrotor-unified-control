"""The unified controller flying the AprilTag landing guidance of the thesis
package (tiltrotor_stsmc_landing) in SITL, in place of its STSMC controller.
PX4, Gazebo, the uXRCE-DDS agent and a tag source must already be running.

    ros2 launch tiltrotor_unified_control landing_sitl.launch.py

The guidance, the relative-state EKF and the tag-loss supervisor are the thesis
package's; this package supplies only the controller (config/unified_landing.yaml).
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    guidance = os.path.join(get_package_share_directory('tiltrotor_stsmc_landing'),
                            'config', 'uav_parameters', 't2_param.yaml')
    controller = os.path.join(get_package_share_directory('tiltrotor_unified_control'),
                              'config', 'unified_landing.yaml')
    params_file = context.perform_substitution(LaunchConfiguration('params_file'))
    estimator = context.perform_substitution(LaunchConfiguration('estimator'))
    return [
        Node(package='tiltrotor_unified_control', executable='unified_controller_node',
             name='unified_controller',
             parameters=[controller] + ([params_file] if params_file else [])),
        Node(package='tiltrotor_stsmc_landing', executable='landing_trajectory_node',
             name='landing_trajectory_publisher',
             parameters=[guidance, {'landing_parameters.estimator': estimator}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('estimator', default_value='ekf',
                              description='Landing estimator: ekf, complementary or ekf_pose.'),
        DeclareLaunchArgument('params_file', default_value='',
                              description='Optional yaml of controller parameters, loaded last.'),
        OpaqueFunction(function=_nodes),
    ])
