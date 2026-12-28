"""The unified (whole-envelope) controller on the real T2, outdoors with GNSS.

    ros2 launch tiltrotor_unified_control t2_unified_hw.launch.py scenario:=hover
    ros2 launch tiltrotor_unified_control t2_unified_hw.launch.py scenario:=slow_square controller:=px4vtol
    ros2 launch tiltrotor_unified_control t2_unified_hw.launch.py scenario:=landing      # AprilTag landing

Starts:
  unified_controller_node     the law (config/t2_unified_hw.yaml)   [controller:=unified]
                              controller:=indi: the paper's INDI baseline (+ config/t2_indi_baseline.yaml)
  px4_vtol_bridge_node        the same reference flown by PX4's VTOL stack [controller:=px4vtol]
  envelope_trajectory_node    the scenario, starting WHERE THE AIRCRAFT IS when offboard is engaged
                              (takeoff_alt 0): take off manually, hand over at altitude
  landing_trajectory_node     scenario:=landing: the thesis package's landing guidance, with its hardware parameters
                              (t2_hw_param.yaml, exp_params.yaml), the camera and detector (camera:=false if they
                              already run) and extrinsic_check_node. Take off manually, tag in view, hand over at
                              altitude. The STSMC flies the same landing with t2_hw.launch.py trajectory:=landing
                              controller_type:=stsmc, PX4 with trajectory:=px4_landing.
  ros2 bag record             the analysis topics (record:=true)

It does NOT start the uXRCE-DDS agent (that belongs to the link):
    MicroXRCEAgent serial --dev /dev/ttyAMA0 -b 921600     # or udp4 over Ethernet/USB

BEFORE THE FIRST FLIGHT: every [BENCH] value in t2_unified_hw.yaml, and the bench checks and the order
of test blocks in docs/FLIGHT_TEST_PLAN.md. Scenarios in flight-test order: hover,
slow_square, slow_circle, intermediate_c, then (block D, >= 30 m AGL, long field) transition_c,
cruise_turns_c. Never fly the original (non-_c) transition/fast/vmax references: their decelerations
cross the conversion corridor.
"""

import os
from datetime import datetime

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def _refuse_unsupported(context):
    if (context.perform_substitution(LaunchConfiguration('scenario')) == 'landing' and
            context.perform_substitution(LaunchConfiguration('controller')) != 'unified'):
        raise RuntimeError('scenario:=landing flies controller:=unified only; for the STSMC or PX4 use t2_hw.launch.py')


def generate_launch_description():
    share = get_package_share_directory('tiltrotor_unified_control')
    hw = os.path.join(share, 'config', 't2_unified_hw.yaml')
    indi = os.path.join(share, 'config', 't2_indi_baseline.yaml')
    hw_landing = os.path.join(share, 'config', 't2_unified_hw_landing.yaml')
    landing_share = get_package_share_directory('tiltrotor_stsmc_landing')
    guidance = [os.path.join(landing_share, 'config', 'exp', f) for f in ('t2_hw_param.yaml', 'exp_params.yaml')]
    camera_launch = os.path.join(get_package_share_directory('apriltag_ros'), 'launch', 'camera_36h11.launch.yml')

    stamp = datetime.now().strftime('_%Y%m%d_%H%M%S')   # ros2 bag refuses an existing folder: without it only the first flight is recorded

    scenario = LaunchConfiguration('scenario')
    controller = LaunchConfiguration('controller')
    governor = LaunchConfiguration('governor')
    record = LaunchConfiguration('record')
    status_topic = LaunchConfiguration('status_topic')

    args = [
        DeclareLaunchArgument('scenario', default_value='hover',
                              description='hover, slow_square, slow_circle, intermediate_c, transition_c, '
                                          'cruise_turns_c (corridor-feasible library only), or rc (RC '
                                          'pilot mode: the sticks fly the unified controller), or landing '
                                          '(the AprilTag landing; controller:=unified only)'),
        DeclareLaunchArgument('camera', default_value='true', description='scenario:=landing: start the camera and detector'),
        DeclareLaunchArgument('device', default_value='0', description='camera_ros device index'),
        DeclareLaunchArgument('estimator', default_value='ekf', description='Landing estimator that steers'),
        DeclareLaunchArgument('controller', default_value='unified',
                              description="unified, indi (the paper's INDI baseline, same node and guards), or px4vtol "
                                          "(PX4's own VTOL stack through the bridge)"),
        DeclareLaunchArgument('governor', default_value='true',
                              description='Reference governor (our layer L0; ignored for px4vtol)'),
        DeclareLaunchArgument('record', default_value='true', description='ros2 bag record the analysis topics'),
        DeclareLaunchArgument('status_topic', default_value='/fmu/out/vehicle_status_v1',
                              description='vehicle_status topic name of the flashed firmware'),
    ]
    is_landing = ["'", scenario, "' == 'landing'"]
    unified = IfCondition(PythonExpression(["'", controller, "' == 'unified' and '", scenario, "' != 'landing'"]))
    landing = IfCondition(PythonExpression(is_landing))
    with_camera = IfCondition(PythonExpression(is_landing + [" and '", LaunchConfiguration('camera'), "' == 'true'"]))
    baseline = IfCondition(PythonExpression(["'", controller, "' == 'indi' and '", scenario, "' != 'landing'"]))
    px4vtol = IfCondition(PythonExpression(["'", controller, "' == 'px4vtol' and '", scenario, "' != 'landing'"]))
    rc = IfCondition(PythonExpression(["'", scenario, "' == 'rc' and '", controller, "' != 'px4vtol'"]))
    envelope = IfCondition(PythonExpression(["'", scenario, "' not in ('rc', 'landing')"]))

    nodes = [
        Node(package='tiltrotor_unified_control', executable='unified_controller_node', name='unified_controller',
             parameters=[hw, {'status_topic': status_topic}], output='screen', condition=unified),
        Node(package='tiltrotor_unified_control', executable='unified_controller_node', name='unified_controller',
             parameters=[hw, indi, {'status_topic': status_topic}], output='screen', condition=baseline),
        Node(package='tiltrotor_unified_control', executable='px4_vtol_bridge_node', name='px4_vtol_bridge',
             parameters=[{'fw_speed': 12.0, 'mc_speed': 9.0}], output='screen', condition=px4vtol),
        Node(package='tiltrotor_unified_control', executable='envelope_trajectory_node', name='envelope_trajectory',
             parameters=[{'scenario': scenario, 'takeoff_alt': 0.0, 'restart_on_reengage': True, 'status_topic': status_topic,
                          'gov_enable': PythonExpression(["'", governor, "' == 'true' and '", controller,
                                                          "' != 'px4vtol'"]),
                          'gov_v_air_max': 22.0}],
             output='screen', condition=envelope),
        Node(package='tiltrotor_stsmc_landing', executable='rc_pilot_node', name='rc_pilot',
             parameters=[{'topics_names.status_topic': status_topic}], output='screen', condition=rc),
        Node(package='tiltrotor_unified_control', executable='unified_controller_node', name='unified_controller',
             parameters=[hw, hw_landing, {'status_topic': status_topic}], output='screen', condition=landing),
        IncludeLaunchDescription(AnyLaunchDescriptionSource(camera_launch),
                                 launch_arguments={'device': LaunchConfiguration('device')}.items(), condition=with_camera),
        Node(package='tiltrotor_stsmc_landing', executable='extrinsic_check_node', name='extrinsic_check',
             parameters=[guidance[0]], output='screen', condition=landing),
        Node(package='tiltrotor_stsmc_landing', executable='landing_trajectory_node', name='landing_trajectory_publisher',
             parameters=guidance + [{'landing_parameters.estimator': LaunchConfiguration('estimator'),
                                     'topics_names.status_topic': status_topic}], output='screen', condition=landing),
        ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '--regex', '/landing/.*|/apriltag/detections|/fmu/out/distance_sensor|'
                 '/fmu/out/vehicle_local_position.*|/fmu/out/vehicle_land_detected', '-o', 'unified_landing_guidance' + stamp],
            output='screen', condition=IfCondition(PythonExpression(is_landing + [" and '", record, "' == 'true'"]))),
        ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-o', ['unified_', scenario, '_', controller, stamp],
                 '/unified/diag', '/unified/reference_info', '/command/trajectory',
                 '/fmu/out/vehicle_odometry', '/fmu/out/sensor_combined', '/fmu/out/vehicle_angular_velocity',
                 '/fmu/in/actuator_motors', '/fmu/in/actuator_servos',
                 '/fmu/out/actuator_motors', '/fmu/out/actuator_servos',
                 '/fmu/out/vehicle_status_v1', '/fmu/out/vehicle_status', '/fmu/out/vtol_vehicle_status'],
            output='screen', condition=IfCondition(record)),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=_refuse_unsupported)] + nodes)
