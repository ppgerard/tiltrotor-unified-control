cmake_minimum_required(VERSION 3.8)
project(tiltrotor_unified_control)

# Optimised unless asked otherwise: without it one control cycle takes about 30 times longer (5 to 14 ms on a laptop) and the 100 Hz loop is lost.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(px4_msgs REQUIRED)

include_directories(include ${EIGEN3_INCLUDE_DIR})

# The controller: one law for hover, conversion and cruise, all nine actuators.
add_executable(unified_controller_node src/unified_controller_node.cpp)
ament_target_dependencies(unified_controller_node
  rclcpp px4_msgs std_msgs trajectory_msgs geometry_msgs Eigen3)

# The same reference flown by PX4's own VTOL stack (comparison baseline).
add_executable(px4_vtol_bridge_node src/px4_vtol_bridge_node.cpp)
ament_target_dependencies(px4_vtol_bridge_node rclcpp px4_msgs std_msgs trajectory_msgs Eigen3)

# Reference scenarios (hover to 22 m/s cruise), with the reference governor.
add_executable(envelope_trajectory_node src/envelope_trajectory_node.cpp)
ament_target_dependencies(envelope_trajectory_node
  rclcpp px4_msgs std_msgs trajectory_msgs geometry_msgs Eigen3)

# Offline tools, ROS-free: the 6-DOF simulator (unified_sim), the conversion
# corridor (unified_corridor) and the survivability map after actuator faults
# (unified_fault_envelope). Run them from the build directory.
add_executable(unified_sim test/unified_sim.cpp)
target_link_libraries(unified_sim Eigen3::Eigen)
add_executable(unified_corridor test/unified_corridor.cpp)
target_link_libraries(unified_corridor Eigen3::Eigen)
# Forces a faulted aircraft can make with its moments balanced (height-velocity bound).
add_executable(fault_force_set test/fault_force_set.cpp)
target_link_libraries(fault_force_set Eigen3::Eigen)
add_executable(unified_fault_envelope test/unified_fault_envelope.cpp)
target_link_libraries(unified_fault_envelope Eigen3::Eigen)

install(TARGETS
  unified_controller_node
  px4_vtol_bridge_node
  envelope_trajectory_node
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  foreach(_t headroom_test contact_mode_test output_guard_test dive_recovery_test wrap_angle_test)
    add_executable(${_t} test/${_t}.cpp)
    target_link_libraries(${_t} Eigen3::Eigen)
    add_test(NAME ${_t} COMMAND ${_t})
  endforeach()
endif()

ament_package()
