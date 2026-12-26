# tiltrotor-unified-control

One flight controller for hover, conversion and cruise of a limited-tilt
tiltrotor without an airspeed sensor: the HeeWing T2 Cruza, whose two front
rotors tilt from 7° behind vertical to horizontal, flown by PX4 in offboard
direct-actuator mode. No flight modes, no tilt schedule. ROS 2 package
`tiltrotor_unified_control`.

## Structure

```
 reference ──> L0 reference governor (time-scales the reference to what is feasible)
                 │
                 v
              L1 translational law: super-twisting sliding mode + force observer
                 │  force demand
                 v
              L2 configuration (slow, ~0.3 s): attitude and the force the rotors
                 │  should supply, with a calibrated margin to their limits
                 v
              L3 attitude loop + one allocation of the total force and moment over
                 all nine actuators (3 rotors, 2 tilts, 4 control surfaces), each
                 actuator's dynamics inverted
                 │
                 v
           /fmu/in/actuator_motors, /fmu/in/actuator_servos
```

Air velocity is estimated without a pitot (`air_data.h`): the aerodynamic
model's residual against the measured acceleration, with force-bias and
thrust-scale states.

## Files

| File | Contents |
|---|---|
| `include/tiltrotor_unified_control/unified_controller.h` | the law (ROS-free) |
| `vehicle_model.h` | the T2's force and moment model (rotors, wing, surfaces, drag) |
| `config_solver.h` | L2: attitude and planned rotor force |
| `wrench_allocator.h` | L3 allocation, actuator dynamics inverted |
| `headroom.h` | the calibrated margin (adaptive conformal inference) |
| `air_data.h`, `velocity_debias.h` | air velocity without a pitot; PX4 velocity de-bias |
| `contact_mode.h` | ground contact detection for the observers |
| `reference_governor.h`, `trajectory.h` | L0 and the reference scenarios |
| `indi_nca_controller.h` | re-implemented unified INDI baseline (attitude as a virtual actuator) |
| `mpc_baseline.h` | re-implemented unified nonlinear MPC baseline (offline) |
| `fault_detector.h` | actuator fault detection and isolation, no actuator feedback |
| `fault_trim.h`, `survivable_band.h` | level trim with the remaining actuators; the airspeeds that keep one |
| `quadplane/` | the same law and the INDI baseline on a tilt-rotor quad-plane (offline) |
| `output_guard.h` | last checks before the actuators: non-finite commands, servo indices |
| `box_ls.h` | box-constrained least squares |
| `common/` | frame conversions, super-twisting step, effectiveness estimator |

Fault tolerance is off by default (`fdi_enable`).

## Nodes and launch files

| Executable | Role |
|---|---|
| `unified_controller_node` | the controller (`law:=1` runs the INDI baseline instead) |
| `envelope_trajectory_node` | the reference scenarios, with the governor |
| `px4_vtol_bridge_node` | the same reference flown by PX4's own VTOL stack |

```
ros2 launch tiltrotor_unified_control unified_sitl.launch.py scenario:=transition_c
ros2 launch tiltrotor_unified_control landing_sitl.launch.py     # AprilTag landing
ros2 launch tiltrotor_unified_control t2_unified_hw.launch.py scenario:=hover
```

The SITL launches start only the ROS nodes; PX4, Gazebo and the uXRCE-DDS agent
must already run. The landing launch uses the guidance of
[tiltrotor-stsmc-landing](https://github.com/ppgerard/tiltrotor-stsmc-landing),
which must be in the same workspace. Before any real flight, read
`docs/FLIGHT_TEST_PLAN.md`.

`scenario:=rc` in the SITL and hardware launches: the RC sticks fly the controller (`rc_pilot_node` of
tiltrotor-stsmc-landing).

Every parameter is declared with its default and a comment in `src/unified_controller_node.cpp`. The ones that decide a flight:

| Parameter | Default | Meaning |
|---|---|---|
| `law` | 0 | 0: the controller; 1: the INDI baseline |
| `headroom_mode` | 0 | margin to the actuator limits: 2 is the calibrated one, 0 the earlier heuristic reserve |
| `indi_classical`, `eff_theta` | false, 1.0 | incremental inner loop and the divisor of its gain |
| `act_delay_ms`, `sync_age_ref_ms`, `att_predict_ref_ms` | 0, 0, -1 (all off) | the loop delay and the age of the measurements (measure on the vehicle) |
| `air_engage` | false | offboard entered in flight: start at hover thrust. **Must be true on the vehicle**: without it the rotors go to idle |
| `stale_timeout_ms` | 0 (off) | lost odometry: stop commanding, PX4 takes over; lost reference: brake to a hold |
| `takeover_latch_ms` | 0 (off) | odometry lost for longer: stay out until the pilot has left offboard once (PX4 returns to offboard by itself) |

`config/t2_unified_hw.yaml` is the vehicle's configuration; its `[BENCH]` values must be measured first.

## Offline tools

Built with the package, ROS-free, run from the build directory:

```
unified_sim transition_c turb=1.0 wind=5,90 seed=1 plant=0   # 6-DOF simulation
unified_corridor tiltmin=-7                                  # conversion corridor
unified_fault_envelope                                       # airspeeds with a level trim after each fault
```

`unified_sim` lists its options at the top of `test/unified_sim.cpp`. It is
where the structure is developed (a run takes about a second), not a
substitute for SITL: its plant shares the controller's equations.

## Build and test

```
colcon build --packages-select tiltrotor_unified_control
colcon test --packages-select tiltrotor_unified_control && colcon test-result --verbose
```

## Simulation

Same setup as the thesis package: the T2 airframe in
[ppgerard/PX4-Autopilot](https://github.com/ppgerard/PX4-Autopilot) (branch
`vtol`), the T2 model and worlds in
[ppgerard/PX4-gazebo-models](https://github.com/ppgerard/PX4-gazebo-models),
and the aerodynamic plugin
[ppgerard/gz-body-aero](https://github.com/ppgerard/gz-body-aero).

## Licence

BSD 3-Clause, see `LICENSE`.
