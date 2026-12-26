# T2 flight tests for the unified controller (8 Oct 2026; revised 16 Nov 2026 for the reframed paper)

Purpose: validate, on the real aircraft, the claims the paper makes in simulation, safely and in an
order where every step can only fail in ways the previous step already ruled out.
Status: hardware launch `t2_unified_hw.launch.py` and config `config/t2_unified_hw.yaml` exist; the
config was brought to the paper's frozen controller on 16 Nov (arm `pap` of the Gazebo campaign mc12:
calibrated headroom, wing-borne split, incremental inner loop with a modelled loop delay, contact mode),
with eff_theta 1.3 for the first flights. The values marked [BENCH] must be measured on the aircraft
before the first flight.

## 0. What the flights must show (one test block per claim of the paper)
| claim (paper section) | block | minimum data |
|---|---|---|
| the unified law hovers and flies slowly in natural wind, against PX4 on the same day | A, B, C | 4 interleaved repetitions each |
| inner loop on a real link: stable with the MEASURED loop delay and eff_theta; no pitch/roll oscillation | A | 60 s hover at eff_theta 1.3, then 1.15, then 1.0 |
| contact mode: no false contact in flight, contact declared at touchdown and lift-off | A, E | every flight (the node logs episodes) |
| pitot-free air data: the wind estimate against a ground anemometer / PX4's own wind estimate | B, C, D | every flight |
| calibrated headroom: measured exceedance and violation rates against eps on the REAL aircraft | B, C, D | >= 10 min of airborne time in wind |
| unified flight through the transition, no mode switch, both directions | D | 3 transitions out and back |
| the conversion corridor: a back-transition INSIDE it is uneventful; its edge is where the model says | D | decelerations of 40, 30, 24 s from 16 m/s |
| precision landing (thesis use case): unified against the thesis STSMC | E | >= 5 each, interleaved |

## 1. Bench checks (props OFF, aircraft restrained) -- go/no-go for everything
1. **Rotor spin directions** [BENCH]. PX4's dump says rotor 0 (front right) CCW, rotor 1 (front left)
   CW, rotor 2 (tail) **CW**; the SITL/unified model has the tail **CCW**. Spin each motor at low
   throttle (PX4 actuator test), record its direction, and set `rotor_spin` accordingly
   (+1 CCW seen from above). A wrong sign inverts the yaw allocation (log_20).
2. **Motor order**: actuator test Motor1/2/3 must move rotor 0 (front right), 1 (front left), 2 (tail)
   (PWM_MAIN_FUNC8=101, 7=102, 3=103 on the 1 Sep dump).
3. **Tilt servos** [BENCH]: in offboard direct-actuator mode the normalised command maps linearly to
   PWM_MAIN_MIN..MAX of the output (CA_SV_TL*_MINA is bypassed). With an inclinometer, record the nacelle
   angle at control -1, 0, +1 for Servo4 (rotor 0, MAIN6, reversed, 1000-1875 us) and Servo5 (rotor 1,
   MAIN5, 1150-2025 us); set `tilt0_min_deg/max_deg`, `tilt1_min_deg/max_deg`, `servo_sign_tilt*` so that
   the commanded angle equals the measured one (+-1 deg), and `model_tilt_min_deg` to the smaller
   backward stop (-5 deg expected).
4. **Surfaces** [BENCH]: single-channel aileron on Servo1 (MAIN1, reversed), elevator Servo2 (MAIN2),
   rudder Servo3 (MAIN4, reversed). Measure the deflection at +-1 and the sign convention against the
   model (positive elevator = trailing edge UP? -- check vehicle_model.h): set `surface_travel_*_deg`,
   `servo_sign_*`, `servo_ail_r -1`.
5. **Mass and CG**: weigh the flight configuration (2.387 kg on 1 Sep, battery included) -> `model_mass`;
   check CG at the model's reference (balance point).
6. **Link rate**: with the full stack running on the ground, `ros2 topic hz` both ways:
   vehicle_odometry, sensor_combined, vehicle_angular_velocity (in), actuator_motors/servos (out) must
   all hold 100 Hz; odometry age (the node logs it) < 30 ms. TELEM2 at 921600 is tight for this; prefer
   USB/Ethernet to the companion computer.
7. **Loop delay** [BENCH] -- go/no-go. With the incremental inner loop the delay between a command and its
   effect in the MEASURED acceleration is part of the model (16 Nov: offline, modelling 10 ms that are not
   there is free; not modelling 10 ms that are there costs perturbed plants up to 2.7x their path error).
   It has three parts: the link (below), one PWM frame, and PX4's gyro (IMU_GYRO_CUTOFF) and derivative
   (IMU_DGYRO_CUTOFF) filters, about 1/(2 pi f_c) each -- read both parameters and add them. Offline (9 Oct), an UNMODELLED 10 ms of delay
   between the node's command and the actuators departs 2 of 12 perturbed plants at 22 m/s (433 cm) and
   one strong-wind cell; modelling it (`act_delay_ms`) restores all of them (7.5 cm), over-modelling by
   10 ms costs ~1 cm, and 20 ms against a 10 ms model fails 14 of 48 plant cells. Measure it: record
   /fmu/in/actuator_motors (receive time) and /fmu/out/actuator_motors (PX4 timestamp, time-synced) with
   tools/imu_noise_record.py and cross-correlate (SITL: 0-4 ms). Add the ESC/servo PWM output latency
   (one PWM frame, 2.5-20 ms depending on the output rate -- check PWM_MAIN_TIM*). Set `act_delay_ms` to
   the total (it is applied in whole 10 ms controller periods, nearest). Do not fly the transition (block D) with a
   measured total above 20 ms without first re-running the offline delay sweep at that value.
7b. **Measurement age and latency bursts** [BENCH] -- go/no-go. The node logs, every 20 s, the age of the IMU
   sample it uses ("IMU age over 2000 cycles: median, p99, max"). Run the FULL stack on the bench (props off,
   companion computer, link, recorder, camera if fitted) for 10 minutes and collect those lines. Set
   `sync_age_ref_ms` to the largest p99 seen (Gazebo: 20-25 ms). Offline (17 Nov, xpl/v28), a 1.5 s burst of
   60 ms extra latency fails the increment in 67 of 126 runs WITHOUT this synchronisation and 3 with it (80 ms:
   96 -> 18). Go/no-go: (a) `sync_age_ref_ms` set from this measurement, never left at 0; (b) over the 10
   minutes, no burst above 80 ms -- if the max exceeds 80 ms even once, fix the link before flying (TELEM2
   at 921600 baud is the prime suspect; USB/Ethernet to the companion computer), because synchronisation
   cannot make information that arrives 100 ms late current. Repeat (b) with the props on and the motors
   at hover throttle (restrained): ESC noise and CPU load change the link.
   ALSO the STATE (odometry) age, which sets `att_predict_ref_ms`: since 27 Nov the node logs it the same way
   ("State age over 2000 cycles: median, p99, max"); `tools/bench_age_summary.py <node log>` reads both kinds of
   line over the 10 minutes and prints the two settings and the burst go/no-go. Set `att_predict_ref_ms` to its p99 (Gazebo mc13: p50 17, p90 24, p99 35 ms). Why (18 Nov, Gazebo mc13 +
   xpl/v29): with synchronisation alone, two +50 ms bursts still failed 3 of 14 strong-wind flights, all in
   forward flight, each starting with a 34-51 deg pitch excursion -- the attitude loop runs on the stale
   attitude, and its delay margin (linear model, 25 ms nominal delay) is 59 ms in hover but only 34 ms
   wing-borne. Attitude prediction cut offline burst failures 63 -> 20 of 378; Gazebo result: unified_mc14.
   `delay_clamp_max` (0.15) may be set: it removes a discontinuity in the position prediction, but in the
   Gazebo 2x2 it changed nothing measurable (it is not a remedy). Tightened go/no-go (b'): if the link's
   bursts ever exceed the p99 by more than ~30 ms in forward flight conditions, do not fly the wing-borne
   envelope until the link is fixed -- that is the measured wing-borne delay margin, not the hover one.
8. **Direction test, props off, offboard armed (kill switch in hand)**: tilt the aircraft by hand
   nose-down / right-wing-down and confirm the commanded surfaces and tilts oppose the motion.
9. **Rangefinder with no return** [BENCH] -- go/no-go for contact mode. Point the TFmini-S at open sky (or
   beyond 12 m) and `ros2 topic echo /fmu/out/distance_sensor`: note current_distance, min/max_distance and
   signal_quality. The contact guard reads a non-finite value or one under min_distance as a SILENT beam
   (near the ground only if the odometry agrees) and one over max_distance as out of range. If the driver
   reports something else with no return (0, the last value, max exactly), tell the node before flying:
   a silent beam read as "near the ground" declared contact in free flight at 25 m in Gazebo (16 Nov).
10. **Contact hull** [BENCH]: measure the lowest points that can touch the ground (skids, wingtips, tail) in
   body axes and set `contact_box_centre` / `contact_box_size` (the simulator's box is 2.144 m wide, the
   real span 1.20 m) and `rangefinder_offset`.

## 2. Safety configuration
- Safety pilot with a mode switch to PX4 Position/VTOL modes and a motor kill on a switch. The mode switch is
  the way out of offboard: with COM_RC_OVERRIDE 1 (auto modes only) moving the sticks does not leave it.
  Offboard loss -> COM_OBL_RC_ACT (Position) after COM_OF_LOSS_T 0.3 s. RC loss -> Land (NAV_RCL_ACT 3). No
  geofence (workspace decision 0018).
- Take off and land MANUALLY (or with PX4) for blocks A-C; hand over to offboard at altitude.
  **`air_engage` must be true** (it is in the hardware config). Without it the node engages as on the pad, with
  the rotors at idle: in simulation the aircraft dropped 1.0 m at both handovers of the 6 Dec RC-pilot check.
  GO/NO-GO: a simulated handover at altitude with this exact configuration loses less than 0.2 m. First real
  handover at 10 m or higher, in hover, no wind.
- Late or lost measurements. `late_hold_ms` (60): the last command is held, because the law must not run on a measurement that no
  longer moves. `stale_timeout_ms` (250): the node stops commanding and asks PX4 for Position mode (`position_mode_on_loss`); if
  that request does not get through either, PX4 takes over after COM_OF_LOSS_T. Position was then chosen by command: to fly
  offboard again, move the mode switch out of offboard and back. When the reference stops, the node brakes it to a hold. This
  limits the damage of a lost link and does not replace the link check (1.6).
- `takeover_latch_ms`: PX4 keeps "offboard" as the pilot's mode after a link loss and returns to it by itself when the
  link comes back. With the latch (which also covers a computer that froze) the controller stays out until the mode switch has left offboard for at least half a second
  (vehicle_status comes at 5 Hz); then offboard can be selected again. GO/NO-GO: simulated once with this configuration.
- Transitions (block D) at >= 30 m AGL, into the wind, with the field long enough for the corridor
  deceleration (24 s from 16 m/s ~ 190 m of track).
- Abort criteria (pilot takes over): attitude > 35 deg, altitude loss > 5 m, any oscillation, tracking
  error > 3 m, link stalls (odometry age > 50 ms).

## 3. Test blocks
Launch: `ros2 launch tiltrotor_unified_control t2_unified_hw.launch.py scenario:=<name> [controller:=px4vtol] (scenario:=rc: RC pilot mode)`
(config `config/t2_unified_hw.yaml`, every [BENCH] value filled first). The scenario starts where the
aircraft is when offboard engages (takeoff_alt 0) and a bag of the analysis topics is recorded.
A. **Hover, PX4 vs unified** (calm day). PX4 Position hover 60 s; offboard unified hover 60 s
   (`scenario:=hover`, takeoff_alt 0, governor off). Go: unified hover RMS < 0.5 m, no oscillation.
   Then the inner-loop gain: repeat the 60 s hover at `eff_theta` 1.3 (config default), 1.15 and 1.0, each
   with a 0.5 m position step in x and y. Go to the next value only if the roll/pitch rates show no
   sustained oscillation and the allocation is not saturating (the node logs both). Keep the LAST value
   that passed for every later block, and report the three in the paper. Check the node's "Contact:" log
   line after each flight: 0 episodes in free flight.
B. **Hover in wind, A/B** (5-8 m/s wind day). Alternate 60 s segments: unified final / unified
   with `headroom_mode 0` (legacy reserve) / PX4 Position; >= 4 repetitions each, interleaved (the wind
   changes; interleaving pairs them). Record /unified/diag (headroom fields), PX4 ulog (high rate).
   Metrics: position RMS, the headroom violation fraction vs eps (calibration ON HARDWARE).
C. **Slow forward flight** (3-6 m/s): `slow_square`, `slow_circle`, `intermediate_c`, then the same paths
   through the PX4 bridge (PX4's MC position control). Metrics: path error.
D. **Transition and back-transition** (`transition_c`: 16 m/s, decel 24 s): first with a reduced cruise
   speed (12 m/s, a `transition_c` variant), then 16 m/s; then cruise with turns (`cruise_turns_c`).
   **Corridor card**: the back-transition from 16 m/s with a deceleration time of 40 s (peak 0.75 m/s^2),
   then 30 s (1.0), then 24 s (1.25). All three are inside the model's steady corridor: at most 2.06 m/s^2 of
   deceleration at 12 m/s with the angle of attack held to the controller's limit of 14.9 deg (the model's wing
   stalls at 19.4 deg). Faster references (2.0-2.3 m/s^2 and above) go past that limit. They are NOT impossible: offline
   the unified controller follows some of them at a high angle of attack. But that rests on the model of a stalled
   wing, which neither the offline simulator nor Gazebo can validate. Do not fly them before the three above are clean
   and the study of `docs/experiments/2026-12-24-why-it-tracks/BRAKING.md` (workspace) is scored. Record pitch, angle of attack
   estimate, elevator and nacelle angles through the 8-14 m/s band: the paper reports whether the real
   airframe's corridor is where the model puts it.
   Then the SAME path flown by PX4 VTOL through the bridge (transition at 12 m/s reference speed).
   Metrics: path error per phase, altitude loss in each transition, headroom violations, attitude peaks.
E. **Precision landing** on the tag (thesis): unified (`controller_type:=unified`, landing guidance) vs
   the thesis STSMC, interleaved, >= 5 each.

## 4. Data and analysis
- ros2 bag: /unified/diag, /command/trajectory, /fmu/out/vehicle_odometry, /fmu/out/sensor_combined,
  /landing/* (block E). PX4 ulog at high rate (SDLOG_PROFILE with high-rate attitude/rate).
- Analysis without new tools: replay the bag through the SITL recorder,
  `ros2 bag play <bag>` and, alongside, `python3 tools/unified_record.py flight.csv --timeout 600`, then
  `python3 tools/unified_summary.py flight.csv` (controller tracking per segment; there is no groundtruth
  on hardware, so the truth columns are empty) and the headroom fields (hm_*, hk_*, hviol, hok) for the
  calibration on hardware: violation fraction per constraint over cycles with hok = 1.
