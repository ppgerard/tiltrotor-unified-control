// ROS 2 node for the unified (whole-envelope) controller of the T2 tiltrotor.
//
// The law itself is ROS-free (include/tiltrotor_unified_control/); this node
// only moves data. In:  PX4 odometry, the accelerometer (sensor_combined), the
// angular acceleration (vehicle_angular_velocity.xyz_derivative), the vehicle
// status, and the reference on command/trajectory. Out: all nine actuators as
// PX4 direct-actuator commands (actuator_motors, actuator_servos) in offboard,
// plus a diagnostics vector for the recorders.
//
// Actuator mapping (gz T2 airframe 4047, CA_SV_CS_COUNT 4):
//   actuator_motors[0..2]  rotor_0 (right front), rotor_1 (left front), tail;
//                          throttle = (w - ec_min) / (ec_max - ec_min)
//   actuator_servos[0..3]  left aileron, right aileron, elevator, rudder;
//                          normalised = joint angle / surface_travel
//   actuator_servos[4..5]  tilt of rotor_0, rotor_1; [-1, 1] over [tilt_min, tilt_max]
// The real T2 has ONE aileron output (CA_SV_CS_COUNT 3, tilts on 3/4): set the
// servo indices from parameters; the law already deflects the ailerons
// antisymmetrically only.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <sstream>
#include <map>
#include <vector>

#include <geometry_msgs/msg/vector3.hpp>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <px4_msgs/msg/actuator_motors.hpp>
#include <px4_msgs/msg/actuator_servos.hpp>
#include <px4_msgs/msg/distance_sensor.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/sensor_combined.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_angular_velocity.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_land_detected.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <trajectory_msgs/msg/multi_dof_joint_trajectory_point.hpp>

#include "tiltrotor_unified_control/common/px4_frame_conversions.h"
#include "tiltrotor_unified_control/indi_nca_controller.h"
#include "tiltrotor_unified_control/output_guard.h"
#include "tiltrotor_unified_control/unified_controller.h"
#include "tiltrotor_unified_control/velocity_debias.h"

using namespace std::chrono_literals;
using std::placeholders::_1;

namespace {

double yawOf(const Eigen::Quaterniond &q) {
    const Eigen::Matrix3d R = q.toRotationMatrix();
    return std::atan2(R(1, 0), R(0, 0));
}

}  // namespace

class UnifiedControllerNode : public rclcpp::Node {
public:
    UnifiedControllerNode() : Node("unified_controller_node") {
        // Topics (same names as the other laws' SITL configuration).
        odom_topic_ = declare_parameter<std::string>("odometry_topic", "/fmu/out/vehicle_odometry");
        status_topic_ = declare_parameter<std::string>("status_topic", "/fmu/out/vehicle_status_v1");
        traj_topic_ = declare_parameter<std::string>("command_traj_topic", "command/trajectory");
        // Output mapping.
        ec_min_ = declare_parameter<double>("ec_min", 10.0);
        ec_max_ = declare_parameter<double>("ec_max", 1139.0);
        surface_travel_deg_ = declare_parameter<double>("surface_travel_deg", 45.0);
        tilt_min_deg_ = declare_parameter<double>("tilt_min_deg", -7.0);
        tilt_max_deg_ = declare_parameter<double>("tilt_max_deg", 90.0);
        idx_ail_l_ = declare_parameter<int>("servo_ail_l", 0);
        idx_ail_r_ = declare_parameter<int>("servo_ail_r", 1);
        idx_elev_ = declare_parameter<int>("servo_elev", 2);
        idx_rud_ = declare_parameter<int>("servo_rud", 3);
        idx_tilt0_ = declare_parameter<int>("servo_tilt0", 4);
        idx_tilt1_ = declare_parameter<int>("servo_tilt1", 5);
        // Per-output mapping (hardware): travel of each surface at +-1 [deg], the sign that
        // turns the model's convention into PX4's, and each tilt servo's angle at -1 / +1.
        // A single-channel aileron: servo_ail_r -1 and servo_ail_l the channel.
        travel_ail_ = declare_parameter<double>("surface_travel_ail_deg", surface_travel_deg_);
        travel_elev_ = declare_parameter<double>("surface_travel_elev_deg", surface_travel_deg_);
        travel_rud_ = declare_parameter<double>("surface_travel_rud_deg", surface_travel_deg_);
        sign_ail_ = declare_parameter<double>("servo_sign_ail", 1.0);
        sign_elev_ = declare_parameter<double>("servo_sign_elev", 1.0);
        sign_rud_ = declare_parameter<double>("servo_sign_rud", 1.0);
        sign_tilt0_ = declare_parameter<double>("servo_sign_tilt0", 1.0);
        sign_tilt1_ = declare_parameter<double>("servo_sign_tilt1", 1.0);
        tilt0_min_ = declare_parameter<double>("tilt0_min_deg", tilt_min_deg_);
        tilt0_max_ = declare_parameter<double>("tilt0_max_deg", tilt_max_deg_);
        tilt1_min_ = declare_parameter<double>("tilt1_min_deg", tilt_min_deg_);
        tilt1_max_ = declare_parameter<double>("tilt1_max_deg", tilt_max_deg_);
        checkOutputMapping();
        // Law configuration (defaults are the offline-validated ones).
        unified::UnifiedConfig cfg;
        cfg.dt = 0.01;
        // HARDWARE model overrides (defaults: the SITL plant v3 model, bit-exact). The real
        // T2 (PX4 dump, 1 Sep): 2.387 kg measured; tilt stop -5 deg (SITL -7); its PX4
        // CA_ROTOR2_KM is NEGATIVE (tail spins CW) where the model's tail spins CCW --
        // confirm every spin on the bench before flying this law (a wrong sign flips the
        // yaw allocation; it is what spun the aircraft on log_20).
        // Which simulator plant the model describes: "v3" (current) or "thesis" (plant v1,
        // the mcthesis* Monte-Carlo: no aero moments, dead surfaces, cdA_x 0.045, relay servo).
        const std::string plant = declare_parameter<std::string>("model_plant", "v3");
        double servo_tau = 0.030;
        if (plant == "thesis") {
            cfg.model = unified::makeT2ModelThesis();
            servo_tau = declare_parameter<double>("model_servo_tau", 0.010);
        } else if (plant != "v3") {
            throw std::invalid_argument("model_plant must be v3 or thesis, got " + plant);
        }
        RCLCPP_INFO(get_logger(), "Model plant: %s (servo tau %.3f s)", plant.c_str(), servo_tau);
        cfg.model.mass = declare_parameter<double>("model_mass", cfg.model.mass);
        {   // Deliberately wrong model (robustness tests): scales on the model the controller flies on.
            const double sct = declare_parameter<double>("model_ct_scale", 1.0);
            const double skm = declare_parameter<double>("model_km_scale", 1.0);
            const double sij = declare_parameter<double>("model_inertia_scale", 1.0);
            const double scd = declare_parameter<double>("model_cda_scale", 1.0);
            const double ssf = declare_parameter<double>("model_surface_scale", 1.0);
            unified::scaleModel(cfg.model, sct, skm, sij, scd, ssf);
            if (sct != 1.0 || skm != 1.0 || sij != 1.0 || scd != 1.0 || ssf != 1.0) {
                RCLCPP_WARN(get_logger(), "Model SCALED: ct x%.2f, km x%.2f, inertia x%.2f, cdA x%.2f, surfaces x%.2f",
                            sct, skm, sij, scd, ssf);
            }
        }
        {
            const double tmin = declare_parameter<double>("model_tilt_min_deg", cfg.model.tilt_min * 180.0 / M_PI);
            cfg.model.tilt_min = tmin * M_PI / 180.0;
            cfg.config.tilt_back = cfg.model.tilt_min;
            std::vector<double> spin0;
            for (const auto &r : cfg.model.rotors) { spin0.push_back(r.spin); }
            const std::vector<double> spin = declare_parameter<std::vector<double>>("rotor_spin", spin0);
            for (size_t i = 0; i < 3 && i < spin.size(); ++i) { cfg.model.rotors[i].spin = (spin[i] >= 0.0) ? 1.0 : -1.0; }
            for (auto &r : cfg.model.rotors) {   // no thrust is counted on that the output cannot command
                r.w_min = std::max(r.w_min, ec_min_);
                r.w_max = std::min(r.w_max, ec_max_);
            }
            cfg.dyn = unified::ActuatorDynamics::t2(cfg.model, servo_tau);
        }
        cfg.state_delay = declare_parameter<double>("state_delay", 0.01);
        cfg.act_delay = 1e-3 * declare_parameter<double>("act_delay_ms", 0.0);   // command -> actuator transport delay
        // IMU age above this reference is added to act_delay for the observers (latency bursts). 0 = off.
        cfg.sync_age_ref = 1e-3 * declare_parameter<double>("sync_age_ref_ms", 0.0);
        // < 0: off (bit-exact). >= 0: attitude and rate predicted over the state age above this reference [ms].
        {
            const double r = declare_parameter<double>("att_predict_ref_ms", -1.0);
            cfg.att_predict_ref = r < 0.0 ? -1.0 : 1e-3 * r;
        }
        sync_age_ref_ = cfg.sync_age_ref;
        // TEST ONLY (18 Nov 2026): latency-burst injection, a stalled link. From burst_t1 and burst_t2 seconds
        // after engagement, for burst_dur seconds, the odometry and IMU messages are held back burst_extra_ms
        // and then delivered in order (DDS does not reorder). burst_extra_ms 0 = off: messages are handled on
        // arrival exactly as before.
        // TEST ONLY (18 Nov 2026): perfect air data. The controller uses the TRUE wind the simulator applies
        // (BodyAero's mean + gusts + turbulence, bridged on /t2/body_aero/wind, world ENU) instead of its own
        // estimate: an upper bound on what any airspeed sensor could provide. false = the estimate, bit-exact.
        oracle_wind_ = declare_parameter<bool>("oracle_wind", false);
        if (oracle_wind_) {
            RCLCPP_WARN(get_logger(), "TEST: oracle air data -- the controller flies on the simulator's true wind.");
        }
        // TEST ONLY: actuator faults injected on the COMMAND the node publishes, after the controller, so the
        // controller is not told: "loss:<w0|w1|w2>:<t>[:<keep>]" (the motor's speed scaled by sqrt(keep), i.e.
        // that fraction of its static thrust; 0 = stopped) and "stuck:<chi0|chi1|ail|elev|rud>:<t>[:<deg>]"
        // (held at that angle, or where it was), ';'-separated; t on the trajectory node's scenario clock (as in
        // the offline simulator), or after the first airborne cycle (fault_inject_scenario_clock false).
        parseFaultInjection(declare_parameter<std::string>("fault_inject", ""));
        inject_clock_scenario_ = declare_parameter<bool>("fault_inject_scenario_clock", true);
        // TEST ONLY: an oracle detector -- the controller (ours or the baseline) is TOLD each injected fault this
        // long after it strikes [s]; < 0: never (it must find it itself, or fly passively).
        inject_tell_ = declare_parameter<double>("fault_inject_tell", -1.0);
        burst_t1_ = declare_parameter<double>("burst_t1", 0.0);
        burst_t2_ = declare_parameter<double>("burst_t2", 0.0);
        burst_dur_ = declare_parameter<double>("burst_dur", 1.5);
        burst_extra_ = 1e-3 * declare_parameter<double>("burst_extra_ms", 0.0);
        burst_on_ = burst_extra_ > 0.0 && (burst_t1_ > 0.0 || burst_t2_ > 0.0);
        if (burst_on_) {
            RCLCPP_WARN(get_logger(), "TEST: latency bursts of +%.0f ms for %.1f s at %.1f s and %.1f s after engagement.",
                        1e3 * burst_extra_, burst_dur_, burst_t1_, burst_t2_);
        }
        // Predict over the MEASURED age of each odometry sample (now minus its
        // timestamp_sample; the uXRCE-DDS client time-syncs PX4 stamps to this
        // clock). Measured in SITL: 15-22 ms median, 5-38 ms p5-p95, against
        // the fixed 10 ms -- the aircraft flew ~v*(age-10 ms) ahead of the
        // reference in cruise. state_delay is the fallback when the age is
        // implausible (no timesync).
        measured_delay_ = declare_parameter<bool>("measured_delay", true);
        // PX4's reported velocity is biased (vz +-0.09-0.15 m/s per SITL run) where
        // its position is not; the bias settles as a -b/Lambda position offset.
        // Remove it against the position derivative (velocity_debias.h). 0 disables.
        debias_ = unified::VelocityDebias(declare_parameter<double>("velocity_debias_tau", 1.0));
        max_delay_ = declare_parameter<double>("max_delay", 0.08);
        // 18 Nov 2026 (mc13 smoke test): an age above max_delay is not necessarily a missing time sync -- a stalled
        // link delivers ages of 80-100 ms. Falling back to the fixed delay then flips the prediction between the
        // true age and 10 ms from one cycle to the next (a 1 m jump at 16 m/s). delay_clamp_max > 0: ages in
        // [0, 0.5 s] are plausible and the prediction uses min(age, delay_clamp_max); only outside that range
        // does the fixed delay apply. 0 = the previous rule, bit-exact.
        delay_clamp_max_ = declare_parameter<double>("delay_clamp_max", 0.0);
        fixed_delay_ = cfg.state_delay;
        cfg.config.reserve_enable = declare_parameter<bool>("reserve_enable", true);
        cfg.config.yaw_decouple_decel = declare_parameter<double>("yaw_decouple_decel", cfg.config.yaw_decouple_decel);
        cfg.config.yaw_decouple_speed = declare_parameter<double>("yaw_decouple_speed", cfg.config.yaw_decouple_speed);
        cfg.config.level_on_plan = declare_parameter<bool>("level_on_plan", false);
        if (cfg.config.level_on_plan) {
            RCLCPP_INFO(get_logger(), "Level pull on the planned speed (level_on_plan)");
        }
        // Air data: pull the horizontal wind toward zero below v_obs, where it is not
        // observable (air_data.h). 0 disables.
        cfg.air.tau_wlow = declare_parameter<double>("air_tau_wlow", 5.0);
        cfg.air.v_obs = declare_parameter<double>("air_v_obs", 4.0);
        // ...and freeze the along-track wind update while the reference changes speed.
        cfg.air.a_freeze = declare_parameter<double>("air_a_freeze", 0.0);
        // Re-open the wind estimate after this long of continuous gate rejection (0: never).
        cfg.air.reject_recovery_s = declare_parameter<double>("air_reject_recovery", 0.3);
        // Trend constraint on the wind estimate [m/s per axis] (0: off). Measured (11 Oct,
        // offline trap set): it holds a wrong hover estimate through the acceleration.
        cfg.air.gust_dev_max = declare_parameter<double>("air_gust_dev_max", cfg.air.gust_dev_max);
        // Calibrated headroom (headroom.h); mode 0 keeps the per-axis reserve.
        cfg.headroom.mode = declare_parameter<int>("headroom_mode", cfg.headroom.mode);
        cfg.headroom.eps = declare_parameter<double>("headroom_eps", cfg.headroom.eps);
        cfg.headroom.kappa_min = declare_parameter<double>("headroom_kappa_min", cfg.headroom.kappa_min);
        cfg.headroom.kappa_max = declare_parameter<double>("headroom_kappa_max", cfg.headroom.kappa_max);
        cfg.headroom.gamma = declare_parameter<double>("headroom_gamma", cfg.headroom.gamma);
        cfg.headroom.tau_cov = declare_parameter<double>("headroom_tau", cfg.headroom.tau_cov);
        cfg.headroom.centered = declare_parameter<bool>("headroom_centered", cfg.headroom.centered);
        cfg.headroom.score = declare_parameter<int>("headroom_score", cfg.headroom.score);   // 1: deviation quantile
        cfg.headroom.shortfall_tol = declare_parameter<double>("headroom_shortfall_tol", cfg.headroom.shortfall_tol);
        cfg.headroom.margin_rate_max = declare_parameter<double>("headroom_rate_max", cfg.headroom.margin_rate_max);
        // Headroom as a bounded secondary objective: attitude budget around the margin-free solve [deg]; 0 = off.
        cfg.config.margin_attitude_budget =
            declare_parameter<double>("margin_attitude_budget_deg", 0.0) * M_PI / 180.0;
        cfg.config.w_trust = declare_parameter<double>("margin_trust_weight", cfg.config.w_trust);
        if (cfg.headroom.mode > 0 && cfg.headroom.mode != 3) { cfg.config.reserve_enable = false; }
        cfg.direct_force = declare_parameter<bool>("direct_force", true);
        cfg.alloc.coupled_ailerons = declare_parameter<bool>("coupled_ailerons", true);
        heading_weight_ = declare_parameter<double>("heading_weight", -1.0);
        airborne_height_ = declare_parameter<double>("airborne_height", 0.3);
        // Touchdown: back to the grounded mode (observers reset to the model, integrals
        // zeroed) once a descent demand goes unanswered for this long (0: never).
        // Airborne, the observers read the pad's reaction and friction as a
        // disturbance and push against them: measured, a hop and a 2 m/s slide
        // off a 0.6 cm touchdown before the disarm.
        touchdown_hold_ = declare_parameter<double>("touchdown_hold", 0.2);
        // After a touchdown: rotors idle, nacelles up, surfaces centred, until the
        // reference climbs above the body again. Grounded mode alone kept ~40% of the
        // weight on the rotors, and in a 9 m/s crosswind the unloaded gear skidded 1.5 m.
        touchdown_idle_ = declare_parameter<bool>("touchdown_idle", true);
        takeoff_idle_ = declare_parameter<bool>("takeoff_idle", true);
        // Engagement in the air (offboard entered while PX4 reports the vehicle flying): start at hover thrust with
        // the observers running, instead of the pad's idle rotors, which drop the aircraft 1 m (SITL, 6 Dec).
        air_engage_ = declare_parameter<bool>("air_engage", false);
        // Engagement in the air: length of the blend from the vehicle's own state to the reference (EngageBlend, output_guard.h), and
        // the force observer started from the specific force of the hover before it (warmStart). 0, false: off.
        engage_blend_s_ = declare_parameter<double>("engage_blend_s", 0.0);
        engage_warm_ = declare_parameter<bool>("engage_warm_start", false);
        // Start from the actuator commands PX4 was holding the hover with (their mean of the last instants), not from the model's
        // hover: the real trim (CG, unequal motors) is then right from the first cycle. Needs engage_warm_start.
        engage_from_px4_ = declare_parameter<bool>("engage_from_px4", false);
        // A detected contact ends the landing only if it stops a descent under way (DescentStop, output_guard.h): the vertical speed
        // was over this share of the reference's in the last half second and is now under it. SITL, 26 Dec: "contact" 0.25 m above the pad while leaning 18 deg in the gusts, rotors to idle,
        // drop at 1.7 m/s. 0: any contact, as before.
        touchdown_stop_ratio_ = declare_parameter<double>("touchdown_stop_ratio", 0.0);
        // After a touchdown the reference must climb above the height where it was declared, not above the body, which may still
        // be dropping: else the rotors start again on the ground and the aircraft slides (same flight, 44 cm).
        idle_leave_from_touch_ = declare_parameter<bool>("idle_leave_from_touch", false);
        // Odometry older than this: stop commanding, so that PX4's offboard-loss failsafe takes over. A reference
        // older than this: brake it to a hold. A stale IMU sample is not used. 0: no guard.
        stale_timeout_ = 1e-3 * declare_parameter<double>("stale_timeout_ms", 0.0);
        ref_brake_ = declare_parameter<double>("ref_loss_decel", 1.0);
        // A reference older than this moves on at its last velocity until it returns or is declared lost (ReferenceCoast,
        // output_guard.h). 0: it stays where it was.
        ref_coast_ = 1e-3 * declare_parameter<double>("ref_coast_ms", 0.0);
        // Odometry lost for longer than this while engaged: stay out until the pilot has left offboard once (TakeoverLatch,
        // output_guard.h). Below PX4's COM_OF_LOSS_T, above stale_timeout_ms. 0: no latch.
        takeover_latch_ = 1e-3 * declare_parameter<double>("takeover_latch_ms", 0.0);
        // Odometry or IMU older than this: the last command is held (judge(), output_guard.h). 0: off.
        late_hold_ = 1e-3 * declare_parameter<double>("late_hold_ms", 0.0);
        // Odometry lost (stale_timeout_ms): also ask PX4 for Position mode. When only its messages to this computer are lost
        // it obeys at once, instead of waiting for its own offboard timeout.
        position_on_loss_ = declare_parameter<bool>("position_mode_on_loss", false);
        if ((late_hold_ > 0.0 || position_on_loss_) && !(stale_timeout_ > late_hold_)) {
            throw std::invalid_argument("late_hold_ms and position_mode_on_loss need a larger stale_timeout_ms");
        }
        if (takeover_latch_ > 0.0 && !(stale_timeout_ > 0.0 && takeover_latch_ > stale_timeout_)) {
            throw std::invalid_argument("takeover_latch_ms needs stale_timeout_ms > 0 and must be larger than it");
        }
        // Structural / gain variants (exploration; the defaults are the shipped law).
        cfg.gains.K_R *= declare_parameter<double>("att_kr_scale", 1.0);
        cfg.gains.K_W *= declare_parameter<double>("att_kw_scale", 1.0);
        cfg.gains.att_law = declare_parameter<int>("att_law", cfg.gains.att_law);
        cfg.gains.indi_classical = declare_parameter<bool>("indi_classical", false);
        // Fault tolerance: the controller's own fault detector (fault_detector.h); a declared fault
        // reconfigures every layer. Off by default.
        cfg.gains.fdi_enable = declare_parameter<bool>("fdi_enable", false);
        // The model's error as a persistent nuisance of the detector's test (GLR with nuisance parameters); off by default.
        cfg.gains.fdi.model_nuisance = declare_parameter<bool>("fdi_model_nuisance", cfg.gains.fdi.model_nuisance);
        cfg.gains.fdi.wind_persist_level = declare_parameter<double>("fdi_wind_persist_level", cfg.gains.fdi.wind_persist_level);
        cfg.gains.fdi.wind_persist_change = declare_parameter<double>("fdi_wind_persist_change", cfg.gains.fdi.wind_persist_change);
        // ... its priors (sigma 0 removes that parameter from the set)
        {
            auto &f = cfg.gains.fdi;
            f.sn_k = declare_parameter<double>("fdi_sn_k", f.sn_k);
            f.sn_km = declare_parameter<double>("fdi_sn_km", f.sn_km);
            f.sn_cla = declare_parameter<double>("fdi_sn_cla", f.sn_cla);
            f.sn_stall = declare_parameter<double>("fdi_sn_stall_deg", f.sn_stall * 180.0 / M_PI) * M_PI / 180.0;
            f.sn_cda = declare_parameter<double>("fdi_sn_cda", f.sn_cda);
            f.sn_j0 = declare_parameter<double>("fdi_sn_j0", f.sn_j0);
            f.sn_slip = declare_parameter<double>("fdi_sn_slip", f.sn_slip);
            f.sn_cmq = declare_parameter<double>("fdi_sn_cmq", f.sn_cmq);
        }
        // Model evaluations per cycle for the fault-mode trim work (survivability map, 5 Hz trim); 0 unbounded
        // (up to ~10 ms in one cycle when no trim exists at an airspeed).
        cfg.gains.fault_eval_budget = declare_parameter<int>("fault_eval_budget", 0);
        cfg.gains.fault_map_outward = declare_parameter<bool>("fault_map_outward", false);
        cfg.gains.fault_trim_stagnation = declare_parameter<int>("fault_trim_stagnation", 0);
        cfg.gains.dive_force_weight = declare_parameter<double>("dive_force_weight", cfg.gains.dive_force_weight);
        cfg.gains.dive_path_heading = declare_parameter<double>("dive_path_heading", cfg.gains.dive_path_heading);
        dive_force_weight_ = cfg.gains.dive_force_weight;
        cfg.gains.fdi.threshold = declare_parameter<double>("fdi_threshold", cfg.gains.fdi.threshold);
        // Evidence that opens a test (baseline frozen while one is open); independent of the threshold, so a
        // calibration flight (threshold out of reach) keeps the flying value and the statistic evolves as it would.
        {
            const double sus = declare_parameter<double>("fdi_suspect", cfg.gains.fdi.suspect);
            if (sus > 0.0) { cfg.gains.fdi.suspect = sus; }
        }
        // The wind as a nuisance in the detector's residual covariance (scale; 0 = per-channel variance only).
        cfg.gains.fdi.wind_nuisance = declare_parameter<double>("fdi_wind_nuisance", cfg.gains.fdi.wind_nuisance);
        cfg.gains.fdi.aero_nuisance = declare_parameter<double>("fdi_aero_nuisance", cfg.gains.fdi.aero_nuisance);
        // Timing uncertainty between measurement and model [s], a nuisance along the model wrench's rate.
        cfg.gains.fdi.latency_sigma = declare_parameter<double>("fdi_latency_sigma", cfg.gains.fdi.latency_sigma);
        // The sensor's filters on the measured path [Hz, two first-order stages; <= 0 none]: sensor_combined's
        // specific force is not low-passed; xyz_derivative is low-passed at PX4's IMU_DGYRO_CUTOFF (30 Hz default).
        cfg.gains.fdi.meas_f_hz = declare_parameter<double>("fdi_meas_f_hz", cfg.gains.fdi.meas_f_hz);
        cfg.gains.fdi.meas_m_hz = declare_parameter<double>("fdi_meas_m_hz", cfg.gains.fdi.meas_m_hz);
        // The elevator/rudder decision-cost factor on the isolation margin instead of the threshold.
        cfg.gains.fdi.factor_on_isolation = declare_parameter<bool>("fdi_factor_on_isolation", cfg.gains.fdi.factor_on_isolation);
        // The baseline as a constant plus scales on the model's aerodynamic and rotor wrenches (fault_detector.h).
        cfg.gains.fdi.scale_baseline = declare_parameter<bool>("fdi_scale_baseline", cfg.gains.fdi.scale_baseline);
        // Design effectiveness of the classical increment: the increment is divided by it, so the loop gain is
        // (true / model effectiveness) / eff_theta. Sized to centre the effectiveness uncertainty set in the
        // increment's stable gain interval (RULE8). 1 = the model's own effectiveness.
        cfg.gains.eff_theta_fixed = declare_parameter<double>("eff_theta", cfg.gains.eff_theta_fixed);
        if (cfg.gains.eff_theta_fixed != 1.0) {
            RCLCPP_INFO(get_logger(), "Classical increment: design effectiveness x%.3f", cfg.gains.eff_theta_fixed);
        }
        cfg.gains.lockin = declare_parameter<bool>("eff_lockin", false);
        cfg.gains.dither_amp *= declare_parameter<double>("eff_dither_scale", 1.0);
        cfg.gains.lockin_tau = declare_parameter<double>("eff_lockin_tau", cfg.gains.lockin_tau);
        cfg.gains.lockin_lag = declare_parameter<bool>("eff_lockin_lag", false);
        if (cfg.gains.lockin_lag) { RCLCPP_INFO(get_logger(), "Lock-in also identifies the lag and synchronises the observer"); }
        {   // observer bounds as a scale on the shipped values (a physically sized safety limit)
            const double sc = declare_parameter<double>("dob_bound_scale", 1.0);
            cfg.gains.dob_alpha_max *= sc; cfg.gains.dob_force_max *= sc;
            if (sc != 1.0) { RCLCPP_INFO(get_logger(), "Observer bounds scaled x%.2f", sc); }
        }
        cfg.gains.contact_mode = declare_parameter<bool>("contact_mode", false);
        cfg.gains.contact.margin = declare_parameter<double>("contact_margin", cfg.gains.contact.margin);
        cfg.gains.contact.chi2 = declare_parameter<double>("contact_chi2", cfg.gains.contact.chi2);
        {
            const auto bc = declare_parameter<std::vector<double>>("contact_box_centre", {-0.01, 0.0, -0.08});
            const auto bs = declare_parameter<std::vector<double>>("contact_box_size", {0.55, 2.144, 0.05});
            const auto rs = declare_parameter<std::vector<double>>("rangefinder_offset", {0.10, 0.0, -0.145});
            if (bc.size() == 3) { cfg.gains.contact.box_c = Eigen::Vector3d(bc[0], bc[1], bc[2]); }
            if (bs.size() == 3) { cfg.gains.contact.box_s = Eigen::Vector3d(bs[0], bs[1], bs[2]); }
            if (rs.size() == 3) { rng_offset_ = Eigen::Vector3d(rs[0], rs[1], rs[2]); }
        }
        if (cfg.gains.contact_mode) {
            RCLCPP_INFO(get_logger(), "Contact mode: hull box %.3f x %.3f x %.3f m, margin %.3f m, chi2 %.2f "
                        "(observers hold their free-flight means in contact)",
                        cfg.gains.contact.box_s.x(), cfg.gains.contact.box_s.y(), cfg.gains.contact.box_s.z(),
                        cfg.gains.contact.margin, cfg.gains.contact.chi2);
        }
        if (cfg.gains.lockin) {
            RCLCPP_INFO(get_logger(), "Effectiveness by lock-in on a dither (x%.2f amplitude, tau %.1f s)",
                        cfg.gains.dither_amp(0) / 0.6, cfg.gains.lockin_tau);
        }
        RCLCPP_INFO(get_logger(), "Disturbance cancellation: %s",
                    cfg.gains.indi_classical ? "classical INDI form (unbounded, held when stale)"
                                             : "observer form (bounded estimate)");
        cfg.gains.closure_tau = declare_parameter<double>("closure_tau", cfg.gains.closure_tau);
        cfg.config.iterations = declare_parameter<int>("config_iterations", cfg.config.iterations);
        cfg.gains.config_input_hz = declare_parameter<double>("config_input_hz", cfg.gains.config_input_hz);
        cfg.gains.lambda *= declare_parameter<double>("sta_lambda_scale", 1.0);
        cfg.gains.lambda(2) *= declare_parameter<double>("sta_lambda_z_scale", 1.0);
        cfg.gains.omega_ref_hz = declare_parameter<double>("omega_ref_hz", cfg.gains.omega_ref_hz);   // rate feedforward of the planned attitude
        cfg.gains.k1 *= declare_parameter<double>("sta_k1_scale", 1.0);
        cfg.gains.k2 *= declare_parameter<double>("sta_k2_scale", 1.0);
        cfg.gains.force_dob_hz = declare_parameter<double>("force_dob_hz", cfg.gains.force_dob_hz);
        cfg.gains.torque_dob_hz = declare_parameter<double>("torque_dob_hz", cfg.gains.torque_dob_hz);
        cfg.config.reserve_k = declare_parameter<double>("reserve_k", cfg.config.reserve_k);
        cfg.config.reserve_max = declare_parameter<double>("reserve_max", cfg.config.reserve_max);
        cfg.config.joint = declare_parameter<bool>("config_joint", cfg.config.joint);
        cfg.alloc.invert_dynamics = declare_parameter<bool>("alloc_invert_dynamics", cfg.alloc.invert_dynamics);
        // Wing-borne vertical split (unified_controller.h, UnifiedGains): hi <= lo is off.
        cfg.gains.wing_q_lo = declare_parameter<double>("wing_q_lo", cfg.gains.wing_q_lo);
        cfg.gains.wing_q_hi = declare_parameter<double>("wing_q_hi", cfg.gains.wing_q_hi);
        cfg.gains.wing_mode = declare_parameter<int>("wing_mode", cfg.gains.wing_mode);
        cfg.gains.wing_z_hz = declare_parameter<double>("wing_z_hz", cfg.gains.wing_z_hz);
        cfg.gains.wing_fz_weight = declare_parameter<double>("wing_fz_weight", cfg.gains.wing_fz_weight);
        cfg.gains.wing_tilt_reg = declare_parameter<double>("wing_tilt_reg", cfg.gains.wing_tilt_reg);
        cfg.gains.wing_fz_sat = declare_parameter<double>("wing_fz_sat", cfg.gains.wing_fz_sat);
        cfg.gains.wing_lift_keep = declare_parameter<double>("wing_lift_keep", cfg.gains.wing_lift_keep);
        cfg.gains.wing_gust_lo = declare_parameter<double>("wing_gust_lo", cfg.gains.wing_gust_lo);
        cfg.gains.wing_gust_hi = declare_parameter<double>("wing_gust_hi", cfg.gains.wing_gust_hi);
        cfg.gains.wing_scla = declare_parameter<double>("wing_scla", cfg.gains.wing_scla);
        cfg.gains.wing_hb_tau = declare_parameter<double>("wing_hb_tau", cfg.gains.wing_hb_tau);
        cfg.gains.wing_pitch_bw = declare_parameter<double>("wing_pitch_bw", cfg.gains.wing_pitch_bw);
        if (law_check_wing(cfg)) {
            RCLCPP_INFO(get_logger(), "Wing-borne vertical split ON: q %.0f -> %.0f Pa, mode %d, Fz weight %.2f, tilt reg %.2f, "
                        "lift reserve kept %.2f, gust-scheduled %.2f -> %.2f, pitch bandwidth x%.2f, hand-back %.2f s.",
                        cfg.gains.wing_q_lo, cfg.gains.wing_q_hi, cfg.gains.wing_mode, cfg.gains.wing_fz_weight,
                        cfg.gains.wing_tilt_reg, cfg.gains.wing_lift_keep, cfg.gains.wing_gust_lo, cfg.gains.wing_gust_hi,
                        cfg.gains.wing_pitch_bw, cfg.gains.wing_hb_tau);
        }
        controller_.configure(cfg);
        controller_.setHeadingWeight(heading_weight_);
        // law 1: the state-of-the-art baseline (indi_nca_controller.h, after Mancinelli et al.
        // T-RO 2024), sharing the model, air data and latency compensation.
        law_ = declare_parameter<int>("law", 0);
        {
            unified::IndiNcaGains bg;
            bg.kp_pos *= declare_parameter<double>("b_kp", 1.0);
            bg.kv_lin *= declare_parameter<double>("b_kv", 1.0);
            bg.k_att *= declare_parameter<double>("b_att", 1.0);
            bg.k_rate *= declare_parameter<double>("b_rate", 1.0);
            bg.filt_wn = declare_parameter<double>("b_wn", bg.filt_wn);
            bg.gamma = declare_parameter<double>("b_gamma", bg.gamma);
            bg.w_ang = declare_parameter<double>("b_wang", bg.w_ang);
            bg.a_max *= declare_parameter<double>("b_amax", 1.0);
            bg.k_psi = declare_parameter<double>("b_kpsi", bg.k_psi);
            bg.w_tilt = declare_parameter<double>("b_wtilt", bg.w_tilt);
            bg.w_att = declare_parameter<double>("b_watt", bg.w_att);
            bg.alpha_max = declare_parameter<double>("b_alpha_max_deg", bg.alpha_max * 180.0 / M_PI) * M_PI / 180.0;
            bg.r_max = declare_parameter<double>("b_rmax_deg", bg.r_max * 180.0 / M_PI) * M_PI / 180.0;
            bg.act_delay = 1e-3 * declare_parameter<double>("b_act_delay_ms", 0.0);
            bg.kv_sched = declare_parameter<double>("b_kv_sched", bg.kv_sched);
            bg.att_ff_hz = declare_parameter<double>("b_att_ff_hz", bg.att_ff_hz);   // rate feedforward of the planned attitude (0 = published: none)
            bg.w_dtilt = declare_parameter<double>("b_wdtilt", bg.w_dtilt);   // differential-tilt regulariser (0 = published)   // K_v = 1 - kv_sched * V_a (published 0.03)
            // The cascaded allocation and failure weights of Mancinelli, Voss and Smeur (2025): 0 off (the combined
            // form), 1 always, 2 only after a fault is told.
            bg.cascaded = static_cast<int>(declare_parameter<int64_t>("b_cascaded", bg.cascaded));
            bg.ftc_weights = declare_parameter<bool>("b_ftc_weights", bg.ftc_weights);
            bg.cas_plan_hz = declare_parameter<double>("b_cas_plan_hz", bg.cas_plan_hz);   // study switch, 0 = off
            // The survivable airspeed band the baseline computes once told a fault is published, and the governor
            // holds the reference inside it, as for our controller. false: the baseline as published.
            b_band_ = declare_parameter<bool>("b_band", false);
            bg.outer_sta = declare_parameter<bool>("b_outer_sta", false);   // our L1 (same gains) as its outer loop
            bg.sta_lambda = cfg.gains.lambda; bg.sta_k1 = cfg.gains.k1; bg.sta_k2 = cfg.gains.k2;
            bg.sta_beta = cfg.gains.beta; bg.sta_w_limit = cfg.gains.sta_w_limit; bg.sta_accel_max = cfg.gains.accel_max;
            // its outer gains re-tuned for its own inner loop (scales on OUR values; 1 = identical)
            bg.sta_lambda.head<2>() *= declare_parameter<double>("b_sta_lam_xy", 1.0);
            bg.sta_lambda(2) *= declare_parameter<double>("b_sta_lam_z", 1.0);
            bg.sta_k1.head<2>() *= declare_parameter<double>("b_sta_k1_xy", 1.0);
            bg.sta_k2.head<2>() *= declare_parameter<double>("b_sta_k2_xy", 1.0);
            // Our calibrated headroom given to the baseline: the headroom_* parameters above, the margins in its
            // secondary objective (indi_nca_controller.h). false = the published form.
            if (declare_parameter<bool>("b_headroom", false)) { bg.hr = cfg.headroom; }
            bg.hr_weight = declare_parameter<double>("b_hr_weight", bg.hr_weight);
            bg.hr_plan_hz = declare_parameter<double>("b_hr_plan_hz", bg.hr_plan_hz);
            baseline_.configure(cfg.model, cfg.dyn, cfg.air, bg, cfg.dt);
            if (law_ == 1) {
                RCLCPP_INFO(get_logger(), "Law: unified INDI baseline (attitude as virtual actuator); outer loop %s "
                            "(Lambda_xy %.3f, k1_xy %.3f, k2_xy %.3f, Lambda_z %.3f), K_v = 1 - %.4f V_a, act delay %.1f ms, "
                            "differential-tilt weight %.3f.",
                            bg.outer_sta ? "OUR L1 (super-twisting)" : "published speed-level", bg.sta_lambda(0), bg.sta_k1(0),
                            bg.sta_k2(0), bg.sta_lambda(2), bg.kv_sched, 1e3 * bg.act_delay, bg.w_dtilt);
                if (bg.hr.mode > 0) {
                    RCLCPP_INFO(get_logger(), "Baseline WITH our calibrated headroom: mode %d, eps %.3f, kappa_min %.2f, "
                                "score %d, weight %.1f, plan %.1f Hz.", bg.hr.mode, bg.hr.eps, bg.hr.kappa_min, bg.hr.score,
                                bg.hr_weight, bg.hr_plan_hz);
                }
            }
        }

        const rmw_qos_profile_t qp = rmw_qos_profile_sensor_data;
        const auto qos = rclcpp::QoS(rclcpp::QoSInitialization(qp.history, 5), qp);
        odom_sub_ = create_subscription<px4_msgs::msg::VehicleOdometry>(
            odom_topic_, qos, std::bind(&UnifiedControllerNode::onOdometry, this, _1));
        status_sub_ = create_subscription<px4_msgs::msg::VehicleStatus>(
            status_topic_, qos, std::bind(&UnifiedControllerNode::onStatus, this, _1));
        if (air_engage_) {
            land_sub_ = create_subscription<px4_msgs::msg::VehicleLandDetected>(
                "/fmu/out/vehicle_land_detected", qos, [this](const px4_msgs::msg::VehicleLandDetected::SharedPtr m) {
                    px4_flying_ = !m->landed && !m->maybe_landed && !m->ground_contact;
                    land_stamp_ = now().seconds();
                });
        }
        accel_sub_ = create_subscription<px4_msgs::msg::SensorCombined>(
            "/fmu/out/sensor_combined", qos, std::bind(&UnifiedControllerNode::onSensorCombined, this, _1));
        wdot_sub_ = create_subscription<px4_msgs::msg::VehicleAngularVelocity>(
            "/fmu/out/vehicle_angular_velocity", qos,
            std::bind(&UnifiedControllerNode::onAngularVelocity, this, _1));
        rng_sub_ = create_subscription<px4_msgs::msg::DistanceSensor>(
            "/fmu/out/distance_sensor", qos, std::bind(&UnifiedControllerNode::onRange, this, _1));
        if (engage_from_px4_) {   // while this law flies these topics echo its own commands: not read
            px4_motors_sub_ = create_subscription<px4_msgs::msg::ActuatorMotors>("/fmu/out/actuator_motors", qos,
                [this](const px4_msgs::msg::ActuatorMotors::SharedPtr m) { if (!active_) { px4_cmd_.onMotors(m->control.data(), now().seconds()); } });
            px4_servos_sub_ = create_subscription<px4_msgs::msg::ActuatorServos>("/fmu/out/actuator_servos", qos,
                [this](const px4_msgs::msg::ActuatorServos::SharedPtr m) { if (!active_) { px4_cmd_.onServos(m->control.data(), now().seconds()); } });
        }
        traj_sub_ = create_subscription<trajectory_msgs::msg::MultiDOFJointTrajectoryPoint>(
            traj_topic_, 10, std::bind(&UnifiedControllerNode::onTrajectory, this, _1));
        if (!inject_.empty()) {   // fault injection times on the scenario clock when the trajectory node gives it
            ref_info_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
                "/unified/reference_info", 10, [this](std_msgs::msg::Float64MultiArray::SharedPtr m) {
                    // the trajectory node's clock includes its takeoff prefix (info[8]); the injection times are
                    // on the scenario's own clock, as offline (a "30 s" fault struck 4 s into cruise_turns_c, at
                    // 3 m/s, without this)
                    if (m->data.size() > 8) { t_scenario_ = m->data[1] - m->data[8]; }
                });
        }
        if (oracle_wind_) {
            wind_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
                "/t2/body_aero/wind", 50, [this](const geometry_msgs::msg::Vector3 &m) {
                    wind_true_ = Eigen::Vector3d(m.x, m.y, m.z);
                    if (!have_wind_) { RCLCPP_INFO(get_logger(), "First true wind (oracle air data)."); }
                    have_wind_ = true;
                });
        }

        motors_pub_ = create_publisher<px4_msgs::msg::ActuatorMotors>("/fmu/in/actuator_motors", 10);
        servos_pub_ = create_publisher<px4_msgs::msg::ActuatorServos>("/fmu/in/actuator_servos", 10);
        offboard_pub_ = create_publisher<px4_msgs::msg::OffboardControlMode>("/fmu/in/offboard_control_mode", 10);
        if (position_on_loss_) { command_pub_ = create_publisher<px4_msgs::msg::VehicleCommand>("/fmu/in/vehicle_command", 10); }
        diag_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/unified/diag", 10);
        // The landing guidance aims upwind of the pad with this (commit_wind_lead),
        // as it does with the multirotor laws' external-force estimate.
        f_ext_pub_ = create_publisher<geometry_msgs::msg::WrenchStamped>("/landing/f_ext", 10);

        // PX4 takes over COM_OF_LOSS_T after the last of these messages: a short timeout needs a fast stream.
        const double mode_hz = declare_parameter<double>("offboard_mode_hz", 10.0);
        if (!(mode_hz >= 2.0 && mode_hz <= 100.0)) { throw std::invalid_argument("offboard_mode_hz must be 2 to 100"); }
        offboard_timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / mode_hz), [this]() { publishOffboardMode(); });
        control_timer_ = create_wall_timer(10ms, [this]() { step(); });
        clamp_timer_ = create_wall_timer(10s, [this]() {
            RCLCPP_INFO(get_logger(), "Observer bound active: force %.2f%%, torque %.2f%% of airborne cycles; "
                        "lock-in theta %.3f %.3f %.3f (%ld updates), lag %.1f %.1f %.1f ms",
                        100.0 * controller_.forceClampFraction(), 100.0 * controller_.torqueClampFraction(),
                        controller_.lockinTheta()(0), controller_.lockinTheta()(1), controller_.lockinTheta()(2),
                        controller_.lockinUpdates(), 1e3 * controller_.lockinLag()(0),
                        1e3 * controller_.lockinLag()(1), 1e3 * controller_.lockinLag()(2));
            if (controller_.contactEpisodes() > 0 || rng_count_ > 0) {
                RCLCPP_INFO(get_logger(), "Contact: %.2f%% of airborne cycles, %ld episode(s), last onset at hull clearance "
                            "%.3f m; outside contact the would-be bound is active force %.2f%%, torque %.2f%%; "
                            "rangefinder %ld msgs",
                            100.0 * controller_.contactFraction(), controller_.contactEpisodes(),
                            controller_.contactOnsetClearance(), 100.0 * controller_.freeForceClampFraction(),
                            100.0 * controller_.freeTorqueClampFraction(), rng_count_);
            }
        });
        RCLCPP_INFO(get_logger(), "Unified controller: state_delay %.3f s, reserve %d, direct force %d, "
                    "coupled ailerons %d, heading weight %.2f",
                    cfg.state_delay, cfg.config.reserve_enable, cfg.direct_force, cfg.alloc.coupled_ailerons,
                    heading_weight_);
    }

private:
    // Test-only delivery path (burst_extra_ms > 0): every odometry and IMU message goes through a FIFO whose
    // release time is its arrival plus the injected extra latency, never earlier than the message before it.
    void hold(std::function<void()> f) {
        const double t = now().seconds();
        const double extra = inBurst(t) ? burst_extra_ : 0.0;
        held_release_ = std::max(held_release_, t + extra);
        held_.emplace_back(held_release_, std::move(f));
    }
    bool inBurst(double t) const {
        if (engaged_t_ <= 0.0) { return false; }
        const double te = t - engaged_t_;
        for (const double tb : {burst_t1_, burst_t2_}) {
            if (tb > 0.0 && te >= tb && te < tb + burst_dur_) { return true; }
        }
        return false;
    }
    void releaseHeld() {
        const double t = now().seconds();
        const bool b = inBurst(t);
        if (b != burst_logged_) {
            RCLCPP_WARN(get_logger(), "TEST latency burst %s at t = %.3f", b ? "START" : "END", t);
            burst_logged_ = b;
        }
        while (!held_.empty() && held_.front().first <= t) {
            held_.front().second();
            held_.pop_front();
        }
    }
    void onOdometry(const px4_msgs::msg::VehicleOdometry::SharedPtr msg) {
        if (burst_on_) { hold([this, msg]() { handleOdometry(msg); }); return; }
        handleOdometry(msg);
    }
    void onSensorCombined(const px4_msgs::msg::SensorCombined::SharedPtr msg) {
        if (burst_on_) { hold([this, msg]() { handleSensorCombined(msg); }); return; }
        handleSensorCombined(msg);
    }
    void onAngularVelocity(const px4_msgs::msg::VehicleAngularVelocity::SharedPtr msg) {
        if (burst_on_) { hold([this, msg]() { handleAngularVelocity(msg); }); return; }
        handleAngularVelocity(msg);
    }
    void rejected(const char *what) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "Non-finite %s message ignored.", what);
    }
    void handleOdometry(const px4_msgs::msg::VehicleOdometry::SharedPtr msg) {
        Eigen::Quaterniond q;
        Eigen::Vector3d p, v, w;
        px4_frames::eigenOdometryFromPX4Msg(msg, p, q, v, w);
        // PX4 marks an invalid state with NaN: such a message counts as not received.
        if (!p.allFinite() || !v.allFinite() || !w.allFinite() || !q.coeffs().allFinite()) { return rejected("odometry"); }
        p_ = p; omega_ = w;
        odo_sample_us_ = msg->timestamp_sample;
        v_ = debias_.update(p_, v, 1e-6 * static_cast<double>(msg->timestamp_sample));
        q.normalize();
        R_ = q.toRotationMatrix();
        have_odom_ = true;
        odom_stamp_ = now().seconds();
        RCLCPP_INFO_ONCE(get_logger(), "First odometry.");
    }
    void handleSensorCombined(const px4_msgs::msg::SensorCombined::SharedPtr msg) {
        const Eigen::Vector3d a = px4_frames::rotateVectorFromToFRD_FLU(Eigen::Vector3d(
            msg->accelerometer_m_s2[0], msg->accelerometer_m_s2[1], msg->accelerometer_m_s2[2]));
        if (!a.allFinite()) { return rejected("accelerometer"); }
        a_spf_ = a;
        accel_fresh_ = true;
        accel_stamp_ = now().seconds();
        RCLCPP_INFO_ONCE(get_logger(), "First specific force.");
    }
    // Height of the body origin above the ground. Inside the minimum range the beam is silent (inf): the body
    // is then anywhere between resting on the ground and the minimum range, so contact is POSSIBLE -- the guard
    // takes the low end (0), not the upper bound, which would close it exactly where contact happens.
    // The beam is equally silent with no return at all (above its range, or beyond the simulator's ground
    // visual): there the guard must stay closed, and the odometry height above the last measured ground level
    // tells which case it is.
    void onRange(const px4_msgs::msg::DistanceSensor::SharedPtr msg) {
        ++rng_count_;
        const double c = std::max(R_(2, 2), 0.3);
        // A silent beam is "near the ground" only while the odometry says so (GroundHeight, contact_mode.h):
        // it is also silent with no return at all, at altitude.
        h_ag_ = ground_height_.update(msg->current_distance, msg->min_distance, msg->max_distance, c,
                                      (R_ * rng_offset_).z(), p_.z(), z_engage_);
        rng_stamp_ = now().seconds();
    }
    void handleAngularVelocity(const px4_msgs::msg::VehicleAngularVelocity::SharedPtr msg) {
        const Eigen::Vector3d wd = px4_frames::rotateVectorFromToFRD_FLU(
            Eigen::Vector3d(msg->xyz_derivative[0], msg->xyz_derivative[1], msg->xyz_derivative[2]));
        if (!wd.allFinite()) { return rejected("angular acceleration"); }
        imu_sample_us_ = msg->timestamp_sample;
        omega_dot_ = wd;
        RCLCPP_INFO_ONCE(get_logger(), "First angular acceleration.");
    }
    void onStatus(const px4_msgs::msg::VehicleStatus::SharedPtr msg) {
        const bool offboard = msg->nav_state == px4_msgs::msg::VehicleStatus::NAVIGATION_STATE_OFFBOARD;
        const bool armed = msg->arming_state == px4_msgs::msg::VehicleStatus::ARMING_STATE_ARMED;
        latch_.onPilotMode(msg->nav_state_user_intention == px4_msgs::msg::VehicleStatus::NAVIGATION_STATE_OFFBOARD);
        const bool active = offboard && armed && !latch_.latched();
        if (active && !active_) {
            // Engage from the pad: rotors idle, nacelles up, surfaces centred.
            unified::Act x0 = unified::Act::Zero();
            x0.head<3>().setConstant(ec_min_);
            controller_.setState(p_, v_, R_, omega_);
            controller_.reset(x0);
            baseline_.setState(p_, v_, R_, omega_);
            baseline_.reset(x0);
            guard_.reset(x0);
            z_engage_ = p_.z();
            engaged_t_ = now().seconds();
            airborne_ = false;
            // Idle on the pad until the reference leaves it (same path as after a touchdown):
            // at hover thrust with nothing climbing, the aircraft is weightless on the pad and
            // a steady wind slides it metres before lift-off (measured 1.9-2.5 m in 4 s at 3 m/s).
            landed_ = takeoff_idle_;
            if (air_engage_) { engageInAir(); }
            RCLCPP_INFO(get_logger(), "Offboard + armed: unified controller engaged at z = %.2f m.", p_.z());
        }
        active_ = active;
    }
    // A wrong mapping would write outside the message or drive the wrong servo: refuse to start.
    void checkOutputMapping() const {
        unified::checkServoIndices({{"servo_tilt0", idx_tilt0_, true}, {"servo_tilt1", idx_tilt1_, true},
                                    {"servo_ail_l", idx_ail_l_, false}, {"servo_ail_r", idx_ail_r_, false},
                                    {"servo_elev", idx_elev_, false}, {"servo_rud", idx_rud_, false}},
                                   static_cast<int>(px4_msgs::msg::ActuatorServos().control.size()));
        if (!(ec_max_ > ec_min_) || !(tilt0_max_ > tilt0_min_) || !(tilt1_max_ > tilt1_min_) || !(travel_ail_ > 0.0) ||
            !(travel_elev_ > 0.0) || !(travel_rud_ > 0.0)) {
            throw std::invalid_argument("empty output range: check ec_min/max, tilt*_min/max_deg, surface_travel_*_deg");
        }
    }
    // PX4 publishes the land detector at 1 Hz at least; without a recent message the pad is assumed.
    void engageInAir() {
        p_r_ = p_; v_r_.setZero(); a_r_.setZero(); psi_r_ = yawOf(Eigen::Quaterniond(R_));
        ref_stamp_ = now().seconds();
        if (land_stamp_ < 0.0 || now().seconds() - land_stamp_ > 2.5) {
            RCLCPP_ERROR(get_logger(), "No recent vehicle_land_detected: engaging as on the pad (rotors idle).");
            return;
        }
        if (!px4_flying_) { return; }
        // The engagement height is not the ground: touchdown and contact use the rangefinder's ground level, and stay
        // off if it never saw the ground.
        z_engage_ = std::isfinite(ground_height_.z_ground) ? ground_height_.z_ground : -1e3;
        const bool trimmed = engage_from_px4_ && engage_warm_ && spf_cycles_ >= 100 && px4_cmd_.fresh(now().seconds());
        if (trimmed) {
            const unified::Act x0 = fromPx4();
            controller_.reset(x0);
            baseline_.reset(x0);
            RCLCPP_INFO(get_logger(), "Start from PX4's commands: rotors %.0f %.0f %.0f rad/s, tilts %.1f %.1f deg.", x0(0), x0(1), x0(2),
                        x0(unified::CHI0) * 180.0 / M_PI, x0(unified::CHI1) * 180.0 / M_PI);
        } else {
            if (engage_from_px4_) { RCLCPP_WARN(get_logger(), "No recent actuator commands from PX4: start from the model's hover."); }
            controller_.reset();   // hover thrust, nacelles up
            baseline_.reset();
        }
        guard_.reset(controller_.actuatorState());
        blend_.start(p_, v_, psi_r_, engage_blend_s_);
        descent_.reset();
        if (engage_warm_ && spf_cycles_ >= 100) { controller_.warmStart(spf_hover_, trimmed); }
        landed_ = false;
        airborne_ = true;
        if (t_airborne_ < 0.0) { t_airborne_ = now().seconds(); }
        RCLCPP_INFO(get_logger(), "Engaged in the air: hover thrust, observers running.");
    }
    // A reference that stopped arriving: keep its direction, bring its speed to zero, hold there.
    void brakeReference(double dt) {
        pitch_r_ = std::nan("");   // a dive whose governor is gone is not held: the controller plans its own attitude again
        const double v = v_r_.norm();
        const double a = std::min(ref_brake_, v / dt);
        a_r_ = v > 1e-6 ? Eigen::Vector3d(-a * v_r_ / v) : Eigen::Vector3d::Zero();
        p_r_ += v_r_ * dt + 0.5 * a_r_ * dt * dt;
        v_r_ += a_r_ * dt;
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "Reference lost: braking to a hold.");
    }
    bool stale(double stamp) const { return stale_timeout_ > 0.0 && now().seconds() - stamp > stale_timeout_; }
    void onTrajectory(const trajectory_msgs::msg::MultiDOFJointTrajectoryPoint &msg) {
        if (msg.transforms.empty()) { return; }
        const auto &tr = msg.transforms[0];
        double sum = tr.translation.x + tr.translation.y + tr.translation.z + tr.rotation.w + tr.rotation.x +
                     tr.rotation.y + tr.rotation.z;
        if (!msg.velocities.empty()) {
            const auto &l = msg.velocities[0].linear; sum += l.x + l.y + l.z;
        }
        if (!msg.accelerations.empty()) {
            const auto &l = msg.accelerations[0].linear; sum += l.x + l.y + l.z;
        }
        const bool imposed = msg.transforms.size() > 1;   // the governor's dive recovery imposes the attitude
        if (imposed) {
            const auto &q = msg.transforms[1].rotation; sum += q.w + q.x + q.y + q.z;
        }
        if (!std::isfinite(sum)) { return rejected("reference"); }   // the sum is NaN or inf if any term is
        pitch_r_ = std::nan("");
        if (imposed) {
            const auto &q = msg.transforms[1].rotation;
            const Eigen::Matrix3d Ri = Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
            pitch_r_ = std::asin(std::clamp(-Ri(2, 0), -1.0, 1.0));
        }
        p_r_ = Eigen::Vector3d(tr.translation.x, tr.translation.y, tr.translation.z);
        psi_r_ = yawOf(Eigen::Quaterniond(tr.rotation.w, tr.rotation.x, tr.rotation.y, tr.rotation.z));
        v_r_.setZero();
        a_r_.setZero();
        if (!msg.velocities.empty()) {
            v_r_ = Eigen::Vector3d(msg.velocities[0].linear.x, msg.velocities[0].linear.y, msg.velocities[0].linear.z);
        }
        if (!msg.accelerations.empty()) {
            a_r_ = Eigen::Vector3d(msg.accelerations[0].linear.x, msg.accelerations[0].linear.y,
                                   msg.accelerations[0].linear.z);
        }
        have_ref_ = true;
        ref_stamp_ = now().seconds();
    }

    void publishOffboardMode() {
        if ((have_odom_ && stale(odom_stamp_)) || guard_.lost() || latch_.latched()) { return; }
        px4_msgs::msg::OffboardControlMode m;
        m.position = false; m.velocity = false; m.acceleration = false;
        m.attitude = false; m.body_rate = false; m.thrust_and_torque = false;
        m.direct_actuator = true;
        m.timestamp = now().nanoseconds() / 1000;
        offboard_pub_->publish(m);
    }

    // Three times in 0.2 s, as one may be lost; no longer, so that it never overrides a mode the pilot then chooses.
    void requestPositionMode(double t) {
        if (position_requests_ >= 3 || (position_requests_ > 0 && t - position_request_ < 0.1)) { return; }
        ++position_requests_;
        position_request_ = t;
        px4_msgs::msg::VehicleCommand c;
        c.command = px4_msgs::msg::VehicleCommand::VEHICLE_CMD_DO_SET_MODE;
        c.param1 = 1.0f;   // custom mode
        c.param2 = 3.0f;   // PX4_CUSTOM_MAIN_MODE_POSCTL
        c.target_system = c.target_component = c.source_system = c.source_component = 1;
        c.from_external = true;
        c.timestamp = now().nanoseconds() / 1000;
        command_pub_->publish(c);
    }

    void step() {
        const double t = now().seconds();
        // This process may have been stopped itself (a computer that freezes): its fresh odometry then hides the gap.
        const double gap = step_stamp_ > 0.0 ? t - step_stamp_ : 0.0;
        step_stamp_ = t;
        if (burst_on_) { releaseHeld(); }
        if (!have_odom_) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Waiting for odometry on %s.", odom_topic_.c_str());
            return;
        }
        if (!active_) {   // the mean specific force of the last second or so, for warmStart
            const Eigen::Vector3d f = R_ * a_spf_;
            spf_hover_ = spf_cycles_ > 0 ? Eigen::Vector3d(spf_hover_ + 0.02 * (f - spf_hover_)) : f;
            ++spf_cycles_;
            return;
        }
        spf_cycles_ = 0;
        if (latch_.update(std::max(t - odom_stamp_, gap), takeover_latch_)) {
            active_ = false;   // the next engagement starts from fresh states
            RCLCPP_ERROR(get_logger(), "Odometry lost, or this process stopped, for more than %.0f ms: out until the pilot leaves offboard.", 1e3 * takeover_latch_);
            return;
        }
        const unified::Measurements meas = unified::judge(t - odom_stamp_, t - accel_stamp_, late_hold_, stale_timeout_);
        if (meas == unified::Measurements::Lost) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                                  "Odometry lost for %.0f ms: commands stopped, PX4's offboard-loss failsafe takes over.",
                                  1e3 * (now().seconds() - odom_stamp_));
            if (position_on_loss_) { requestPositionMode(t); }
            return;
        }
        position_requests_ = 0;
        if (meas == unified::Measurements::Hold) {
            ++held_cycles_;
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Measurements late: last command held (%d cycles so far).", held_cycles_);
            publishActuators(guard_.last());
            return;
        }
        if (stale_timeout_ > 0.0) {
            accel_fresh_ = !stale(accel_stamp_);
            const double late = have_ref_ ? coast_.advance(now().seconds() - ref_stamp_, 0.01, ref_coast_) : 0.0;
            if (have_ref_ && stale(ref_stamp_)) {
                brakeReference(0.01);
            } else if (late > 0.0) {
                p_r_ += v_r_ * late;
                a_r_.setZero();
            }
        }
        if (!have_ref_) {   // hold where engaged until a reference arrives
            p_r_ = p_; v_r_.setZero(); a_r_.setZero(); psi_r_ = yawOf(Eigen::Quaterniond(R_));
        }
        // Airborne once the body has risen clear of the pad (latched).
        if (!airborne_ && p_.z() - z_engage_ > airborne_height_) {
            airborne_ = true;
            if (t_airborne_ < 0.0) { t_airborne_ = now().seconds(); }
            RCLCPP_INFO(get_logger(), "Airborne: observers and integral released.");
        }
        // Touchdown (law 0). Only while the law asks to go down (> 1 m/s^2) on a
        // descending reference near the engage height, and then either
        //  - the IMPACT: the body accelerates UP by > 5 m/s^2 against that demand,
        //    which only the ground can do (measured 29 m/s^2 filtered); or
        //  - the SETTLE: no motion (< 0.25 m/s) and no acceleration (< 1 m/s^2),
        //    held touchdown_hold. In flight an unanswered 1 m/s^2 demand puts the
        //    speed past 0.25 m/s inside 0.25 s, so that conjunction cannot hold there.
        // The impact matters: its ringing used up the settle window, and within
        // 0.3 s the force observer, reading the pad's reaction as a disturbance,
        // had the aircraft tilting and moving.
        if (airborne_ && law_ == 0 && touchdown_hold_ > 0.0) {
            const double dt = 0.01;
            const double az = (R_ * a_spf_).z() - 9.80665;
            a_z_lp_ += (1.0 - std::exp(-dt * 2.0 * M_PI * 5.0)) * (az - a_z_lp_);
            const bool down = controller_.diagnostics().a_cmd.z() < -1.0 && v_r_.z() < -0.1 &&
                              p_.z() - z_engage_ < 0.5;
            const bool impact = down && a_z_lp_ > 5.0;
            // Contact on a descending reference: the pad is holding part of the aircraft, so the landing is
            // finished; flying on would mean fighting the contact.
            const bool slowed = descent_.update(v_.z(), v_r_.z(), touchdown_stop_ratio_, dt);
            const bool contact = controller_.contact() && slowed && v_r_.z() < -0.1 && p_.z() - z_engage_ < 0.5;
            const bool settled = down && std::abs(a_z_lp_) < 1.0 && v_.norm() < 0.25;
            touchdown_timer_ = settled ? touchdown_timer_ + dt : 0.0;
            if (impact || contact || touchdown_timer_ >= touchdown_hold_) {
                airborne_ = false;
                landed_ = touchdown_idle_;
                z_engage_ = p_.z();
                touchdown_timer_ = 0.0;
                RCLCPP_INFO(get_logger(), "Touchdown (%s, a_z %.1f m/s^2) at z = %.2f m: grounded (observers and integral reset).",
                            impact ? "impact" : (contact ? "contact" : "settled"), a_z_lp_, p_.z());
            }
        }
        if (landed_) {
            // Leave idle when the reference climbs: either its position is above the body or it
            // commands a climb rate. The landing guidance re-anchors its Phase 1 position reference
            // to the vehicle every cycle, so there only the velocity says the climb has started.
            const double z_idle = idle_leave_from_touch_ ? std::max(p_.z(), z_engage_) : p_.z();
            if (p_r_.z() > z_idle + 0.1 || v_r_.z() > 0.2) {
                landed_ = false;
                RCLCPP_INFO(get_logger(), "Reference above the body: leaving idle.");
            } else {
                unified::Act x0 = unified::Act::Zero();
                x0.head<3>().setConstant(ec_min_);
                controller_.setState(p_, v_, R_, omega_);
                controller_.reset(x0);
                baseline_.setState(p_, v_, R_, omega_);
                baseline_.reset(x0);
                publishActuators(x0);
                return;
            }
        }
        controller_.setGrounded(!airborne_);
        baseline_.setGrounded(!airborne_);
        controller_.setHeightAboveGround(h_ag_, rng_stamp_ > 0.0 && now().seconds() - rng_stamp_ < 0.3);
        if (measured_delay_) {
            const double age = 1e-6 * (static_cast<double>(now().nanoseconds() / 1000) - static_cast<double>(odo_sample_us_));
            const bool clamp = delay_clamp_max_ > 0.0;
            const bool ok = std::isfinite(age) && age >= 0.0 && age <= (clamp ? 0.5 : max_delay_);
            const double d = ok ? (clamp ? std::min(age, delay_clamp_max_) : age) : fixed_delay_;
            controller_.setStateDelay(d);
            baseline_.setStateDelay(d);
            // The attitude-prediction reference (att_predict_ref_ms) is the 99th percentile of this age in normal
            // running: report it every 20 s, as the IMU age below.
            if (std::isfinite(age) && age >= 0.0 && age <= 0.5) { state_age_win_.push_back(1e3 * age); }
            if (state_age_win_.size() >= 2000) {
                std::vector<double> &w = state_age_win_;
                std::nth_element(w.begin(), w.begin() + w.size() / 2, w.end());
                const double med = w[w.size() / 2];
                std::nth_element(w.begin(), w.begin() + (w.size() * 99) / 100, w.end());
                const double p99 = w[(w.size() * 99) / 100];
                const double mx = *std::max_element(w.begin(), w.end());
                RCLCPP_INFO(get_logger(), "State age over %zu cycles: median %.1f ms, p99 %.1f ms, max %.1f ms", w.size(), med, p99, mx);
                w.clear();
            }
            if (!ok) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                                     "Odometry age %.1f ms implausible (no timesync?): fixed %.0f ms delay.", 1e3 * age, 1e3 * fixed_delay_);
            }
        }
        {
            const double age = 1e-6 * (static_cast<double>(now().nanoseconds() / 1000) - static_cast<double>(imu_sample_us_));
            const bool ok = imu_sample_us_ > 0 && std::isfinite(age) && age >= 0.0 && age <= 0.2;
            controller_.setMeasurementAge(ok ? age : std::nan(""));
            // The synchronisation reference (sync_age_ref_ms) is the 99th percentile of this age in normal running:
            // report it every 20 s so it can be read off a hover on the bench or in simulation.
            if (ok) { imu_age_win_.push_back(1e3 * age); }
            if (imu_age_win_.size() >= 2000) {
                std::vector<double> &w = imu_age_win_;
                std::nth_element(w.begin(), w.begin() + w.size() / 2, w.end());
                const double med = w[w.size() / 2];
                std::nth_element(w.begin(), w.begin() + (w.size() * 99) / 100, w.end());
                const double p99 = w[(w.size() * 99) / 100];
                const double mx = *std::max_element(w.begin(), w.end());
                RCLCPP_INFO(get_logger(), "IMU age over %zu cycles: median %.1f ms, p99 %.1f ms, max %.1f ms (sync ref %.1f ms)",
                            w.size(), med, p99, mx, 1e3 * sync_age_ref_);
                w.clear();
            }
        }
        tellInjected();
        Eigen::Vector3d p_r = p_r_, v_r = v_r_, a_r = a_r_;
        double psi_r = psi_r_;
        blend_.apply(p_r, v_r, a_r, psi_r, 0.01);
        if (law_ == 1) {
            baseline_.setState(p_, v_, R_, omega_);
            baseline_.setImu(a_spf_, omega_dot_, accel_fresh_);
            baseline_.setReference(p_r, v_r, a_r, psi_r);
            baseline_.setReferencePitch(pitch_r_, dive_force_weight_);
            const unified::Act &bcmd = baseline_.update();
            publishActuators(bcmd);
            publishBaselineDiagnostics(bcmd);
            return;
        }
        controller_.setState(p_, v_, R_, omega_);
        controller_.setImu(a_spf_, omega_dot_, accel_fresh_);
        controller_.setReference(p_r, v_r, a_r, psi_r);
        controller_.setReferencePitch(pitch_r_);
        if (oracle_wind_ && have_wind_) { controller_.setWindOverride(true, wind_true_); }
        const unified::Act &cmd = controller_.update();
        if (controller_.airData().recoveries() != air_recoveries_) {
            air_recoveries_ = controller_.airData().recoveries();
            const Eigen::Vector3d w = controller_.airData().wind();
            RCLCPP_WARN(get_logger(), "Air data: gate recovery #%d (estimate was locked out); wind now (%.1f, %.1f, %.1f) m/s.",
                        air_recoveries_, w.x(), w.y(), w.z());
        }
        publishActuators(cmd);
        publishDiagnostics(cmd);
        geometry_msgs::msg::WrenchStamped fe;
        fe.header.stamp = now();
        const Eigen::Vector3d &F = controller_.diagnostics().F_ext;
        fe.wrench.force.x = F.x();
        fe.wrench.force.y = F.y();
        fe.wrench.force.z = F.z();
        f_ext_pub_->publish(fe);
    }

    struct Injection { bool loss = false; int act = -1; double t = 0.0, value = 0.0; bool has_value = false, on = false;
                       double t_on = 0.0; bool told = false; };
    double inject_tell_ = -1.0;
    // The oracle: tell the controller each injected fault inject_tell_ seconds after it struck.
    void tellInjected() {
        if (inject_tell_ < 0.0) { return; }
        for (auto &in : inject_) {
            if (!in.on || in.told || now().seconds() - in.t_on < inject_tell_) { continue; }
            in.told = true;
            if (law_ == 1) {
                if (in.loss) { baseline_.setRotorEffectiveness(in.act, in.value); }
                else { baseline_.setActuatorStuck(in.act, in.value);
                       if (in.act == unified::AIL_L) { baseline_.setActuatorStuck(unified::AIL_R, -in.value); } }
            } else {
                if (in.loss) { controller_.setRotorEffectiveness(in.act, in.value); }
                else { controller_.setActuatorStuck(in.act, in.value);
                       if (in.act == unified::AIL_L) { controller_.setActuatorStuck(unified::AIL_R, -in.value); } }
            }
            RCLCPP_WARN(get_logger(), "TEST: oracle told the controller: %s on actuator %d (%.3f)",
                        in.loss ? "loss" : "stuck", in.act, in.value);
        }
    }
    std::vector<Injection> inject_;
    double t_airborne_ = -1.0;
    bool inject_clock_scenario_ = true;
    void parseFaultInjection(const std::string &spec) {
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (item.empty()) { continue; }
            std::vector<std::string> f;
            std::stringstream si(item);
            std::string tok;
            while (std::getline(si, tok, ':')) { f.push_back(tok); }
            if (f.size() < 3) { continue; }
            Injection in;
            in.loss = (f[0] == "loss");
            static const std::map<std::string, int> ix = {{"w0", unified::W0}, {"w1", unified::W1}, {"w2", unified::W2},
                {"chi0", unified::CHI0}, {"chi1", unified::CHI1}, {"ail", unified::AIL_L}, {"elev", unified::ELEV},
                {"rud", unified::RUD}};
            if (!ix.count(f[1])) { RCLCPP_ERROR(get_logger(), "fault_inject: unknown actuator '%s'", f[1].c_str()); continue; }
            in.act = ix.at(f[1]);
            in.t = std::stod(f[2]);
            if (f.size() > 3) { in.has_value = true; in.value = in.loss ? std::stod(f[3]) : std::stod(f[3]) * M_PI / 180.0; }
            if (in.loss && !in.has_value) { in.has_value = true; in.value = 0.0; }
            inject_.push_back(in);
            RCLCPP_WARN(get_logger(), "TEST: fault injected on the published command: %s", item.c_str());
        }
    }
    // The injected faults applied to a command about to be published (the controller does not see this).
    unified::Act injected(const unified::Act &u0) {
        unified::Act u = u0;
        if (inject_.empty() || t_airborne_ < 0.0) { return u; }
        // the scenario clock when the trajectory node publishes it (the same time base as the offline
        // simulator's fault times), else seconds after the first airborne cycle
        // (a published scenario clock is negative during the takeoff prefix: the fault waits for it. Before 26 Dec the
        // airborne clock was used meanwhile, and a fault due under about 22 s struck in the climb or the hover before the scenario)
        const bool scenario = inject_clock_scenario_ && std::isfinite(t_scenario_);
        const double t = scenario ? t_scenario_ : now().seconds() - t_airborne_;
        for (auto &in : inject_) {
            if (t < in.t) { continue; }
            if (!in.on) {
                in.on = true;
                in.t_on = now().seconds();
                if (!in.loss && !in.has_value) { in.value = last_pub_(in.act); in.has_value = true; }
                RCLCPP_WARN(get_logger(), "TEST: fault ON at %.2f s (%s clock): %s on actuator %d (%.3f)", t,
                            scenario ? "scenario" : "airborne",
                            in.loss ? "loss" : "stuck", in.act, in.value);
            }
            if (in.loss) {
                u(in.act) = ec_min_ + (u(in.act) - ec_min_) * std::sqrt(std::max(in.value, 0.0));
            } else {
                u(in.act) = in.value;
                if (in.act == unified::AIL_L) { u(unified::AIL_R) = -in.value; }
            }
        }
        return u;
    }

    // The command that may be published (output_guard.h).
    const unified::Act &guarded(const unified::Act &u) {
        const unified::Act &out = guard_.filter(u);
        if (guard_.badCycles() > 0) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 200, "Non-finite command (%d cycles in a row): %s.",
                                  guard_.badCycles(),
                                  guard_.lost() ? "commands stopped, PX4's offboard-loss failsafe takes over"
                                                : "last finite command held");
        }
        if (guard_.restart()) { controller_.reset(out); baseline_.reset(out); }
        return out;
    }

    // PX4's own commands before the engagement, as this law's actuators: the inverse of publishActuators().
    unified::Act fromPx4() const {
        unified::Act x = unified::Act::Zero();
        for (int i = 0; i < 3; ++i) { x(i) = ec_min_ + (ec_max_ - ec_min_) * px4_cmd_.motors[i]; }
        auto surf = [&](int idx, double travel, double sign) { return idx < 0 ? 0.0 : sign * px4_cmd_.servos[idx] * travel * M_PI / 180.0; };
        auto tilt = [&](int idx, double lo, double hi, double sign) { return (lo + 0.5 * (sign * px4_cmd_.servos[idx] + 1.0) * (hi - lo)) * M_PI / 180.0; };
        x(unified::AIL_L) = surf(idx_ail_l_, travel_ail_, sign_ail_);
        x(unified::AIL_R) = surf(idx_ail_r_, travel_ail_, sign_ail_);
        x(unified::ELEV) = surf(idx_elev_, travel_elev_, sign_elev_);
        x(unified::RUD) = surf(idx_rud_, travel_rud_, sign_rud_);
        x(unified::CHI0) = tilt(idx_tilt0_, tilt0_min_, tilt0_max_, sign_tilt0_);
        x(unified::CHI1) = tilt(idx_tilt1_, tilt1_min_, tilt1_max_, sign_tilt1_);
        return x;
    }

    void publishActuators(const unified::Act &u_ctl) {
        using unified::ActIdx;
        const unified::Act u = injected(guarded(u_ctl));
        if (guard_.lost()) { return; }
        last_pub_ = u;
        const float nan = std::nanf("1");
        px4_msgs::msg::ActuatorMotors mm;
        const double span = ec_max_ - ec_min_;
        for (int i = 0; i < 12; ++i) { mm.control[i] = nan; }
        for (int i = 0; i < 3; ++i) {
            mm.control[i] = static_cast<float>(std::clamp((u(i) - ec_min_) / span, 0.0, 1.0));
        }
        mm.reversible_flags = 0;
        mm.timestamp = now().nanoseconds() / 1000;
        mm.timestamp_sample = mm.timestamp;
        motors_pub_->publish(mm);

        px4_msgs::msg::ActuatorServos sm;
        for (int i = 0; i < 8; ++i) { sm.control[i] = nan; }
        auto surf = [&](double rad, double travel, double sign) {
            return static_cast<float>(std::clamp(sign * rad * 180.0 / M_PI / travel, -1.0, 1.0));
        };
        auto tilt = [&](double rad, double lo, double hi, double sign) {
            const double deg = std::clamp(rad * 180.0 / M_PI, lo, hi);
            return static_cast<float>(std::clamp(sign * (2.0 * (deg - lo) / (hi - lo) - 1.0), -1.0, 1.0));
        };
        if (idx_ail_l_ >= 0) { sm.control[idx_ail_l_] = surf(u(unified::AIL_L), travel_ail_, sign_ail_); }
        if (idx_ail_r_ >= 0) { sm.control[idx_ail_r_] = surf(u(unified::AIL_R), travel_ail_, sign_ail_); }
        if (idx_elev_ >= 0) { sm.control[idx_elev_] = surf(u(unified::ELEV), travel_elev_, sign_elev_); }
        if (idx_rud_ >= 0) { sm.control[idx_rud_] = surf(u(unified::RUD), travel_rud_, sign_rud_); }
        sm.control[idx_tilt0_] = tilt(u(unified::CHI0), tilt0_min_, tilt0_max_, sign_tilt0_);
        sm.control[idx_tilt1_] = tilt(u(unified::CHI1), tilt1_min_, tilt1_max_, sign_tilt1_);
        sm.timestamp = mm.timestamp;
        sm.timestamp_sample = mm.timestamp;
        servos_pub_->publish(sm);
    }

    // Layout (keep in step with tools/unified_record.py):
    //  0 t | 1-3 p | 4-6 v | 7-9 p_r | 10-12 v_r | 13 psi_r | 14-16 e_R | 17-25 actuator cmd
    //  26-34 actuator model state | 35-37 F_req | 38-40 F_d | 41-43 tau_d | 44-46 wind est
    //  47 airspeed | 48 alpha | 49 beta | 50 Rx | 51 Rz | 52 sat | 53 grounded | 54-56 R_d euler
    //  57-59 a_r | 60-62 Fp (config) | 63 heading offset
    //  64 odometry timestamp_sample [s, PX4 clock] (for time-aligned groundtruth)
    //  65-67 headroom margins (up, back, max) [N] | 68-70 their scales kappa | 71 violation bits | 72 plan inside
    //  73 vertical gust intensity seen through the wing [m/s] | 74 wing-borne share of the vertical split
    //  75-76 survivable airspeed band (floor, ceiling) | 77 fault mode | 78 faults declared | 79 detector statistic
    void publishDiagnostics(const unified::Act &cmd) {
        const auto &d = controller_.diagnostics();
        const auto &cd = controller_.configDiagnostics();
        std_msgs::msg::Float64MultiArray m;
        auto &a = m.data;
        a.reserve(80);
        a.push_back(now().seconds());
        for (int i = 0; i < 3; ++i) { a.push_back(p_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(v_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(p_r_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(v_r_(i)); }
        a.push_back(psi_r_);
        for (int i = 0; i < 3; ++i) { a.push_back(d.e_R(i)); }
        for (int i = 0; i < unified::kNumAct; ++i) { a.push_back(cmd(i)); }
        const unified::Act &x = controller_.allocator().state();
        for (int i = 0; i < unified::kNumAct; ++i) { a.push_back(x(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(d.F_req(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(d.F_d_hat(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(d.tau_d_hat(i)); }
        // The wind the controller FLIES on (the governor's airspeed cap reads it): the oracle's under oracle_wind.
        const Eigen::Vector3d w = (oracle_wind_ && have_wind_) ? wind_true_ : Eigen::Vector3d(controller_.airData().wind());
        for (int i = 0; i < 3; ++i) { a.push_back(w(i)); }
        a.push_back(cd.airspeed);
        a.push_back(cd.alpha);
        a.push_back(cd.beta);
        a.push_back(cd.reserve_x);
        a.push_back(cd.reserve_z);
        a.push_back(d.alloc_saturated ? 1.0 : 0.0);
        a.push_back(airborne_ ? 0.0 : 1.0);
        const Eigen::Vector3d ed = unified::ConfigSolver::euler(d.R_d);
        for (int i = 0; i < 3; ++i) { a.push_back(ed(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(a_r_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(cd.F_p(i)); }
        a.push_back(d.heading_offset);
        a.push_back(1e-6 * static_cast<double>(odo_sample_us_));
        for (int i = 0; i < 3; ++i) { a.push_back(d.hr_margin(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(d.hr_kappa(i)); }
        a.push_back(d.hr_viol);
        a.push_back(d.hr_plan_ok ? 1.0 : 0.0);
        a.push_back(d.gust_w_est);
        a.push_back(d.wing_share);
        // 75 survivable-band floor, 76 ceiling [m/s] (0 = none), 77 fault mode, 78 faults declared by the
        // detector, 79 the detector's best statistic
        a.push_back(controller_.faultAirspeedFloor());
        a.push_back(controller_.faultAirspeedCeiling());
        a.push_back(controller_.faultMode() ? 1.0 : 0.0);
        a.push_back(static_cast<double>(controller_.declaredFaults().size()));
        a.push_back(controller_.faultDetector().bestStat());
        diag_pub_->publish(m);
        while (fdi_reported_ < controller_.declaredFaults().size()) {
            const auto &h = controller_.declaredFaults()[fdi_reported_++];
            RCLCPP_WARN(get_logger(), "FDI declared %s on actuator %d (value %.3f, statistic %.0f)",
                        h.kind == unified::FaultHypothesis::kLoss ? "loss" : "stuck", h.act, h.value, h.stat);
        }
    }

    // Same layout as publishDiagnostics; fields the baseline does not have are zero.
    void publishBaselineDiagnostics(const unified::Act &cmd) {
        std_msgs::msg::Float64MultiArray m;
        auto &a = m.data;
        a.reserve(73);
        a.push_back(now().seconds());
        for (int i = 0; i < 3; ++i) { a.push_back(p_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(v_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(p_r_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(v_r_(i)); }
        a.push_back(psi_r_);
        for (int i = 0; i < 3; ++i) { a.push_back(0.0); }
        for (int i = 0; i < unified::kNumAct; ++i) { a.push_back(cmd(i)); }
        const unified::Act &x = baseline_.actuatorState();
        for (int i = 0; i < unified::kNumAct; ++i) { a.push_back(x(i)); }
        for (int i = 0; i < 9; ++i) { a.push_back(0.0); }
        const Eigen::Vector3d w = baseline_.airData().wind();
        for (int i = 0; i < 3; ++i) { a.push_back(w(i)); }
        a.push_back((v_ - w).norm());
        for (int i = 0; i < 6; ++i) { a.push_back(0.0); }   // alpha, beta, Rx, Rz, sat, (grounded below)
        a.back() = airborne_ ? 0.0 : 1.0;
        const Eigen::Vector3d ac = baseline_.attitudeCommand();
        for (int i = 0; i < 3; ++i) { a.push_back(ac(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(a_r_(i)); }
        for (int i = 0; i < 4; ++i) { a.push_back(0.0); }
        a.push_back(1e-6 * static_cast<double>(odo_sample_us_));
        {   // headroom fields, as publishDiagnostics (zero when the baseline flies without headroom)
            const unified::Headroom &H = baseline_.headroom();
            const Eigen::Vector3d &mg = baseline_.margins();
            for (int i = 0; i < 3; ++i) { a.push_back(mg(i)); }
            for (int i = 0; i < 3; ++i) { a.push_back(H.kappa(i)); }
            int bits = 0;
            for (int i = 0; i < 3; ++i) {
                bits |= (H.violated(i) ? 1 : 0) << i;
                bits |= (H.exceeded(i) ? 1 : 0) << (3 + i);
                bits |= (H.shortfall(i) ? 1 : 0) << (6 + i);
            }
            a.push_back(bits);
            a.push_back(H.planOk() ? 1.0 : 0.0);
        }
        a.push_back(0.0);   // gust estimate / wing share: not in the baseline
        a.push_back(0.0);
        if (b_band_) {   // fields 75 to 79 as publishDiagnostics; the recorder drops a message of any other length
            const bool ready = baseline_.band().ready();
            a.push_back(ready ? baseline_.band().floor() : 0.0);
            a.push_back(ready ? baseline_.band().ceiling() : 0.0);
            a.push_back(baseline_.band().started() ? 1.0 : 0.0);
            a.push_back(0.0);   // it has no detector: faults declared, statistic
            a.push_back(0.0);
        }
        diag_pub_->publish(m);
    }

    static bool law_check_wing(const unified::UnifiedConfig &c) { return c.gains.wing_q_hi > c.gains.wing_q_lo; }
    unified::UnifiedController controller_;
    unified::IndiNcaController baseline_;
    bool b_band_ = false;
    int law_ = 0;
    std::string odom_topic_, status_topic_, traj_topic_;
    double ec_min_ = 10.0, ec_max_ = 1139.0, surface_travel_deg_ = 45.0, tilt_min_deg_ = -7.0, tilt_max_deg_ = 90.0;
    int idx_ail_l_ = 0, idx_ail_r_ = 1, idx_elev_ = 2, idx_rud_ = 3, idx_tilt0_ = 4, idx_tilt1_ = 5;
    double heading_weight_ = -1.0, airborne_height_ = 0.3;
    double travel_ail_ = 45.0, travel_elev_ = 45.0, travel_rud_ = 45.0;
    double sign_ail_ = 1.0, sign_elev_ = 1.0, sign_rud_ = 1.0, sign_tilt0_ = 1.0, sign_tilt1_ = 1.0;
    double tilt0_min_ = -7.0, tilt0_max_ = 90.0, tilt1_min_ = -7.0, tilt1_max_ = 90.0;
    double touchdown_hold_ = 0.2, touchdown_timer_ = 0.0, a_z_lp_ = 0.0;
    bool touchdown_idle_ = true, takeoff_idle_ = true, landed_ = false;
    bool air_engage_ = false, px4_flying_ = false;
    double land_stamp_ = -1.0, odom_stamp_ = 0.0, accel_stamp_ = 0.0, ref_stamp_ = 0.0;
    unified::DescentStop descent_;
    double engage_blend_s_ = 0.0, touchdown_stop_ratio_ = 0.0;
    bool engage_warm_ = false, engage_from_px4_ = false, idle_leave_from_touch_ = false;
    unified::HoverCommands px4_cmd_;
    rclcpp::Subscription<px4_msgs::msg::ActuatorMotors>::SharedPtr px4_motors_sub_;
    rclcpp::Subscription<px4_msgs::msg::ActuatorServos>::SharedPtr px4_servos_sub_;
    int spf_cycles_ = 0;
    Eigen::Vector3d spf_hover_ = Eigen::Vector3d::Zero();
    unified::EngageBlend blend_;
    double late_hold_ = 0.0, position_request_ = -1.0, step_stamp_ = -1.0;
    bool position_on_loss_ = false;
    int held_cycles_ = 0, position_requests_ = 0;
    rclcpp::Publisher<px4_msgs::msg::VehicleCommand>::SharedPtr command_pub_;
    double stale_timeout_ = 0.0, ref_brake_ = 1.0, takeover_latch_ = 0.0, ref_coast_ = 0.0;
    unified::ReferenceCoast coast_;
    unified::TakeoverLatch latch_;

    Eigen::Vector3d p_ = Eigen::Vector3d::Zero(), v_ = Eigen::Vector3d::Zero(), omega_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d a_spf_ = Eigen::Vector3d(0, 0, 9.81), omega_dot_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d p_r_ = Eigen::Vector3d::Zero(), v_r_ = Eigen::Vector3d::Zero(), a_r_ = Eigen::Vector3d::Zero();
    double psi_r_ = 0.0;
    double dive_force_weight_ = 1.0;
    double pitch_r_ = std::nan("");   // finite: imposed by the governor (dive recovery)
    bool have_odom_ = false, have_ref_ = false, accel_fresh_ = false, active_ = false, airborne_ = false;
    unified::Act last_pub_ = unified::Act::Zero();
    unified::CommandGuard guard_;
    size_t fdi_reported_ = 0;
    double z_engage_ = 0.0;
    uint64_t odo_sample_us_ = 0;
    bool measured_delay_ = true;
    uint64_t imu_sample_us_ = 0;
    double sync_age_ref_ = 0.0;
    bool oracle_wind_ = false, have_wind_ = false;
    Eigen::Vector3d wind_true_ = Eigen::Vector3d::Zero();
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr wind_sub_;
    double burst_t1_ = 0.0, burst_t2_ = 0.0, burst_dur_ = 1.5, burst_extra_ = 0.0, engaged_t_ = 0.0, held_release_ = 0.0;
    bool burst_on_ = false, burst_logged_ = false;
    std::deque<std::pair<double, std::function<void()>>> held_;
    std::vector<double> imu_age_win_;
    std::vector<double> state_age_win_;
    unified::VelocityDebias debias_;
    int air_recoveries_ = 0;
    double max_delay_ = 0.08, fixed_delay_ = 0.01, delay_clamp_max_ = 0.0;

    rclcpp::Subscription<px4_msgs::msg::VehicleOdometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<px4_msgs::msg::VehicleStatus>::SharedPtr status_sub_;
    rclcpp::Subscription<px4_msgs::msg::VehicleLandDetected>::SharedPtr land_sub_;
    rclcpp::Subscription<px4_msgs::msg::SensorCombined>::SharedPtr accel_sub_;
    rclcpp::Subscription<px4_msgs::msg::VehicleAngularVelocity>::SharedPtr wdot_sub_;
    rclcpp::Subscription<px4_msgs::msg::DistanceSensor>::SharedPtr rng_sub_;
    Eigen::Vector3d rng_offset_ = Eigen::Vector3d(0.10, 0.0, -0.145);
    double h_ag_ = 0.0, rng_stamp_ = -1.0;
    unified::GroundHeight ground_height_;
    long rng_count_ = 0;
    rclcpp::Subscription<trajectory_msgs::msg::MultiDOFJointTrajectoryPoint>::SharedPtr traj_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr ref_info_sub_;
    double t_scenario_ = std::numeric_limits<double>::quiet_NaN();   // the trajectory node's scenario clock (after its takeoff prefix) [s], NaN = not published
    rclcpp::Publisher<px4_msgs::msg::ActuatorMotors>::SharedPtr motors_pub_;
    rclcpp::Publisher<px4_msgs::msg::ActuatorServos>::SharedPtr servos_pub_;
    rclcpp::Publisher<px4_msgs::msg::OffboardControlMode>::SharedPtr offboard_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr diag_pub_;
    rclcpp::Publisher<geometry_msgs::msg::WrenchStamped>::SharedPtr f_ext_pub_;
    rclcpp::TimerBase::SharedPtr offboard_timer_, control_timer_, clamp_timer_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<UnifiedControllerNode>());
    rclcpp::shutdown();
    return 0;
}
