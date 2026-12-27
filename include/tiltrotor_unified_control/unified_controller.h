#ifndef TILTROTOR_UNIFIED_CONTROL_CONTROLLER_H
#define TILTROTOR_UNIFIED_CONTROL_CONTROLLER_H

// One control law for the whole flight envelope of the T2 tiltrotor: hover,
// transition at any nacelle angle, wing-borne flight. No modes, no tilt
// schedule, no blending. Three layers, all in acceleration/force units:
//
//   L1  translational super-twisting (the landing law's outer loop):
//         s = e_v + Lambda e_p,   a_cmd = a_ref - Lambda e_v + u_STA(s)
//         F_req = m (a_cmd + g e3) - F_d_hat
//       F_d_hat: what the model does not explain, measured (accelerometer
//       minus the full propulsion + aerodynamics model) -- non-recursive, so
//       no windup, and its sync filters make it an INDI increment in DOB form.
//
//   L2  configuration (config_solver.h), on a LOW-PASSED F_req: the attitude
//       at which the propulsion is asked for the rest, keeping a gust-sized
//       reserve on the fast direct-force channel, the wing below stall, and
//       the side force at zero (coordinated flight at speed).
//
//   L3  attitude: geometric errors, PD to an angular acceleration, the
//       measured torque residual subtracted (torque DOB); then ONE allocation
//       (wrench_allocator.h) of the total wrench over all nine actuators,
//       their dynamics inverted. The force target is the FAST F_req at the
//       CURRENT attitude: what the attitude has not yet turned into lift,
//       tilt and thrust deliver now. That is the direct-force path.
//
// Air data without a pitot (air_data.h) feeds the aerodynamic model
// everywhere it is used.
//
// ROS-free, header-only (the offline simulator and the node share it).

#include "contact_mode.h"
#include <algorithm>
#include <array>
#include <complex>
#include <cmath>
#include <limits>
#include <vector>

#include <eigen3/Eigen/Eigen>

#include "tiltrotor_unified_control/common/indi_effectiveness.h"
#include "tiltrotor_unified_control/common/sta_reaching_law.h"
#include "tiltrotor_unified_control/air_data.h"
#include "tiltrotor_unified_control/config_solver.h"
#include "tiltrotor_unified_control/fault_trim.h"
#include "tiltrotor_unified_control/survivable_band.h"
#include "tiltrotor_unified_control/fault_detector.h"
#include "tiltrotor_unified_control/propulsive_envelope.h"
#include "tiltrotor_unified_control/headroom.h"
#include "tiltrotor_unified_control/vehicle_model.h"
#include "tiltrotor_unified_control/wrench_allocator.h"

namespace unified {

struct UnifiedGains {
    // Fault mode: the configuration layer flies the sideslip of a level trim with the remaining actuators
    // (fault_trim.h, recomputed at 5 Hz): a jammed rudder or a lost tail rotor is flown with sideslip.
    // (Measured and removed: drawing the allocation to the trim's actuators, dropping the differential
    // pulls, uncoordinated pricing, and a joint attitude-and-actuator plan -- each worse.)
    bool fault_sideslip = true;
    // Survivable airspeed band after a fault (trim map, see faultAirspeedFloor()):
    // the lowest trimmable airspeed times this factor is the floor (the 1.3 of an
    // approach speed over the stall speed), the highest times the second the ceiling.
    double fault_speed_margin = 1.3;
    double fault_ceiling_margin = 0.9;
    double fault_map_vmax = 24.0;   // [m/s]
    double fault_map_dv = 1.0;      // [m/s]
    // Two levels of trim: one EXISTS with every rotor below fault_map_peak_hard of its maximum speed (the
    // floor is taken on these), one leaves CONTROL MARGIN with every rotor below fault_map_peak (the
    // ceiling is taken on these; 0.85 of the speed is ~28 % of the thrust left for control).
    double fault_map_peak = 0.85;
    double fault_map_peak_hard = 0.95;
    // After a fault the configuration layer plans inside the propulsive sector the faulted model can reach with
    // the moments balanced (propulsive_envelope.h); false keeps the nominal sector.
    bool fault_envelope = true;
    // ... evaluated at the steady trim's thrust and anchored on its direction when a trim exists at this airspeed
    // (the plan's own thrust otherwise). The plan is constrained by the sector, so evaluating the sector at the
    // plan's thrust closes a loop: after a tail-rotor loss the plan drifted to a backward-pointing 8 N, the sector
    // computed there narrowed to 34-55 deg, and the aircraft never recovered (oracle-told set: tail-rotor losses
    // 9 -> 5 departures, aileron jams 3 -> 1, 78 -> 77 overall).
    bool fault_envelope_trim = true;
    // Model evaluations per control cycle for the fault-mode trim work (the survivability map first, then the 5 Hz
    // trim at the current airspeed); a solve that does not fit resumes at the next cycle with the same result.
    // 0: unbounded -- one map airspeed and the 5 Hz trim complete in the cycle they start, up to ~10 ms when no trim
    // exists at that airspeed.
    long fault_eval_budget = 0;
    // The survivability map searched outward from the fault's airspeed (survivable_band.h): the band is ready after
    // the solves around it, the rest of the map is filled after. false: the sweep from 0 (bit-exact).
    bool fault_map_outward = false;
    // Stop a trim start that stagnates without a trim (TrimJob::setStagnation window; 0: off, bit-exact).
    int fault_trim_stagnation = 0;
    PropulsiveEnvelopeConfig envelope;
    // Fault mode, ported from the quad-plane redesign (FT_SETUP.md 8c): at low airspeed L2's roll and pitch are refined
    // TOGETHER with the 9 actuators on the full model at the solver's heading -- force made, moments balanced with the
    // measured moment bias, motor margin -- full below fault_joint_v_lo, blended out by fault_joint_v_hi (the wing-borne
    // regime keeps the solver's alpha protection and coordination); and the attitude command approaches L2's
    // exponentially (time constant fault_tau, rate cap fault_slew). 0 = off, bit-exact.
    int fault_joint = 0;
    int fault_joint_iters = 5;
    double fault_joint_v_lo = 6.0, fault_joint_v_hi = 10.0;   // [m/s]
    double fault_joint_w_moment = 30.0;                       // [per N m]
    double fault_tau = 0.0;                                   // [s]
    double fault_slew = 60.0 * M_PI / 180.0;                  // [rad/s]
    // Fault detection and isolation from the observer residuals (fault_detector.h); a declared fault
    // reconfigures the controller as if it had been told.
    bool fdi_enable = false;
    FaultDetectorConfig fdi;
    Vec3 lambda = Vec3(1.5, 1.5, 2.0);           // surface slope [1/s]
    Vec3 k1 = Vec3(0.30, 0.30, 0.40);            // STA sqrt branch [m/s^2 / sqrt(m/s)]
    Vec3 k2 = Vec3(0.12, 0.12, 0.20);            // STA integral [m/s^3]
    Vec3 k4 = Vec3::Zero();
    Vec3 beta = Vec3(1.05, 1.05, 0.0);
    Vec3 sta_w_limit = Vec3(3.0, 3.0, 3.0);      // [m/s^2]
    double dive_path_heading = 0.0;              // pull of the path on the imposed attitude's heading (config_solver.h, exitHeading)
    double dive_force_weight = 1.0;              // force rows of the allocator while the attitude is imposed
    Vec3 accel_max = Vec3(6.0, 6.0, 6.0);        // bound on a_cmd [m/s^2]
    Vec3 K_R = Vec3(25.0, 25.0, 6.0);            // attitude [rad/s^2 per rad]
    Vec3 K_W = Vec3(8.0, 8.0, 4.0);              // rate [rad/s^2 per rad/s]
    double force_dob_hz = 4.0;
    double torque_dob_hz = 8.0;
    double dob_force_max = 0.6;                  // fraction of weight
    Vec3 dob_alpha_max = Vec3(8.0, 8.0, 3.0);    // torque bound as angular acceleration
    double config_input_hz = 1.5;                // low-pass on F_req for L2
    double omega_ref_hz = 2.0;
    double closure_tau = 0.04;                   // allocator wrench closure [s]
    // Bandwidth of the direct-force target [Hz] (2nd-order, critically
    // damped). The fast force actuators (30 ms tilt servo, 36 ms rotors)
    // cannot turn content above ~5 Hz into force, and the super-twisting
    // term's infinite slope at s = 0 turns sensor noise into a sign flip
    // every sample: unfiltered, that went straight to the tilt servos
    // (39 deg/s of travel in a still-air hover, 0.5 deg per sample).
    double direct_hz = 0.0;   // 0: off (5 Hz destabilised the transition: the loop needs that path)
    double tail_off_q = 110.0;                   // dynamic pressure at which the tail rotor is parked [Pa]
    double tail_reserve_n = 2.0;                 // vertical reserve [N] above which the tail stays spinning
    // Hand-back of the unmet force from the fast channel to the configuration
    // (L3 -> L2): integration time constant [s], leak [s], bound (fraction of
    // weight). 0 time constant disables it.
    // Gust statistics from the force observer (true) or from the wind
    // estimate's high-pass (false). See update().
    bool gust_from_dob = false;   // measured harmful (bad covariance shape through the inverse admittance)
    double gust_hp_hz = 0.2;          // high-pass of the observed force [Hz]
    double gust_cov_tau = 8.0;        // covariance averaging [s]
    double gust_admittance_floor = 2.0;   // regularisation of the inverse admittance [N per m/s]
    double handback_tau = 0.3;
    double handback_leak = 5.0;
    double handback_max = 0.3;
    // WING-BORNE VERTICAL SPLIT. In hover the fast channel (tilt + thrust) owns the vertical force; in
    // wing-borne flight the wing does, through the attitude: at 22 m/s a vertical gust of 1 m/s is ~17 N of
    // wing lift, the rotors can only add lift by tilting up (which takes the forward thrust the speed needs)
    // and can never shed it. Asked for it anyway, they flew the nacelles at 42-52 deg at 22 m/s with the
    // elevator trimming the rotors' pitch-up, and lost 3-7 m in severe turbulence (Gazebo mc9s draw 11, every
    // variant), where an allocation that keeps the nacelles at cruise and takes lift through pitch held 0.6 m.
    // Share s of wing-borne flight: 0 below wing_q_lo, 1 above wing_q_hi (dynamic pressure of the planned
    // speed, as for the tail rotor). What it moves, by bit of wing_mode:
    //   1  the rotors hold no lift margin (calibrated m_up and the legacy reserve scaled by 1 - s);
    //   2  the body-z part of the feedback the configuration's input low-pass has not passed yet goes to the
    //      attitude now (wing_z_hz > 0: through that low-pass instead of none);
    //   4  the allocator stops chasing body-z force with the rotors: its Fz row weight falls to
    //      wing_fz_weight of its value, the nacelles are held toward the PLANNED propulsive direction
    //      (regularisation + wing_tilt_reg), and an Fz residual is not saturation -- it is the attitude's
    //      and reaches it through the hand-back.
    //   8  the headroom measures the vertical deviation the fast channel is still ASKED for: its body-z
    //      part scaled by the allocator's remaining Fz share, 1 - s (1 - wing_fz_weight). Without it the
    //      lift margin is sized on the wing's whole gust response, which bit 4 hands to the attitude, and
    //      sat at its 10 N cap in every cruise (nacelles ~45 deg at 22 m/s).
    //  16  (with 1) the headroom measures the vertical deviation on the rotors' DESIGNATED share, the kept
    //      lift fraction 1 - s (1 - keep), and the lift margin carries no separate kept-fraction factor: the
    //      calibrated statistic and the margin then describe the same request. Without it the statistics
    //      count the whole vertical demand the attitude now serves (Gazebo mc10, >= 10 m/s: lift
    //      "violations" 22 %, thrust-bound exceedance 2.96 %, kappa near its clip, shortfall 47-58 %).
    // With bit 1, wing_lift_keep is the fraction of the lift margin kept when fully wing-borne (0: none).
    // Holding the PLANNED body-z force in the allocator instead was tried first and failed even in still
    // air (22 m/s: 4 m RMS): the plan prices free-stream aerodynamics, so the wing's wake lift was nobody's.
    // hi <= lo: off (the previous law, bit-exact).
    double wing_q_lo = 0.0;   // [Pa]
    double wing_q_hi = 0.0;   // [Pa]
    int wing_mode = 7;
    double wing_z_hz = 0.0;   // [Hz]
    double wing_fz_weight = 0.1;
    double wing_tilt_reg = 1.0;
    double wing_fz_sat = 1e9;   // [N] Fz residual counted as saturation when wing-borne
    double wing_lift_keep = 0.0;
    // GUST-SCHEDULED lift reserve (with bit 1): when fully wing-borne the rotors keep the lift margin only in
    // rough air -- the share kept rises from 0 at an estimated vertical gust intensity of wing_gust_lo to 1 at
    // wing_gust_hi [m/s]. The intensity is the force observer's high-passed vertical force (the gust force the
    // airframe actually felt, C_F) over the wing's gust admittance 0.5 rho V (S CLa)_wing. hi <= lo: off.
    double wing_gust_lo = 0.0, wing_gust_hi = 0.0;
    double wing_scla = 1.2547;   // wing area x lift slope [m^2/rad] (4 panels x 0.066 m^2 x 4.75)
    // The vertical channel at 90 deg is the attitude, and two things limited it (fast_c, 3 m/s + sigma 0.7:
    // cruise vertical error 2.8 -> 6.8 cm against the partly tilted design). (1) The hand-back integrates the
    // allocator's unmet body-z force, which -- once bit 2 routes the fast vertical demand to the attitude -- is
    // mostly the attitude's own lag: the same force counted twice (configuration demand std 4.6 N against the
    // law's 3.1 N). wing_hb_tau > 0: the hand-back time constant when fully wing-borne, so it only reconciles
    // the steady model mismatch it exists for. (2) Pitch lagged its reference by 120 ms; at speed the elevator
    // has the authority for more. wing_pitch_bw > 1: the pitch loop's natural frequency scaled by it when fully
    // wing-borne (K_R_y x bw^2, K_W_y x bw). Both 0/1: off.
    double wing_hb_tau = 0.0;   // [s]
    double wing_pitch_bw = 1.0;
    double yaw_deficit_free = 0.03;              // yaw shortfall tolerated before yielding [N m]
    double yaw_yield_gain = 4.0;                 // heading yield rate per N m of shortfall [rad/s]
    double yaw_return_rate = 0.05;               // heading return rate once yaw can be held [rad/s]
    // Structural variants (exploration; defaults are the shipped law).
    // Attitude law on s_R = e_W + (K_R/K_W) e_R, on top of the torque DOB:
    //   0  PD:        nu = -K_W s_R                       (shipped)
    //   1  PD + STA:  nu = -K_W s_R + u_STA(s_R)
    //   2  STA:       nu = -(K_R/K_W) e_W + u_STA(s_R)    (the landing ISTSMC's form)
    int att_law = 0;
    // Disturbance cancellation in the classical recursive INDI form instead of
    // the observer form (30 Oct):
    //   observer   F = m(a_cmd + g) - sat(LPF(m R a) - LPF(F_mod)),  tau = J nu + w x Jw - sat(LPF(J w_dot + w x Jw) - LPF(M_mod))
    //   classical  F = LPF(F_mod) + m(a_cmd - LPF(a)),               tau = LPF(M_mod) + J(nu - LPF(w_dot))
    // Algebraically the same law (x_act plays u0). What differs: no bound on
    // the estimate (the actuators bound the command), the measurement is HELD
    // when stale (observer form decays to the model), and w x Jw is filtered.
    bool indi_classical = false;
    // Adaptive effectiveness on the torque increment (Smeur, Chu & de Croon, JGCD 2016), classical form
    // only: theta = (measured J w_dot change) / (modelled torque change), one scalar, regressed on the
    // two filtered signals high-passed at eff_hp_hz; the increment is divided by theta. Projection
    // [eff_theta_min, eff_theta_max], excitation gate eff_excite [rad/s^2], forgetting eff_forget
    // (0 = off, theta = 1 exactly), output filter eff_filter_hz.
    double eff_forget = 0.0;
    double eff_theta_min = 0.5, eff_theta_max = 2.0;
    double eff_excite = 0.2;
    double eff_hp_hz = 1.0;
    double eff_filter_hz = 0.5;
    // Without adaptation: a FIXED assumed effectiveness (classical form). > 1 assumes the aircraft more
    // effective than modelled, i.e. a lower increment gain: robustness to an under-estimated effectiveness.
    double eff_theta_fixed = 1.0;
    // Effectiveness by persistent excitation (4 Nov), classical form only: a known sinusoidal dither is added
    // to the angular-acceleration demand of each axis at its own frequency, and the effectiveness is the
    // ratio of the measured to the modelled torque AT THAT FREQUENCY (lock-in demodulation, averaging time
    // lockin_tau). The dither is the instrument: the turbulence is not correlated with it, so the estimate
    // carries none of the closed-loop bias of the regression above. theta_i = |Z_meas,i| / |Z_model,i|,
    // projected into [eff_theta_min, eff_theta_max], updated only while the modelled response exceeds
    // lockin_gate x A_i/2; the increment of axis i is divided by theta_i.
    bool lockin = false;
    Vec3 dither_amp = Vec3(0.6, 0.6, 0.3);       // [rad/s^2]
    Vec3 dither_hz = Vec3(4.1, 4.7, 3.3);
    double lockin_tau = 3.0;                     // [s]
    double lockin_gate = 0.3;
    double lockin_out_hz = 0.2;                  // output low-pass on theta [Hz]
    // ...and the PHASE of the same ratio: the extra lag the model path does not carry (actuator lag mismatch,
    // delay, measurement filters), identified as a first-order lag lag_i = tan(-arg r_i)/w_i and applied to the
    // model torque before the observer's Q-filter, so the two observer paths are synchronised (the INDI
    // filter-synchronisation condition, met by identification). The gain is then corrected for the lag's own
    // attenuation, theta_i = |r_i| sqrt(1 + (w_i lag_i)^2).
    bool lockin_lag = false;
    double lockin_lag_max = 0.08;                // [s]
    Vec3 k1_R = Vec3(3.0, 2.0, 0.4);             // [rad/s^2 / sqrt(rad/s)]
    Vec3 k2_R = Vec3(0.6, 0.4, 0.08);            // [rad/s^3]
    Vec3 sta_R_limit = Vec3(4.0, 4.0, 1.5);      // [rad/s^2]
    // Contact mode (s-CAFE style, Tomic et al. IJRR 2020): the observers model FREE flight, so a ground
    // contact wrench is outside their model and must not be cancelled (cancelling the pad's reaction on a
    // banked landing is dynamic rollover). Contact is declared when it is GEOMETRICALLY POSSIBLE -- the
    // collision hull (a box, centre/size in body axes) at the measured height and attitude is within
    // contact_margin of the ground -- AND the torque residual is ANOMALOUS against its own free-flight
    // statistics (squared Mahalanobis distance > contact_chi2, i.e. chi^2_3 at a false-alarm rate of 1e-4),
    // or no free-flight statistics exist yet (lift-off). In contact both estimates hold their free-flight
    // means and the integrals hold; the estimate is otherwise unbounded. Off = bit-exact.
    bool contact_mode = false;
    ContactModeConfig contact;
    // Translational law: 0 super-twisting (shipped); 1 linear, u = -k_lin s.
    int trans_law = 0;
    Vec3 k_lin = Vec3(1.5, 1.5, 2.0);
};

struct UnifiedConfig {
    VehicleModel model = makeT2Model();
    ActuatorDynamics dyn = ActuatorDynamics::t2(makeT2Model());
    AllocatorWeights alloc;
    AirDataConfig air;
    ConfigSolverConfig config;
    HeadroomConfig headroom;
    UnifiedGains gains;
    double dt = 0.01;
    // Age of the position/velocity measurement when it reaches the law [s].
    // The state is predicted forward over it with the measured specific force:
    // at 16 m/s a 10 ms old position is 16 cm behind, which the loop would
    // otherwise track faithfully as a steady along-track error.
    double state_delay = 0.0;
    double act_delay = 0.0;     // command -> actuator transport delay [s], for the observers (0 = none)
    // > 0: the IMU measurement's age above this reference [s] is added to act_delay for the observers, so a
    // measurement that arrives late (a latency burst on the link) is compared with the actuator state of its own
    // sample time. 0 = off (bit-exact).
    double sync_age_ref = 0.0;
    // Attitude prediction in latency bursts (18 Nov 2026, MC13): when the state is older than att_predict_ref [s],
    // the attitude and the body rate are predicted forward over the excess age (at most 150 ms) from the measured
    // rate and angular acceleration, as position and velocity already are over the whole age. < 0 = off,
    // bit-exact. Found in Gazebo: with +50 ms of extra state latency at 20 m/s the wing-borne pitch loop swings
    // +-30 deg within 0.5 s whatever the increment does.
    double att_predict_ref = -1.0;
    bool direct_force = true;   // false: force target = attitude's share only (ablation)
};

struct UnifiedDiagnostics {
    double eff_theta = 1.0;         // adaptive effectiveness scale (1 when off)
    Vec3 F_req = Vec3::Zero();      // world [N]
    Vec3 F_d_hat = Vec3::Zero();    // world [N]
    // Everything but rotor thrust and gravity (modelled aero + residual), world [N]:
    // the quantity the multirotor laws publish as their external-force estimate.
    Vec3 F_ext = Vec3::Zero();
    Vec3 tau_d_hat = Vec3::Zero();  // body [N m]
    Vec3 s = Vec3::Zero();
    Vec3 a_cmd = Vec3::Zero();      // L1 output, world [m/s^2]
    Vec3 e_R = Vec3::Zero();
    Vec3 tau_req = Vec3::Zero();
    Mat3 R_d = Mat3::Identity();
    Mat3 R_alloc = Mat3::Identity();   // the attitude the allocation was solved at
    Vec3 omega_ref = Vec3::Zero();
    Vec3 v_air_b = Vec3::Zero();
    Eigen::Vector2d tilt_band = Eigen::Vector2d::Zero();   // fault mode: propulsive direction band [rad]
    bool alloc_saturated = false;
    double mz_demand = 0.0, yaw_margin = 0.0, heading_weight = 0.0, heading_offset = 0.0;
    Vec3 F_cfg = Vec3::Zero();
    Vec3 handback = Vec3::Zero();
    Mat3 gust_sigma = Mat3::Zero();
    // Calibrated headroom (headroom.h): margins [N], scales, and this cycle's
    // violation bits (up, back, max) with the plan inside the envelope.
    Vec3 F_infeasible_W = Vec3::Zero();   // plan outside the tightened envelope, world [N] (governor input)
    Vec3 hr_margin = Vec3::Zero(), hr_kappa = Vec3::Zero();
    int hr_viol = 0;
    bool hr_plan_ok = false;
    double wing_share = 0.0;   // wing-borne vertical split, 0 (rotors) .. 1 (attitude)
    double gust_w_est = 0.0;   // vertical gust intensity seen through the wing [m/s]
};

class UnifiedController {
public:
    void configure(const UnifiedConfig &c) {
        cfg_ = c;
        configured_model_ = c.model;
        alloc_.configure(c.model, c.dyn, c.dt, c.gains.closure_tau);
        alloc_.setActuatorDelay(c.act_delay);
        alloc_.setWeights(c.alloc);
        air_.configure(c.model, c.air);
        {
            px4_offboard::IndiEffectivenessConfig ec;
            ec.rls_forget = c.gains.eff_forget;
            ec.theta_min = c.gains.eff_theta_min; ec.theta_max = c.gains.eff_theta_max;
            ec.excitation_min = c.gains.eff_excite; ec.filter_hz = c.gains.eff_filter_hz;
            eff_.configure(ec, c.dt);
        }
        solver_.configure(c.model, c.config);
        fdi_.configure(c.gains.fdi, c.model);
        fdi_.setLimits(alloc_.dynamics().lo, alloc_.dynamics().hi);
        fdi_.setActuatorDynamics(alloc_.dynamics().tau_up, alloc_.dynamics().rate_max);
        headroom_.configure(c.headroom);
        sta_.k1 = c.gains.k1; sta_.k2 = c.gains.k2; sta_.k4 = c.gains.k4; sta_.beta = c.gains.beta;
        reset();
    }
    UnifiedConfig &mutableConfig() { return cfg_; }
    ConfigSolver &solver() { return solver_; }

    // ---- Fault reconfiguration: the controller is TOLD about an actuator fault ----
    // A rotor keeps `keep` of its thrust (0 = lost: no thrust, no in-plane drag);
    // every layer's model is updated, no state is reset.
    void setRotorEffectiveness(int i, double keep) {
        VehicleModel m = cfg_.model;
        const VehicleModel nominal = configured_model_;
        m.rotors[i].k = nominal.rotors[i].k * keep;
        m.rotors[i].drag_coef = nominal.rotors[i].drag_coef * keep;
        m.rotors[i].roll_coef = nominal.rotors[i].roll_coef * keep;
        cfg_.model = m;
        alloc_.setModel(m);
        air_.setModel(m);
        solver_.setModel(m);
        if (keep <= 0.0) { alloc_.freezeActuator(i, m.rotors[i].w_min); }
        enterFaultMode();
    }
    // An actuator is stuck at v [rad/s for a rotor, rad otherwise].
    void setActuatorStuck(int i, double v) {
        alloc_.freezeActuator(i, v);
        enterFaultMode();
    }
    // Fault mode: a steady trim with the remaining actuators (fault_trim.h) is
    // recomputed at 5 Hz for the current airspeed; the allocation is drawn toward
    // its actuator positions (the asymmetric split included) and the configuration
    // layer toward its sideslip.
    bool faultMode() const { return fault_mode_; }
    const FaultTrim::Result &faultTrim() const { return trim_; }
    long faultEvaluationsLastCycle() const { return fault_evals_; }
    // Survivable airspeed band after a fault, from a level-trim map over
    // 0..fault_map_vmax computed one airspeed per control cycle after the fault
    // is declared (continuation: each solve starts from the previous speed's
    // trim). The band is the run of trimmable airspeeds that contains the
    // airspeed at the time of the fault (else the nearest run). Floor 0: the
    // aircraft can still hover; ceiling 0: no upper limit within the map.
    // Both 0 until the map is complete (faultMapReady()). faultMap(): per airspeed,
    // 0 no trim, 1 a trim, 2 a trim with control margin.
    bool faultMapReady() const { return band_.ready(); }
    bool faultMapComplete() const { return band_.complete(); }
    double faultAirspeedFloor() const { return band_.floor(); }
    double faultAirspeedCeiling() const { return band_.ceiling(); }
    const std::vector<char> &faultMap() const { return band_.map(); }
    AirDataEstimator &airData() { return air_; }

    // Clears every state; the actuator model starts at a hover-ish guess
    // (rotors at hover speed, nacelles up, surfaces centred).
    void reset() {
        Act x0 = Act::Zero();
        const double w_h = std::sqrt(cfg_.model.mass * cfg_.model.gravity / 3.0 / cfg_.model.rotors[0].k);
        x0.head<3>().setConstant(w_h);
        reset(x0);
    }
    void reset(const Act &x0) {
        alloc_.reset(x0);
        air_.reset();
        solver_.reset(R_);
        headroom_.reset();
        w_sta_.setZero();
        eff_.reset(); eff_init_ = false;
        for (int i = 0; i < 3; ++i) { lz_mod_[i] = lz_meas_[i] = 0.0; r_avg_[i] = 1.0; }
        lock_t_ = 0.0; theta_ax_.setOnes(); lock_updates_ = 0; lag_ax_.setZero(); msync_.setZero();
        w_R_.setZero();
        contact_ = false; cmode_.release();
        f_meas_lp_.setZero(); f_mod_lp_.setZero();
        t_meas_lp_.setZero(); t_mod_lp_.setZero();
        dob_init_ = false;
        warm_ = false;
        direct_init_ = false;
        gust_init_ = false;
        C_F_.setZero();
        F_cfg_lp_ = cfg_.model.mass * cfg_.model.gravity * Vec3::UnitZ();
        cfg_init_ = false;
        handback_.setZero();
        R_d_prev_ = R_;
        omega_ref_f_.setZero();
        first_ = true;
        tau_prev_.setZero();
        mz_lp_ = 0.0;
        yaw_deficit_ = 0.0;
        heading_offset_ = 0.0;
        mz_air_signed_ = 0.0;
        hover_time_ = 0.0;
    }

    // After reset(), for an engagement in a steady hover: the mean specific force measured before it (world axes) [m/s^2]. The force
    // observer then starts from the wind force the aircraft was already leaning against, not from zero (level). trimmed: reset() was
    // given the actuators that held this hover; their modelled moment is then the disturbance to cancel, known from the first cycle.
    void warmStart(const Vec3 &spf_W, bool trimmed = false) { warm_ = true; warm_trimmed_ = trimmed; warm_spf_ = spf_W; }

    // Prediction horizon for the latency compensation [s]: the age of the
    // state sample at this cycle. The node sets it from the odometry's own
    // timestamp; the fixed cfg.state_delay is the fallback.
    void setStateDelay(double d) { cfg_.state_delay = d; }
    // Age of the IMU sample (angular acceleration, specific force) at this cycle [s]; NaN = unknown.
    void setMeasurementAge(double a) { meas_age_ = a; }
    void setState(const Vec3 &p_W, const Vec3 &v_W, const Mat3 &R_WB, const Vec3 &omega_b) {
        p_meas_ = p_W; v_meas_ = v_W; R_ = R_WB; omega_ = omega_b;
    }
    // Measured specific force (body) and angular acceleration (body).
    void setImu(const Vec3 &a_spf_b, const Vec3 &omega_dot_b, bool fresh) {
        a_spf_ = a_spf_b; omega_dot_ = omega_dot_b; imu_fresh_ = fresh;
    }
    void setReference(const Vec3 &p, const Vec3 &v, const Vec3 &a, double psi) {
        p_r_ = p; v_r_ = v; a_r_ = a; psi_r_ = psi;
    }
    // Exploration: the reference acceleration some time AHEAD, used only in
    // the configuration's feedforward (so the attitude starts moving before
    // the demand arrives). Not set: the current reference acceleration.
    void setReferencePreview(const Vec3 &a_future) { a_prev_ = a_future; preview_ = true; }
    // < 0: speed-scheduled default; >= 0 overrides (large pins the heading).
    void setHeadingWeight(double w) { heading_weight_ = w; }
    // On the ground the accelerometer reads +g because the ground holds the
    // aircraft up; the force observer would book that reaction as an external
    // LIFTING force and cancel the very thrust demand needed to take off (the
    // INDI arm's "ground windup"). While grounded: observers follow the model,
    // the super-twisting integral stays at zero, the wind estimator is idle.
    void setGrounded(bool g) { grounded_ = g; }
    bool grounded() const { return grounded_; }
    const Act &actuatorState() const { return alloc_.state(); }   // the modelled actuators
    // Height of the body origin above the ground (rangefinder, or its blind-zone upper bound); ok = fresh.
    void setHeightAboveGround(double h, bool ok) { h_ag_ = h; h_ok_ = ok; }
    bool contact() const { return contact_; }
    // Replace the estimated wind with a known one (tests: isolates the air
    // data from the rest of the loop).
    void setWindOverride(bool on, const Vec3 &w = Vec3::Zero()) { wind_override_ = on; wind_true_ = w; }
    // Replace the online gust covariance with a known one (tests).
    void setGustOverride(bool on, const Mat3 &sigma = Mat3::Zero()) {
        gust_override_ = on; gust_sigma_ = sigma;
    }

    // One control cycle. Returns the actuator COMMAND.
    const Act &update() {
        const double dt = cfg_.dt;
        const VehicleModel &m = cfg_.model;
        const UnifiedGains &g = cfg_.gains;
        if (cfg_.sync_age_ref > 0.0) {
            alloc_.setSeenExtraDelay(std::isfinite(meas_age_) ? meas_age_ - cfg_.sync_age_ref : 0.0);
        }
        const Act &x_act = alloc_.stateSeen();   // == state() unless an actuator delay is set

        // ---- Latency compensation ----
        {
            const double d = cfg_.state_delay;
            const Vec3 acc = R_ * a_spf_ - m.gravity * Vec3::UnitZ();
            p_ = p_meas_ + v_meas_ * d + 0.5 * acc * d * d;
            v_ = v_meas_ + acc * d;
            if (cfg_.att_predict_ref >= 0.0) {
                const double da = std::clamp(d - cfg_.att_predict_ref, 0.0, 0.15);
                if (da > 0.0) {
                    const Vec3 rv = omega_ * da + 0.5 * omega_dot_ * da * da;   // body-frame rotation vector
                    const double ang = rv.norm();
                    if (ang > 1e-9) { R_ = R_ * Eigen::AngleAxisd(ang, rv / ang).toRotationMatrix(); }
                    omega_ += omega_dot_ * da;
                }
            }
        }

        // ---- Air data ----
        // Departure from hover (reference speed crossing 1.5 m/s after >= 2 s below
        // 0.5 m/s): the wind estimate is re-opened (AirDataConfig::release_hold_s).
        {
            const double vr = v_r_.head<2>().norm();
            if (vr < 0.5) {
                hover_time_ += dt;
            } else if (vr > 1.5) {
                if (hover_time_ >= 2.0) { air_.release(); }
                hover_time_ = 0.0;
            }
        }
        if (imu_fresh_ && !grounded_) { air_.update(a_spf_, v_, R_, omega_, x_act, dt, a_r_); }
        const Vec3 wind = wind_override_ ? wind_true_ : Vec3(air_.wind());
        const Vec3 v_air_W = v_ - wind;
        const Vec3 v_air_b = R_.transpose() * v_air_W;
        diag_.v_air_b = v_air_b;

        // ---- Disturbance observers (model residual, synchronised filters) ----
        const Wrench Wm = totalWrench(m, x_act, v_air_b, omega_);
        const Vec3 f_meas = m.mass * (R_ * a_spf_);
        const Vec3 f_mod = R_ * Wm.F;
        const Vec3 t_meas = m.inertia * omega_dot_ + omega_.cross(m.inertia * omega_);
        if (!dob_init_ || grounded_) {
            f_meas_lp_ = f_mod; f_mod_lp_ = f_mod; t_meas_lp_ = Wm.M; t_mod_lp_ = Wm.M;
            jwd_lp_ = Wm.M - omega_.cross(m.inertia * omega_);
            msync_ = Wm.M;
            if (warm_ && !grounded_) {
                f_meas_lp_ = m.mass * warm_spf_;
                if (warm_trimmed_) { t_meas_lp_.setZero(); jwd_lp_.setZero(); }
            }
            warm_ = false;
            dob_init_ = true;
        }
        if (grounded_) { w_sta_.setZero(); }
        const double af = 1.0 - std::exp(-dt * 2.0 * M_PI * g.force_dob_hz);
        const double at = 1.0 - std::exp(-dt * 2.0 * M_PI * g.torque_dob_hz);
        if (imu_fresh_) {
            f_meas_lp_ += af * (f_meas - f_meas_lp_);
            t_meas_lp_ += at * (t_meas - t_meas_lp_);
            jwd_lp_ += at * (m.inertia * omega_dot_ - jwd_lp_);
        } else if (!g.indi_classical) {
            f_meas_lp_ += af * (f_mod - f_meas_lp_);
            t_meas_lp_ += at * (Wm.M - t_meas_lp_);
        }
        f_mod_lp_ += af * (f_mod - f_mod_lp_);
        Vec3 m_in = Wm.M;
        if (g.indi_classical && g.lockin && g.lockin_lag) {   // synchronise the model path by the identified lag
            for (int i = 0; i < 3; ++i) { msync_(i) += dt / (lag_ax_(i) + dt) * (Wm.M(i) - msync_(i)); }
            m_in = msync_;
        }
        t_mod_lp_ += at * (m_in - t_mod_lp_);
        Vec3 F_d = f_meas_lp_ - f_mod_lp_;
        if (g.fdi_enable) {   // the unclamped residuals, in the frames the observers filter them in
            FaultDetector::Vec6 rr;
            rr << F_d, t_meas_lp_ - t_mod_lp_;
            if (g.fdi.wind_nuisance > 0.0) {   // wind uncertainty: turbulence (last cycle's estimate) + the mean-wind estimate's
                fdi_.setWindCovariance(diag_.gust_sigma + (g.fdi.wind_airdata ? air_.covariance() : Mat3::Zero()));
            }
            if (fdi_.update(rr, x_act, v_air_b, omega_, R_, dt, !grounded_ && !contact_, af, at)) {
                // copied now: a refit later in this cycle re-arms the detector, which clears its result
                fdi_pending_ = true; pending_ = fdi_.result(); pending_corr_ = fdi_.correction();
            }
        }
        if (g.contact_mode) {
            contact_ = cmode_.update(g.contact, t_meas_lp_ - t_mod_lp_, ContactMode::hullClearance(g.contact, R_, h_ag_),
                                     h_ok_, grounded_, dt);
        }
        // Gust FORCE statistics, from the observer's unclamped output: the
        // gust forces the airframe actually felt, independent of the airspeed
        // estimate. (The wind estimate is now a slow, rate-limited MEAN -- a
        // wind that could follow gusts could also follow an accelerating
        // aircraft, which is the air-data trap -- so it cannot supply gust
        // statistics any more.)
        if (!grounded_ && !contact_) {
            if (!gust_init_) { Fd_slow_ = F_d; C_F_.setZero(); gust_init_ = true; }
            Fd_slow_ += (1.0 - std::exp(-dt * 2.0 * M_PI * g.gust_hp_hz)) * (F_d - Fd_slow_);
            const Vec3 hp = F_d - Fd_slow_;
            C_F_ += (1.0 - std::exp(-dt / g.gust_cov_tau)) * (hp * hp.transpose() - C_F_);
        }
        const double fmax = g.dob_force_max * m.mass * m.gravity;
        bool fcl = false, tcl = false;
        if (F_d.norm() > fmax) { fcl = true; if (!g.indi_classical) { F_d *= fmax / F_d.norm(); } }
        Vec3 tau_d = t_meas_lp_ - t_mod_lp_;
        for (int i = 0; i < 3; ++i) {
            const double lim = g.dob_alpha_max(i) * m.inertia(i, i);
            if (std::abs(tau_d(i)) > lim) { tcl = true; if (!g.indi_classical) { tau_d(i) = std::clamp(tau_d(i), -lim, lim); } }
        }
        if (!grounded_) { ++n_dob_; n_fclamp_ += fcl; n_tclamp_ += tcl; }
        if (!grounded_ && g.contact_mode) {
            if (contact_) { ++n_contact_; } else { ++n_free_; n_fclamp_free_ += fcl; n_tclamp_free_ += tcl; }
        }
        if (contact_) { F_d = Fd_slow_; tau_d = cmode_.mean(); }   // hold the free-flight disturbance
        diag_.F_d_hat = F_d;
        {
            const RotorStates rs = rotorStates(m, x_act, v_air_b, omega_);
            Vec3 thrust = Vec3::Zero();
            for (int i = 0; i < 3; ++i) { thrust += rs[i].thrust * rs[i].axis; }
            diag_.F_ext = R_ * (Wm.F - thrust) + F_d;
        }
        diag_.tau_d_hat = tau_d;

        // ---- L1: translational super-twisting ----
        const Vec3 e_p = p_ - p_r_;
        const Vec3 e_v = v_ - v_r_;
        const Vec3 s = e_v + g.lambda.cwiseProduct(e_p);
        diag_.s = s;
        const Vec3 u_sta = (g.trans_law == 1)
                               ? Vec3(-g.k_lin.cwiseProduct(s))
                               : px4_offboard::staReachingStep(s, w_sta_, sta_, g.sta_w_limit,
                                                               alloc_.saturated() || contact_, dt);
        Vec3 a_cmd = a_r_ - g.lambda.cwiseProduct(e_v) + u_sta;
        for (int i = 0; i < 3; ++i) { a_cmd(i) = std::clamp(a_cmd(i), -g.accel_max(i), g.accel_max(i)); }
        diag_.a_cmd = a_cmd;
        const Vec3 F_req = m.mass * (a_cmd + m.gravity * Vec3::UnitZ()) - F_d;
        diag_.F_req = F_req;
        // Direct-force target: band-limited to what the fast actuators can do.
        if (!direct_init_) { F_dir1_ = F_req; F_dir2_ = F_req; direct_init_ = true; }
        if (g.direct_hz > 0.0) {
            const double ad = 1.0 - std::exp(-dt * 2.0 * M_PI * g.direct_hz);
            F_dir1_ += ad * (F_req - F_dir1_);
            F_dir2_ += ad * (F_dir1_ - F_dir2_);
        } else {
            F_dir1_ = F_dir2_ = F_req;
        }

        // ---- Wing-borne vertical split (see UnifiedGains) ----
        double s_w = 0.0;
        if (g.wing_q_hi > g.wing_q_lo) {
            const double v_plan_w = v_r_.norm();
            const double q_w = 0.5 * m.rho * std::min(v_air_b.squaredNorm(), v_plan_w * v_plan_w);
            s_w = std::clamp((q_w - g.wing_q_lo) / (g.wing_q_hi - g.wing_q_lo), 0.0, 1.0);
        }
        diag_.wing_share = s_w;

        // ---- L2: configuration on the low-passed demand ----
        const double ac = 1.0 - std::exp(-dt * 2.0 * M_PI * g.config_input_hz);
        // The reference feedforward m (a_r + g e3) is smooth by construction
        // (jerk-limited generator): it goes to the configuration UNFILTERED,
        // so a planned pull-up or level-off moves the attitude without the
        // filter's lag. Only the feedback and the observer -- the noisy part
        // -- are low-passed.
        const Vec3 F_ff = m.mass * ((preview_ ? a_prev_ : a_r_) + m.gravity * Vec3::UnitZ());
        if (!cfg_init_) { F_fb_lp_ = F_req - F_ff; v_air_lp_ = v_air_W; cfg_init_ = true; }
        F_fb_lp_ += ac * ((F_req - F_ff) - F_fb_lp_);
        // HAND-BACK (L3 -> L2). The configuration prices attitudes with the
        // free-stream aerodynamics; the allocator meets the wrench with the
        // full model (wakes, trim surface forces) and the actuator limits.
        // Whatever force the fast channel could NOT deliver at the current
        // attitude is integrated back into the configuration's demand, so the
        // attitude takes over the unmet part: the two layers agree at steady
        // state by construction, not by matching their models. Measured
        // without it: a steady -0.3..-0.8 N of lift excess in cruise, -2.7 N
        // while accelerating (the wing outgrowing the attitude), corrected
        // only by the slow outer integral -- a 68 cm balloon.
        const double hb_tau = (s_w > 0.0 && g.wing_hb_tau > 0.0)
                                  ? g.handback_tau + s_w * (g.wing_hb_tau - g.handback_tau) : g.handback_tau;
        if (g.handback_tau > 0.0 && !grounded_ && !std::isfinite(pitch_r_)) {   // an imposed attitude leaves force unmet on purpose
            // Body z only: the lift the fast channel cannot shed (or add). The
            // body-y side force can never be made fast -- rolling into it is
            // already this layer's job -- and handing it back double-counted
            // it and over-rolled (hover 1.5 -> 3.6 cm).
            const Vec3 unmet_W = R_.col(2) * alloc_.residual()(2);
            handback_ += dt * (unmet_W / hb_tau - handback_ / g.handback_leak);
            const double hmax = g.handback_max * m.mass * m.gravity;
            if (handback_.norm() > hmax) { handback_ *= hmax / handback_.norm(); }
        } else {
            handback_.setZero();
        }
        F_cfg_lp_ = F_ff + F_fb_lp_ + handback_;
        if (s_w > 0.0 && (g.wing_mode & 2)) {
            // The vertical (body z) part of the feedback the input low-pass has not passed yet goes to the
            // attitude now: in wing-borne flight the attitude IS the vertical force actuator.
            const Vec3 nz = R_.col(2);
            double dz = ((F_req - F_ff) - F_fb_lp_).dot(nz);
            if (g.wing_z_hz > 0.0) {
                wz_lp_ += (1.0 - std::exp(-dt * 2.0 * M_PI * g.wing_z_hz)) * (dz - wz_lp_);
                dz = wz_lp_;
            }
            F_cfg_lp_ += s_w * dz * nz;
        } else {
            wz_lp_ = 0.0;
        }
        v_air_lp_ += ac * (v_air_W - v_air_lp_);
        Mat3 sigma = air_.gustCovariance();
        if (g.gust_from_dob) {
            // Back to a gust-VELOCITY covariance through the airframe's own
            // admittance at the current attitude (regularised: in hover the
            // admittance is small and the inverse would amplify noise), so the
            // configuration can project it forward through the admittance of
            // each CANDIDATE attitude.
            Act u_aero = x_act;
            for (int i = AIL_L; i <= RUD; ++i) { u_aero(i) = 0.0; }
            for (int i = W0; i <= W2; ++i) { u_aero(i) = 0.0; }
            const Mat3 S = solver_.gustAdmittance(R_, v_air_lp_, u_aero);
            const double l2 = g.gust_admittance_floor * g.gust_admittance_floor;
            const Mat3 Sinv = (S.transpose() * S + l2 * Mat3::Identity()).inverse() * S.transpose();
            sigma = Sinv * C_F_ * Sinv.transpose();
            sigma = 0.5 * (sigma + sigma.transpose());
        }
        if (gust_override_) { sigma = gust_sigma_; }
        diag_.gust_sigma = sigma;
        // Yaw demand for the differential-tilt margin: the attitude loop's last
        // yaw moment, low-passed, against the front pair's modelled thrust.
        const RotorStates rs_now = rotorStates(m, x_act, v_air_b, omega_);
        {
            // Steady yaw moment the actuators must cancel: the airframe's own
            // aerodynamic yaw moment with the surfaces centred and the
            // nacelles together, plus the measured residual. Not the attitude
            // loop's demand, whose error terms would feed the margin back.
            Act u0 = x_act;
            const double common = 0.5 * (x_act(CHI0) + x_act(CHI1));
            u0(CHI0) = u0(CHI1) = common;
            for (int i = AIL_L; i <= RUD; ++i) { u0(i) = 0.0; }
            u0(W0) = u0(W1) = 0.5 * (x_act(W0) + x_act(W1));
            const double mz_air = totalWrench(m, u0, v_air_b, Vec3::Zero()).M.z() + tau_d.z();
            mz_lp_ += ac * (std::abs(mz_air) - mz_lp_);
            mz_air_signed_ += ac * (mz_air - mz_air_signed_);
        }
        solver_.setYawDemand(mz_lp_, rs_now[0].thrust + rs_now[1].thrust, 0.215,
                             0.5 * m.rho * v_air_lp_.squaredNorm());
        // Graceful degradation (yaw governor): a heading the yaw actuators
        // cannot hold YIELDS, like a slipping clutch, in the direction the
        // aerodynamic moment pushes (toward the wind), at a rate set by the
        // yaw the allocation could not deliver; when the deficit is gone it
        // returns slowly. Equilibrium: the heading closest to the commanded
        // one at which the yaw can be held. (Relaxing the heading WEIGHT
        // instead was measured to limit-cycle: release, weathervane, recapture
        // through broadside, saturate again.)
        yaw_deficit_ += ac * (std::abs(alloc_.residual()(5)) - yaw_deficit_);
        const double hw = heading_weight_;
        {
            // Only a PINNED heading needs the governor: a free one already
            // weathervanes through the configuration's sideslip term.
            const double excess = (hw > 0.0) ? yaw_deficit_ - g.yaw_deficit_free : -1.0;
            if (excess > 0.0) {
                const double dir = (mz_air_signed_ >= 0.0) ? 1.0 : -1.0;
                heading_offset_ += g.yaw_yield_gain * excess * dir * dt;
            } else {
                const double step = std::min(std::abs(heading_offset_), g.yaw_return_rate * dt);
                heading_offset_ -= (heading_offset_ > 0.0 ? step : -step);
            }
            heading_offset_ = std::clamp(heading_offset_, -M_PI, M_PI);
        }
        diag_.heading_offset = heading_offset_;
        solver_.setReferenceSpeed(v_r_.head<2>().norm());
        {
            const double vrh = v_r_.head<2>().norm();
            solver_.setReferenceDecel(vrh > 0.5 ? -a_r_.head<2>().dot(v_r_.head<2>()) / vrh : 0.0);
        }
        solver_.setMomentBias(tau_d);
        if (cfg_.headroom.mode == 3) {
            const Mat3 &Cb = solver_.diagnostics().gust_force_cov;   // last cycle's, at the last solution
            Eigen::Matrix2d S2;
            S2 << Cb(0, 0), Cb(0, 2), Cb(2, 0), Cb(2, 2);
            headroom_.setShape(S2);
        }
        // In wing-borne flight the rotors are not asked for vertical force (split above), so they hold no
        // lift margin: one with the rotors carrying lift at speed is what tilted the nacelles off cruise.
        double keep = g.wing_lift_keep;
        {
            const double V = std::max(v_air_b.norm(), 5.0);
            const double sw = std::sqrt(std::max(C_F_(2, 2), 0.0)) / (0.5 * m.rho * V * g.wing_scla);
            diag_.gust_w_est = sw;
            if (g.wing_gust_hi > g.wing_gust_lo) {
                keep = std::max(keep, std::clamp((sw - g.wing_gust_lo) / (g.wing_gust_hi - g.wing_gust_lo), 0.0, 1.0));
            }
        }
        const double lift_keep = (g.wing_mode & 1) ? 1.0 - s_w * (1.0 - keep) : 1.0;
        solver_.setLiftReserveScale(lift_keep);
        if (cfg_.headroom.mode > 0) {
            const Vec3 &Fpl = solver_.diagnostics().F_p;
            const Eigen::Vector2d F2(Fpl.x(), Fpl.z());
            const double bk = solver_.backAngle();
            const double up_scale = (g.wing_mode & 16) ? 1.0 : lift_keep;   // bit 16: already in the shape
            const auto &hs = cfg_.headroom.scale;
            solver_.setMargins(true, hs[0] * up_scale * headroom_.margin(Headroom::kUp, F2, bk),
                               hs[1] * headroom_.margin(Headroom::kBack, F2, bk),
                               hs[2] * headroom_.margin(Headroom::kMax, F2, bk));
        }
        if (fault_mode_) { solver_.setActuatorLimits(alloc_.dynamics().lo, alloc_.dynamics().hi); }
        if (std::isfinite(pitch_r_)) {   // the sector of the attitudes flown before does not apply after an imposed one: found again
            envelope_.clear();
            solver_.setTiltBand(std::nan(""), std::nan(""));
        } else if (fault_mode_ && g.fault_envelope) {
            // the sector of propulsive directions the faulted actuators reach with the moments balanced, searched
            // from the current plan's direction toward the tilt stops
            Vec3 Fp = solver_.diagnostics().F_p;
            if (g.fault_envelope_trim && trim_.ok) {   // the steady trim's propulsive force at this airspeed
                const RotorStates rt = rotorStates(m, trim_.u(), Vec3(v_air_b.norm(), 0.0, 0.0), Vec3::Zero());
                Fp.setZero();
                for (int i = 0; i < 3; ++i) { Fp += rt[i].thrust * rt[i].axis; }
            }
            envelope_.step(m, alloc_.dynamics().lo, alloc_.dynamics().hi, v_air_b, Fp.norm(),
                           std::atan2(Fp.x(), std::max(Fp.z(), 1e-3)), m.tilt_min, m.tilt_max, x_act);
            if (envelope_.ready()) {
                solver_.setTiltBand(envelope_.back(), envelope_.fwd());
                diag_.tilt_band = Eigen::Vector2d(std::isnan(envelope_.back()) ? solver_.backAngle() : envelope_.back(),
                                                  std::isnan(envelope_.fwd()) ? M_PI / 2 : envelope_.fwd());
            }
        }
        Mat3 R_d = solver_.solve(F_cfg_lp_, v_air_lp_, sigma, x_act, psi_r_ + heading_offset_, hw, dt, &R_);
        if (fault_mode_ && g.fault_joint) {
            const double V = v_air_lp_.norm();
            const double b = std::clamp((g.fault_joint_v_hi - V) / std::max(g.fault_joint_v_hi - g.fault_joint_v_lo, 1e-3), 0.0, 1.0);
            if (b > 0.0) {
                const Mat3 Rj = jointAttitude(R_d, F_cfg_lp_, v_air_lp_, tau_d, x_act, g);
                const Eigen::AngleAxisd aa(R_d.transpose() * Rj);
                R_d = R_d * Eigen::AngleAxisd(b * aa.angle(), aa.axis()).toRotationMatrix();
            } else { joint_init_ = false; }
        }
        if (fault_mode_ && g.fault_tau > 0.0) {   // exponential approach to L2's attitude, rate capped
            if (!slew_init_) { R_s_ = first_ ? R_ : R_d_prev_; slew_init_ = true; }
            const Eigen::AngleAxisd aa(R_s_.transpose() * R_d);
            const double step = std::min({aa.angle() * dt / g.fault_tau, g.fault_slew * dt, aa.angle()});
            R_s_ = R_s_ * Eigen::AngleAxisd(step, aa.axis()).toRotationMatrix();
            R_d = R_s_;
        }
        if (ext_att_) { R_d = solver_.imposeRollPitch(ext_roll_, ext_pitch_, F_cfg_lp_, v_air_lp_, x_act); }
        if (std::isfinite(pitch_r_)) { R_d = R_s_ = solver_.imposePitch(R_, pitch_r_, F_cfg_lp_, v_air_lp_, x_act, g.dive_path_heading); }
        diag_.mz_demand = mz_lp_;
        diag_.yaw_margin = solver_.yawMargin();
        diag_.heading_weight = hw;
        diag_.F_cfg = F_cfg_lp_;
        diag_.handback = handback_;
        diag_.R_d = R_d;
        diag_.F_infeasible_W = R_d * solver_.diagnostics().F_infeasible;

        // Reference rate: finite difference of R_d, low-passed.
        Vec3 omega_ref = Vec3::Zero();
        if (!first_) {
            const Mat3 Rdot = (R_d - R_d_prev_) / dt;
            const Mat3 W = 0.5 * (R_d.transpose() * Rdot - Rdot.transpose() * R_d);
            omega_ref = Vec3(W(2, 1), W(0, 2), W(1, 0));
        }
        if (std::isfinite(pitch_r_)) { omega_ref.setZero(); }   // the nearest heading follows the aircraft: its rate is not a reference
        first_ = false;
        R_d_prev_ = R_d;
        const double ar = 1.0 - std::exp(-dt * 2.0 * M_PI * g.omega_ref_hz);
        omega_ref_f_ += ar * (omega_ref - omega_ref_f_);
        diag_.omega_ref = omega_ref_f_;

        // ---- L3: attitude, then one allocation ----
        const Mat3 eRm = 0.5 * (R_d.transpose() * R_ - R_.transpose() * R_d);
        const Vec3 e_R(eRm(2, 1), eRm(0, 2), eRm(1, 0));
        const Vec3 omega_ref_b = R_.transpose() * R_d * omega_ref_f_;
        const Vec3 e_W = omega_ - omega_ref_b;
        Vec3 K_R = g.K_R, K_W = g.K_W;
        if (s_w > 0.0 && g.wing_pitch_bw > 1.0) {
            K_R(1) *= 1.0 + s_w * (g.wing_pitch_bw * g.wing_pitch_bw - 1.0);
            K_W(1) *= 1.0 + s_w * (g.wing_pitch_bw - 1.0);
        }
        Vec3 nu = -K_R.cwiseProduct(e_R) - K_W.cwiseProduct(e_W);
        if (g.att_law != 0) {
            const Vec3 lam_R = K_R.cwiseQuotient(K_W);
            const Vec3 s_R = e_W + lam_R.cwiseProduct(e_R);
            if (grounded_) { w_R_.setZero(); }
            px4_offboard::StaGains gr;
            gr.k1 = g.k1_R; gr.k2 = g.k2_R;
            const bool msat = (alloc_.saturationMask() & (1 << 11)) != 0 || contact_;
            const Vec3 u_R = px4_offboard::staReachingStep(s_R, w_R_, gr, g.sta_R_limit, msat, dt);
            nu = (g.att_law == 1) ? Vec3(-K_W.cwiseProduct(s_R) + u_R)
                                  : Vec3(-lam_R.cwiseProduct(e_W) + u_R);
        }
        // Adaptive effectiveness: regress what the aircraft did on what the model said the actuators did,
        // both through the same 8 Hz filter, high-passed so a steady disturbance does not enter.
        if (g.indi_classical && g.eff_forget > 0.0) {
            const double ah = 1.0 - std::exp(-dt * 2.0 * M_PI * g.eff_hp_hz);
            if (!eff_init_) { eff_mod_slow_ = t_mod_lp_; eff_meas_slow_ = jwd_lp_; eff_init_ = true; }
            eff_mod_slow_ += ah * (t_mod_lp_ - eff_mod_slow_);
            eff_meas_slow_ += ah * (jwd_lp_ - eff_meas_slow_);
            if (!grounded_ && imu_fresh_) {
                const Vec3 Jd = m.inertia.diagonal();
                eff_.update((t_mod_lp_ - eff_mod_slow_).cwiseQuotient(Jd), (jwd_lp_ - eff_meas_slow_).cwiseQuotient(Jd));
            }
        }
        const double theta = !g.indi_classical ? 1.0 : (g.eff_forget > 0.0 ? eff_.scale() : g.eff_theta_fixed);
        diag_.eff_theta = theta;
        Vec3 theta_v = Vec3::Constant(theta);
        if (g.indi_classical && g.lockin) {
            // the known dither, and lock-in demodulation of the modelled and measured torque at its frequency
            const double al = 1.0 - std::exp(-dt / std::max(g.lockin_tau, 1e-3));
            const double ao = 1.0 - std::exp(-dt * 2.0 * M_PI * g.lockin_out_hz);
            const Vec3 Jd = m.inertia.diagonal();
            for (int i = 0; i < 3; ++i) {
                const double ph = 2.0 * M_PI * g.dither_hz(i) * lock_t_;
                if (!grounded_) { nu(i) += g.dither_amp(i) * std::sin(ph); }
                if (!grounded_ && !contact_ && imu_fresh_) {
                    const std::complex<double> ref = std::polar(1.0, -ph);
                    lz_mod_[i] += al * (Wm.M(i) / Jd(i) * ref - lz_mod_[i]);
                    lz_meas_[i] += al * (t_meas(i) / Jd(i) * ref - lz_meas_[i]);
                    if (std::abs(lz_mod_[i]) > g.lockin_gate * 0.5 * g.dither_amp(i)) {
                        // the COMPLEX ratio is averaged: the part of the measurement not coherent with the dither is
                        // zero-mean in it, whereas it would bias a magnitude upward (|signal + noise| > |signal|)
                        r_avg_[i] += ao * (lz_meas_[i] / lz_mod_[i] - r_avg_[i]);
                        double mag = std::abs(r_avg_[i]);
                        if (g.lockin_lag) {
                            const double w = 2.0 * M_PI * g.dither_hz(i);
                            lag_ax_(i) = std::clamp(std::tan(std::clamp(-std::arg(r_avg_[i]), 0.0, 1.3)) / w, 0.0, g.lockin_lag_max);
                            mag *= std::sqrt(1.0 + w * w * lag_ax_(i) * lag_ax_(i));
                        }
                        theta_ax_(i) = std::clamp(mag, g.eff_theta_min, g.eff_theta_max);
                        ++lock_updates_;
                    }
                }
            }
            lock_t_ += dt;
            theta_v = theta_ax_;
        }
        diag_.eff_theta = theta_v.mean();
        const Vec3 tau_req = (g.indi_classical && !contact_)
            ? Vec3(t_mod_lp_ + (m.inertia * nu - jwd_lp_ - m.inertia * omega_.cross(omega_ref_b)).cwiseQuotient(theta_v))
            : Vec3(m.inertia * nu + omega_.cross(m.inertia * omega_) - m.inertia * omega_.cross(omega_ref_b) - tau_d);
        diag_.e_R = e_R;
        diag_.tau_req = tau_req;
        tau_prev_ = tau_req;

        Wrench target;
        // Direct force: the full demand at the CURRENT attitude. The ablation
        // asks only for what the attitude already points along (classical
        // cascade: thrust along body z, plus the attitude's own share).
        if (cfg_.direct_force) {
            target.F = R_.transpose() * F_dir2_;
        } else {
            const Vec3 Fp_d = solver_.diagnostics().F_p;   // propulsion at R_d
            const Vec3 Fa = R_.transpose() * aeroForceWorld(m, R_, x_act, v_air_W);
            target.F = Fa + Fp_d;   // nominal configuration only
            target.F.z() = (R_.transpose() * F_dir2_).z();   // thrust still closes height
        }
        target.M = tau_req;

        // Efficiency in the null space: the common tilt is pulled toward the
        // direction of the propulsive force needed NOW (target minus the
        // aerodynamics at the current state), so among the actuator
        // combinations that make the same wrench the allocator settles on the
        // one that points the thrust where it is wanted. The wrench rows
        // dominate, so the direct-force response is unchanged.
        {
            const Vec3 F_aero_b = Wm.F - propulsionWrench(m, rotorStates(m, x_act, v_air_b, omega_)).F;
            const Vec3 Fp_now = target.F - F_aero_b;
            // Headroom statistics: the fast channel's demand against the plan.
            if (!grounded_) {
                const Vec3 &Fpl = solver_.diagnostics().F_p;
                double z_dem = Fp_now.z();
                if (s_w > 0.0 && (g.wing_mode & 24)) {   // only the vertical deviation the fast channel is asked for
                    const double r_z = (g.wing_mode & 16) ? lift_keep : 1.0 - s_w * (1.0 - g.wing_fz_weight);
                    z_dem = Fpl.z() + r_z * (Fp_now.z() - Fpl.z());
                }
                headroom_.update(Eigen::Vector2d(Fpl.x(), Fpl.z()), Eigen::Vector2d(Fp_now.x(), z_dem),
                                 solver_.backAngle(), solver_.thrustMax(), dt);
            }
            {
                const Vec3 &Fpl = solver_.diagnostics().F_p;
                const Eigen::Vector2d F2(Fpl.x(), Fpl.z());
                const double bk = solver_.backAngle();
                for (int i = 0; i < 3; ++i) {
                    diag_.hr_margin(i) = headroom_.margin(i, F2, bk);
                    diag_.hr_kappa(i) = headroom_.kappa(i);
                }
                diag_.hr_plan_ok = headroom_.planOk();
                // Bits 0-2: constraint violations; 3-5: deviation exceeded its predicted margin (score 1);
                // 6-8: plan short of its margin; 9: the margined configuration sits on its attitude budget.
                int bits = 0;
                for (int i = 0; i < 3; ++i) {
                    bits |= (headroom_.violated(i) ? 1 : 0) << i;
                    bits |= (headroom_.exceeded(i) ? 1 : 0) << (3 + i);
                    bits |= (headroom_.shortfall(i) ? 1 : 0) << (6 + i);
                }
                bits |= (solver_.diagnostics().trust_active ? 1 : 0) << 9;
                diag_.hr_viol = bits;
            }
            double gamma = std::clamp(std::atan2(Fp_now.x(), std::max(Fp_now.z(), 0.1)),
                                      m.tilt_min, m.tilt_max);
            if (s_w > 0.0 && (g.wing_mode & 4)) {   // wing-borne: toward the PLANNED propulsive direction
                const Vec3 &Fpl = solver_.diagnostics().F_p;
                const double g_plan = std::clamp(std::atan2(Fpl.x(), std::max(Fpl.z(), 0.1)), m.tilt_min, m.tilt_max);
                gamma = (1.0 - s_w) * gamma + s_w * g_plan;
            }
            Act pref = Act::Zero();
            for (int i = 0; i < 3; ++i) { pref(i) = m.rotors[i].w_min; }
            pref(CHI0) = pref(CHI1) = gamma;
            if (cfg_.config.joint) {   // the joint solution's tilts are the null-space target
                pref(CHI0) = solver_.jointActuators()(CHI0);
                pref(CHI1) = solver_.jointActuators()(CHI1);
            }
            alloc_.setPreferred(pref);
        }
        // Tail rotor parked in wing-borne FLIGHT (the elevator takes pitch),
        // on the dynamic pressure of the PLANNED speed: a vehicle hovering in
        // a strong wind keeps its hover pitch actuator (parking it on the
        // airspeed left an 8 m/s headwind hover on a saturated elevator).
        // ... but NOT while a direct-lift reserve is held: front-rotor lift
        // alone (x = +0.20 m) pitches the nose up 0.2 N m per newton, and with
        // the tail parked only the elevator can answer -- it sat pinned at
        // -44.7 deg through turbulent cruise. All three rotors in hover
        // proportion (2:1 about the CG) make lift with no pitching moment.
        AllocatorWeights aw = cfg_.alloc;
        if (std::isfinite(pitch_r_)) { aw.wrench.head<3>() *= g.dive_force_weight; }   // the moments first while the attitude is imposed
        const double v_plan = v_r_.norm();
        const double q = 0.5 * m.rho * std::min(v_air_b.squaredNorm(), v_plan * v_plan);
        const double reserve_hold = std::clamp(solver_.diagnostics().reserve_z / g.tail_reserve_n, 0.0, 1.0);
        aw.reg(W2) = cfg_.alloc.reg(W2) + 0.05 * std::min(1.0, q / g.tail_off_q) * (1.0 - reserve_hold);
        if (s_w > 0.0 && (g.wing_mode & 4)) {
            aw.wrench(2) *= 1.0 - s_w * (1.0 - g.wing_fz_weight);
            aw.reg(CHI0) += s_w * g.wing_tilt_reg;
            aw.reg(CHI1) += s_w * g.wing_tilt_reg;
            aw.fz_sat = cfg_.alloc.fz_sat + s_w * g.wing_fz_sat;
        }
        long fault_budget = cfg_.gains.fault_eval_budget > 0 ? cfg_.gains.fault_eval_budget
                                                               : std::numeric_limits<long>::max();
        const long fault_budget0 = fault_budget;
        if (fault_mode_ && !band_.complete()) {   // at most one airspeed of the survivability map per cycle
            if (!band_.started()) {
                SurvivableBandConfig bc;
                bc.speed_margin = g.fault_speed_margin; bc.ceiling_margin = g.fault_ceiling_margin;
                bc.vmax = g.fault_map_vmax; bc.dv = g.fault_map_dv;
                bc.peak = g.fault_map_peak; bc.peak_hard = g.fault_map_peak_hard;
                bc.outward = g.fault_map_outward;
                bc.stagnation = g.fault_trim_stagnation;
                band_.configure(bc);
                band_.start(m, alloc_.dynamics().lo, alloc_.dynamics().hi, v_air_b.norm());
            }
            band_.step(fault_budget);
        }
        if (fault_mode_ && cfg_.gains.fault_sideslip) {   // the trim at the current airspeed, started at 5 Hz
            if (trim_tick_-- <= 0 && !trim_job_.running()) {
                trim_tick_ = 19;
                trim_job_.setStagnation(cfg_.gains.fault_trim_stagnation, 1e-3);
                trim_job_.start(m, alloc_.dynamics().lo, alloc_.dynamics().hi, v_air_b.norm(),
                                trim_.ok ? &trim_ : nullptr, 0);
            }
            if (trim_job_.running() && trim_job_.advance(fault_budget)) {
                trim_ = trim_job_.result();
                solver_.setSideslipTarget(trim_.ok ? trim_.sideslip() : 0.0);
            }
        }
        fault_evals_ = (fault_budget0 == std::numeric_limits<long>::max())
                           ? std::numeric_limits<long>::max() - fault_budget : fault_budget0 - fault_budget;
        alloc_.setWeights(aw);
        const Act &cmd = alloc_.step(target, v_air_b, omega_);
        diag_.R_alloc = R_;
        diag_.alloc_saturated = alloc_.saturated();
        if (refine_t_ >= 0.0) {   // declared rotor losses are re-estimated for a few seconds after any declaration
            refine_t_ += dt;
            if (refine_t_ > g.fdi.window && std::fmod(refine_t_, 0.5) < dt) {
                bool changed = false;
                for (int i = 0; i < 3; ++i) {
                    if (declared_keep_[i] >= 1.0) { continue; }
                    // relative to the current model, up to giving the rotor back its nominal thrust
                    const double k0 = declared_keep_[i];
                    const double rel = fdi_.lossRefit(i, dt, k0 > 0.0 ? 1.0 / k0 : 1.0);
                    if (std::isnan(rel)) { continue; }
                    double keep = (k0 > 0.0) ? k0 * rel : 0.0;
                    if (keep < 0.15) { keep = 0.0; }
                    if (keep > 0.9) { keep = 1.0; }   // a declaration revised away
                    if (std::abs(keep - k0) > 0.1) {
                        const FaultDetector::Vec6 c = fdi_.lossCorrection(i, k0 > 0.0 ? keep / k0 : 1.0);
                        f_mod_lp_ += c.head<3>(); t_mod_lp_ += c.tail<3>();   // observers agree with the revised model
                        declared_keep_[i] = keep;
                        setRotorEffectiveness(i, keep);
                        revisions_.push_back({i, keep});
                        changed = true;
                    }
                }
                if (changed) { fdi_.setModel(cfg_.model); fdi_.rearm(); }
            }
            if (refine_t_ > 5.0) { refine_t_ = -1.0; }
        }
        if (fdi_pending_) {   // a declared fault reconfigures the controller from the next cycle
            fdi_pending_ = false;
            const FaultHypothesis h = pending_;
            // the observers' filtered model takes the declared fault at once (the residual and the disturbance
            // estimates then agree with the new model, instead of after the filters' time constants)
            if (h.kind == FaultHypothesis::kNone || h.act < 0) { return cmd; }
            declared_.push_back(h);
            f_mod_lp_ += pending_corr_.head<3>();
            t_mod_lp_ += pending_corr_.tail<3>();
            refine_t_ = 0.0;   // every declaration reopens the refit of the declared losses
            if (h.kind == FaultHypothesis::kLoss) {
                setRotorEffectiveness(h.act, h.value);
                declared_keep_[h.act] = h.value;
            } else {   // the command is stuck at the value; the actuator is at the reported position on its way there
                alloc_.jamActuator(h.act, h.value, h.position);
                if (h.act == AIL_L) { alloc_.jamActuator(AIL_R, -h.value, -h.position); }
                enterFaultMode();
            }
            fdi_.setModel(cfg_.model);
            fdi_.rearm();
        }
        return cmd;
    }
    const FaultDetector &faultDetector() const { return fdi_; }

    // The fault-mode joint L2 (quad-plane redesign, ported): roll, pitch and the 9 actuators at the heading of R_sol,
    // so that the actuators that remain make F_W (world) with the moments balanced against the measured bias tau_d,
    // with motor margin. Residual: force [1/N]; moments [w per N m]; rotor speed above 80 % of its maximum [1 per
    // fraction] plus a small power term; tilts and surfaces near zero [0.02/rad]; roll and pitch near the previous
    // plan [0.5/rad: no branch jumps]. Box-constrained Gauss-Newton, warm-started; the first plan starts from the
    // faulted trim when there is one.
    Mat3 jointAttitude(const Mat3 &R_sol, const Vec3 &F_W, const Vec3 &v_air_W, const Vec3 &tau_d, const Act &x_act,
                       const UnifiedGains &g) {
        constexpr int N = kNumAct + 2, NR = 6 + 3 + 3 + kNumAct - 3 + 2;
        using VecN = Eigen::Matrix<double, N, 1>;
        using VecR = Eigen::Matrix<double, NR, 1>;
        const VehicleModel &m = cfg_.model;
        const double psi = std::atan2(R_sol(1, 0), R_sol(0, 0));
        auto rot = [](double ph, double th, double ps) {
            return Mat3((Eigen::AngleAxisd(ps, Vec3::UnitZ()) * Eigen::AngleAxisd(th, Vec3::UnitY()) *
                         Eigen::AngleAxisd(ph, Vec3::UnitX())).toRotationMatrix());
        };
        VecN lo, hi, sc;
        lo.head<kNumAct>() = alloc_.dynamics().lo; hi.head<kNumAct>() = alloc_.dynamics().hi;
        lo(kNumAct) = -60.0 * M_PI / 180.0; hi(kNumAct) = 60.0 * M_PI / 180.0;
        lo(kNumAct + 1) = -45.0 * M_PI / 180.0; hi(kNumAct + 1) = 45.0 * M_PI / 180.0;
        for (int j = 0; j < kNumAct; ++j) { sc(j) = std::max(0.5 * (hi(j) - lo(j)), j < 3 ? 100.0 : 0.05); }
        sc(kNumAct) = sc(kNumAct + 1) = 0.5;
        if (!joint_init_) {
            uj_ = x_act; phj_ = std::atan2(R_sol(2, 1), R_sol(2, 2)); thj_ = std::asin(std::clamp(-R_sol(2, 0), -1.0, 1.0));
            if (trim_.ok) { uj_ = trim_.u(); phj_ = trim_.roll(); thj_ = trim_.pitch(); }
            joint_init_ = true;
        }
        const double ph0 = phj_, th0 = thj_;
        auto res = [&](const VecN &y) {
            VecR r = VecR::Zero();
            const Mat3 R = rot(y(kNumAct), y(kNumAct + 1), psi);
            const Act u = y.head<kNumAct>();
            const Wrench w = totalWrench(m, u, R.transpose() * v_air_W, Vec3::Zero());
            r.head<3>() = R * w.F - F_W;
            r.segment<3>(3) = g.fault_joint_w_moment * (w.M + tau_d);
            int k = 6;
            for (int i = 0; i < 3; ++i) {
                const bool live = m.rotors[i].k > 0.0;
                const double wm = m.rotors[i].w_max;
                r(k++) = live ? std::max(0.0, u(i) - 0.8 * wm) / wm : 0.0;
                r(k++) = live ? 0.05 * u(i) / wm : 0.0;
            }
            for (int j = 3; j < kNumAct; ++j) { r(k++) = 0.02 * u(j); }
            r(k++) = 0.5 * (y(kNumAct) - ph0); r(k++) = 0.5 * (y(kNumAct + 1) - th0);
            return r;
        };
        VecN y; y.head<kNumAct>() = uj_; y(kNumAct) = phj_; y(kNumAct + 1) = thj_;
        y = y.cwiseMax(lo).cwiseMin(hi);
        VecR r = res(y);
        double c = r.squaredNorm();
        for (int it = 0; it < g.fault_joint_iters; ++it) {
            Eigen::Matrix<double, Eigen::Dynamic, N> A(NR, N);
            for (int j = 0; j < N; ++j) {
                if (lo(j) == hi(j)) { A.col(j).setZero(); continue; }
                VecN yp = y; const double h = 1e-4 * sc(j); yp(j) += h;
                A.col(j) = (res(yp) - r) / h * sc(j);
            }
            VecN dlo, dhi;
            for (int j = 0; j < N; ++j) {
                dlo(j) = std::max((lo(j) - y(j)) / sc(j), -0.3); dhi(j) = std::min((hi(j) - y(j)) / sc(j), 0.3);
            }
            const Eigen::VectorXd bvec = -r;
            VecN d = solveBoxLS<N>(A, bvec, dlo, dhi, 1e-9);
            bool ok = false;
            for (int ls = 0; ls < 5; ++ls) {
                const VecN yn = (y + d.cwiseProduct(sc)).cwiseMax(lo).cwiseMin(hi);
                const VecR rn = res(yn);
                if (rn.squaredNorm() < c) { y = yn; r = rn; c = rn.squaredNorm(); ok = true; break; }
                d *= 0.5;
            }
            if (!ok) { break; }
        }
        uj_ = y.head<kNumAct>(); phj_ = y(kNumAct); thj_ = y(kNumAct + 1);
        return rot(phj_, thj_, psi);
    }
    const std::vector<FaultHypothesis> &declaredFaults() const { return declared_; }
    const std::vector<std::pair<int, double>> &lossRevisions() const { return revisions_; }

    const UnifiedDiagnostics &diagnostics() const { return diag_; }
    const ConfigDiagnostics &configDiagnostics() const { return solver_.diagnostics(); }
    // Study switches (off unless called): roll and pitch planned by another controller, and the actuators driven
    // by another allocation when this controller only plans.
    // Wings level at this pitch [rad], nose down positive (z-up axes); NaN: the configuration layer decides.
    void setReferencePitch(double pitch) { pitch_r_ = pitch; }
    void setExternalAttitude(double roll, double pitch) { ext_att_ = true; ext_roll_ = roll; ext_pitch_ = pitch; }
    void overrideActuators(const Act &x_seen, const Act &cmd) { alloc_.overrideState(x_seen, cmd); }
    const WrenchAllocator &allocator() const { return alloc_; }
    const Vec3 &staState() const { return w_sta_; }
    const Headroom &headroom() const { return headroom_; }

private:
    UnifiedConfig cfg_;
    VehicleModel configured_model_;   // the model before any fault reconfiguration
    bool fault_mode_ = false;
    Act uj_ = Act::Zero();            // fault-mode joint L2 plan: actuators, roll, pitch
    double phj_ = 0.0, thj_ = 0.0;
    bool joint_init_ = false, slew_init_ = false;
    Mat3 R_s_ = Mat3::Identity();     // fault-mode attitude command approaching L2's
    FaultTrim::Result trim_;
    TrimJob trim_job_;
    long fault_evals_ = 0;   // trim-work model evaluations in the last cycle
    int trim_tick_ = 0;
    SurvivableBand band_;   // survivable airspeed band after a fault
    PropulsiveEnvelope envelope_;   // propulsive sector of the faulted actuators
    FaultDetector fdi_;
    bool fdi_pending_ = false;
    FaultHypothesis pending_;
    FaultDetector::Vec6 pending_corr_ = FaultDetector::Vec6::Zero();
    double refine_t_ = -1.0;
    std::array<double, 3> declared_keep_{{1.0, 1.0, 1.0}};
    std::vector<std::pair<int, double>> revisions_;   // (rotor, keep) after each refit that changed it
    std::vector<FaultHypothesis> declared_;
    void enterFaultMode() {
        band_.clear();   // (re)build the map, also after a further fault
        envelope_.configure(cfg_.gains.envelope);
        fault_mode_ = true;
        trim_tick_ = 0;
        trim_job_ = TrimJob();   // a trim of the previous model is not worth finishing
    }
    double meas_age_ = std::nan("");
    WrenchAllocator alloc_;
    AirDataEstimator air_;
    ConfigSolver solver_;
    Headroom headroom_;
    px4_offboard::StaGains sta_;
    Vec3 w_sta_ = Vec3::Zero();
    bool warm_ = false, warm_trimmed_ = false;
    Vec3 warm_spf_ = Vec3::Zero();
    Vec3 w_R_ = Vec3::Zero();

    // State and measurements.
    Vec3 p_ = Vec3::Zero(), v_ = Vec3::Zero(), omega_ = Vec3::Zero();
    Vec3 p_meas_ = Vec3::Zero(), v_meas_ = Vec3::Zero();
    Mat3 R_ = Mat3::Identity();
    Vec3 a_spf_ = Vec3(0, 0, 9.81), omega_dot_ = Vec3::Zero();
    bool imu_fresh_ = false;
    // Reference.
    Vec3 p_r_ = Vec3::Zero(), v_r_ = Vec3::Zero(), a_r_ = Vec3::Zero();
    double psi_r_ = 0.0;
    Vec3 a_prev_ = Vec3::Zero();
    bool preview_ = false;
    double heading_weight_ = -1.0;
    bool gust_override_ = false;
    bool wind_override_ = false;
    bool grounded_ = false;
    Vec3 wind_true_ = Vec3::Zero();
    Mat3 gust_sigma_ = Mat3::Zero();

    // Filters.
    Vec3 f_meas_lp_ = Vec3::Zero(), f_mod_lp_ = Vec3::Zero();
    Vec3 t_meas_lp_ = Vec3::Zero(), t_mod_lp_ = Vec3::Zero();
    Vec3 jwd_lp_ = Vec3::Zero();   // LPF(J w_dot), classical form only
    px4_offboard::IndiEffectiveness eff_;
    Vec3 eff_mod_slow_ = Vec3::Zero(), eff_meas_slow_ = Vec3::Zero();
    bool eff_init_ = false;
    std::complex<double> lz_mod_[3], lz_meas_[3], r_avg_[3] = {1.0, 1.0, 1.0};
    double lock_t_ = 0.0;
    Vec3 theta_ax_ = Vec3::Ones();
    Vec3 lag_ax_ = Vec3::Zero(), msync_ = Vec3::Zero();
    long lock_updates_ = 0;
    bool dob_init_ = false;
    long n_dob_ = 0, n_fclamp_ = 0, n_tclamp_ = 0;   // airborne cycles, and cycles with an observer bound active
    // Contact mode.
    double h_ag_ = 0.0;
    bool h_ok_ = false, contact_ = false;
    ContactMode cmode_;
    long n_free_ = 0, n_fclamp_free_ = 0, n_tclamp_free_ = 0, n_contact_ = 0;

public:
    // Fraction of airborne cycles on which the force / torque estimate was at its bound
    // (observer form), or would have been (classical form, which has none).
    double forceClampFraction() const { return n_dob_ ? double(n_fclamp_) / n_dob_ : 0.0; }
    double torqueClampFraction() const { return n_dob_ ? double(n_tclamp_) / n_dob_ : 0.0; }
    // Contact mode: share of airborne cycles in contact, episodes, and the would-be bound OUTSIDE contact.
    double contactFraction() const { return n_dob_ ? double(n_contact_) / n_dob_ : 0.0; }
    long contactEpisodes() const { return cmode_.episodes(); }
    double contactOnsetClearance() const { return cmode_.onsetClearance(); }
    double freeForceClampFraction() const { return n_free_ ? double(n_fclamp_free_) / n_free_ : 0.0; }
    double freeTorqueClampFraction() const { return n_free_ ? double(n_tclamp_free_) / n_free_ : 0.0; }
    double effectivenessScale() const { return eff_.scale(); }
    const Vec3 &lockinTheta() const { return theta_ax_; }
    const Vec3 &lockinLag() const { return lag_ax_; }
    long lockinUpdates() const { return lock_updates_; }
    int effectivenessUpdates() const { return eff_.updates(); }

private:
    double pitch_r_ = std::nan("");
    bool ext_att_ = false; double ext_roll_ = 0.0, ext_pitch_ = 0.0;
    bool direct_init_ = false;
    bool gust_init_ = false;
    Vec3 Fd_slow_ = Vec3::Zero();
    Mat3 C_F_ = Mat3::Zero();
    Vec3 F_dir1_ = Vec3::Zero(), F_dir2_ = Vec3::Zero();
    Vec3 F_cfg_lp_ = Vec3::Zero(), F_fb_lp_ = Vec3::Zero(), v_air_lp_ = Vec3::Zero();
    Vec3 handback_ = Vec3::Zero();
    double wz_lp_ = 0.0;
    Vec3 tau_prev_ = Vec3::Zero();
    double mz_lp_ = 0.0;
    double yaw_deficit_ = 0.0;
    double heading_offset_ = 0.0;
    double mz_air_signed_ = 0.0;
    double hover_time_ = 0.0;
    bool cfg_init_ = false;
    Mat3 R_d_prev_ = Mat3::Identity();
    Vec3 omega_ref_f_ = Vec3::Zero();
    bool first_ = true;

    UnifiedDiagnostics diag_;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_CONTROLLER_H
