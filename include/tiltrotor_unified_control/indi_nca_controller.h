#ifndef TILTROTOR_UNIFIED_CONTROL_INDI_NCA_CONTROLLER_H
#define TILTROTOR_UNIFIED_CONTROL_INDI_NCA_CONTROLLER_H

// STATE-OF-THE-ART BASELINE: a unified incremental nonlinear controller with the
// attitude as a virtual actuator, re-implemented after Mancinelli, Remes, de Croon
// and Smeur, "Unified incremental nonlinear controller for the transition control of
// a hybrid dual-axis tilting rotor quad-plane", IEEE T-RO 2024 (arXiv 2311.09185),
// on the T2 model. It shares the vehicle model, the pitot-free air data and the
// latency compensation with UnifiedController, so a comparison isolates the control
// law. What follows the paper:
//
//   - error controller: proportional feedback, position -> speed -> acceleration,
//     saturated per axis in the yaw-rotated control frame (paper: velocity gains
//     1/1/3 s^-1, saturations 3/4/5 m/s^2); attitude -> rate -> angular
//     acceleration, gains scheduled K_v = 1 - 0.03 V_a;
//   - INDI: the measured linear and angular accelerations, the actuator state and
//     the attitude all pass the SAME second-order Butterworth filter (13 rad/s), and
//     the allocation solves f(x0, u) = f(x0, u0) - y_dot0 + y_dot_des with the full
//     nonlinear model, so unmodelled forces cancel to first order;
//   - ONE nonlinear allocation over the physical actuators AND roll/pitch as
//     virtual actuators, cost ||W_v (f - target)||^2 + gamma ||W_u (u - u_d)||^2,
//     solved by box-constrained Gauss-Newton (the paper: SQP, warm-started);
//     u_d = motors at their minimum (weight 3), nacelles toward cruise (weight
//     1.5 V_a), roll/pitch toward level (weight 100 - 15 V_a, bounded);
//   - angle-of-attack protection as pitch bounds above 6 m/s (-5..15 deg), roll
//     bounded at 40 deg, a coordinated-turn yaw-rate law above 4-6 m/s.
// What differs: one loop rate (100 Hz, the node's) instead of 50/220 Hz, actuators
// normalised by their ranges for the secondary objective (the paper's scaling is
// not published), the T2's elevator and rudder added to the variables, and every
// gain retuned for this airframe (by the same automated search as the unified
// controller's). ROS-free, header-only.

#include "tiltrotor_unified_control/common/wrap_angle.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <deque>

#include <eigen3/Eigen/Eigen>

#include "tiltrotor_unified_control/common/sta_reaching_law.h"
#include "tiltrotor_unified_control/air_data.h"
#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/headroom.h"
#include "tiltrotor_unified_control/survivable_band.h"
#include "tiltrotor_unified_control/vehicle_model.h"
#include "tiltrotor_unified_control/wrench_allocator.h"

namespace unified {

struct IndiNcaGains {
    Vec3 kp_pos = Vec3(1.0, 1.0, 1.0);     // position -> speed [1/s]
    Vec3 kv_lin = Vec3(1.0, 1.0, 3.0);     // speed -> acceleration [1/s] (paper)
    Vec3 a_max = Vec3(3.0, 4.0, 5.0);      // forward, lateral, vertical [m/s^2] (paper)
    Vec3 k_att = Vec3(3.0, 3.0, 1.5);      // attitude -> rate [1/s]
    Vec3 k_rate = Vec3(8.0, 8.0, 4.0);     // rate -> angular acceleration [1/s]
    double kv_sched = 0.03;                // K_v = 1 - kv_sched * V_a (paper)
    double filt_wn = 13.0;                 // Butterworth natural frequency [rad/s] (paper)
    double w_lin = 1.0, w_lin_z = 1.6, w_ang = 3.0;   // W_v ratios (paper: .005/.005/.008/.015)
    double gamma = 0.02;                   // secondary-objective weight (normalised units)
    double w_tilt = 1.0;                   // scale on the paper's tilt preference (1.5 V_a)
    double w_att = 1.0;                    // scale on the paper's level-attitude preference (100 - 15 V_a)
    double tilt_pref = 90.0 * M_PI / 180.0;   // preferred nacelle angle (cruise)
    // Differential-tilt regulariser in the secondary objective (0 = the published per-actuator form). On the
    // T2 both nacelles tilt about the same axis, and pricing them separately lets the solve split them (one
    // forward, one up) and hold the split with the surfaces at their stops; our configuration layer has the
    // same term (config_solver.h). Weight relative to the tilt range, like the other secondary weights.
    double w_dtilt = 0.0;
    int iterations = 5;
    double roll_max = 40.0 * M_PI / 180.0;
    double pitch_max = 0.6;
    double alpha_min = -5.0 * M_PI / 180.0, alpha_max = 15.0 * M_PI / 180.0, alpha_prot_speed = 6.0;
    double k_beta = 0.15;                  // sideslip correction [s/m] (paper)
    double k_psi = 1.5;                    // heading -> yaw rate at low speed [1/s]
    double r_max = 45.0 * M_PI / 180.0;    // yaw-rate command limit [rad/s] (PX4's MPC_YAWRAUTO_MAX); <= 0 off
    // OUR translational layer (L1) instead of the published speed-level error controller: the same
    // super-twisting law on s = e_v + Lambda e_p, the same gains and bounds, a_des = a_r - Lambda e_v + u_STA.
    // The published controller tracks commanded speeds/accelerations with low P gains and no position loop;
    // with this the baseline and our controller share L0 and L1 and differ only in how the demand is realised
    // (unified INDI allocation with virtual attitude vs configuration layer + headroom + allocation).
    bool outer_sta = false;
    Vec3 sta_lambda = Vec3(1.5, 1.5, 2.0), sta_k1 = Vec3(0.30, 0.30, 0.40), sta_k2 = Vec3(0.12, 0.12, 0.20);
    Vec3 sta_beta = Vec3(1.05, 1.05, 0.0), sta_w_limit = Vec3(3.0, 3.0, 3.0), sta_accel_max = Vec3(6.0, 6.0, 6.0);
    bool sta_heading_clamp = false;        // bound a_des - a_r in the heading frame with a_max (as the published loop)
    double act_delay = 0.0;                // transport delay node -> actuators in the actuator model [s]. INDI
                                           // needs the actuator state it differences against to be the one the
                                           // plant has; without RPM/servo feedback it must be modelled, delay included.
    double coord_lo = 4.0, coord_hi = 6.0; // coordinated-turn gain ramp [m/s] (paper)
    // OUR CALIBRATED HEADROOM, given to the baseline (hr.mode 0: off, the published form, bit-exact). The same
    // class and settings as the unified controller's: the second moment of the deviation of the propulsive
    // force (rotor thrust, body x-z) from its slow part -- the solution's own propulsive force low-passed at
    // hr_plan_hz, the configuration layer's input bandwidth -- projected on each limit of what tilt and thrust
    // can make, scaled by the online-calibrated quantile. The margins enter the allocation's SECONDARY
    // objective as a soft envelope on the solution's propulsive force (weight hr_weight per thrust_max), so
    // among the solutions meeting the demand the one with headroom is preferred -- through the virtual
    // attitude, as the configuration layer does -- while the primary objective keeps the full range.
    HeadroomConfig hr;
    double hr_weight = 30.0;
    double hr_plan_hz = 3.0;
    double hr_thrust_max = 50.0;           // propulsive force bound [N] (as the configuration layer)
    // CASCADED allocation, after Mancinelli, Voss and Smeur, "Fault tolerant control in over-actuated hybrid
    // tilt-rotor unmanned aerial vehicles", AIAA SciTech 2025 (0: the combined T-RO allocation above, bit-exact).
    // Stage 1 solves the same problem (physical actuators AND roll/pitch) for the LINEAR acceleration demand only,
    // the angular demand set to zero (a steady state at the new attitude); its actuator solution is discarded and
    // its attitude goes to the attitude error controller (proportional on the Euler error, Euler rates mapped to
    // body rates by the full kinematics, their Eq. 11). Stage 2 solves the physical actuators only, at the current
    // attitude, for the linear demand and the attitude controller's angular demand. Not carried over: their
    // per-failure roll-sign constraint (a guard against a local minimum of their airframe's hover solution).
    int cascaded = 0;                      // 1: always; 2: the combined form until a fault is told, then cascaded (as their
                                           // paper uses it: the fault-tolerant scheme on top of the nominal controller)
    // With `cascaded`: after a fault is told, their failure weights (their Table 3, as ratios of their default
    // set, applied to ours): stage 1 motors x7, attitude x0.01, linear accelerations x10 (x, y) and x2 (z),
    // angular x0.1; stage 2 yaw acceleration x0.5.
    bool ftc_weights = true;
    // Study switch, with `cascaded`: stage 1 plans the attitude for a low-passed linear demand (reference
    // acceleration unfiltered, feedback low-passed at this frequency, as our configuration layer) [Hz]; 0 = off.
    double cas_plan_hz = 0.0;
    // Study switches (force-error budget; 0 = off, bit-exact): three elements of our controller given to the baseline.
    double att_ff_hz = 0.0;     // rate of the planned roll and pitch fed forward, low-passed at this frequency [Hz] (ours: 2)
    double ang_filt_hz = 0.0;   // first-order filter of the angular increment instead of filt_wn's [Hz] (ours: 8)
    double inv_tau = 0.0;       // actuators' lag inverted, the solution reached with this common time constant [s] (ours: 0.04)
};

class IndiNcaController {
public:
    static constexpr int NZ = kNumAct + 2;   // actuators + roll, pitch
    using VecZ = Eigen::Matrix<double, NZ, 1>;

    void configure(const VehicleModel &m, const ActuatorDynamics &dyn, const AirDataConfig &air,
                   const IndiNcaGains &g, double dt) {
        m_ = m; dyn_ = dyn; g_ = g; dt_ = dt;
        sta_.k1 = g.sta_k1; sta_.k2 = g.sta_k2; sta_.k4 = Vec3::Zero(); sta_.beta = g.sta_beta;
        air_.configure(m, air);
        reset();
    }
    IndiNcaGains &gains() { return g_; }
    AirDataEstimator &airData() { return air_; }
    // Told of an actuator fault (the standard fault-tolerant INDI: the allocation's model is updated). A rotor
    // keeps `keep` of its thrust; a stuck actuator is pinned at v in the allocation and the actuator model.
    void setRotorEffectiveness(int i, double keep) {
        if (!nominal_saved_) { m_nom_ = m_; nominal_saved_ = true; }
        m_.rotors[i].k = m_nom_.rotors[i].k * keep;
        m_.rotors[i].drag_coef = m_nom_.rotors[i].drag_coef * keep;
        m_.rotors[i].roll_coef = m_nom_.rotors[i].roll_coef * keep;
        fault_ = true;
        air_.setModel(m_);
        band_.clear();
        if (keep <= 0.0) { setActuatorStuck(i, m_.rotors[i].w_min); }
    }
    // The survivable airspeed band (survivable_band.h), built over the cycles after a fault is told.
    const SurvivableBand &band() const { return band_; }
    double airspeed() const { return va_; }
    void setActuatorStuck(int i, double v) {
        stuck_.push_back({i, v});
        band_.clear();
        fault_ = true;
        dyn_.lo(i) = dyn_.hi(i) = v;
        x_(i) = v; cmd_(i) = v;
        for (auto &c : cmd_hist_) { c(i) = v; }
    }
    void reset() {
        Act x0 = Act::Zero();
        x0.head<3>().setConstant(std::sqrt(m_.mass * m_.gravity / 3.0 / m_.rotors[0].k));
        reset(x0);
    }
    void reset(const Act &x0) {
        x_ = x0;
        x_now_ = x0;
        att_ff_.setZero(); ff_init_ = false; ang_init_ = false;
        cmd_ = x_;
        cmd_hist_.clear();
        w_sta_.setZero();
        hr_.configure(g_.hr);
        hr_init_ = false;
        hr_m_.setZero();
        air_.reset();
        init_ = false;
        cas_init_ = false;
        att_cmd_.setZero();
        state_delay_ = 0.0;
    }
    void setStateDelay(double d) { state_delay_ = d; }
    void setState(const Vec3 &p, const Vec3 &v, const Mat3 &R, const Vec3 &w) { p_m_ = p; v_m_ = v; R_ = R; om_ = w; }
    void setImu(const Vec3 &a_spf_b, const Vec3 &omega_dot_b, bool fresh) { a_spf_ = a_spf_b; wdot_ = omega_dot_b; fresh_ = fresh; }
    void setReference(const Vec3 &p, const Vec3 &v, const Vec3 &a, double psi) { pr_ = p; vr_ = v; ar_ = a; psir_ = psi; }
    void setGrounded(bool gnd) { grounded_ = gnd; }
    const Act &actuatorState() const { return x_; }
    const Headroom &headroom() const { return hr_; }
    const Eigen::Vector3d &margins() const { return hr_m_; }

    const Act &update() {
        const double dt = dt_;
        // Latency compensation (identical to UnifiedController).
        const Vec3 acc_W = R_ * a_spf_ - m_.gravity * Vec3::UnitZ();
        const Vec3 p = p_m_ + v_m_ * state_delay_ + 0.5 * acc_W * state_delay_ * state_delay_;
        const Vec3 v = v_m_ + acc_W * state_delay_;
        if (fresh_ && !grounded_) { air_.update(a_spf_, v, R_, om_, x_, dt, ar_); }
        const Vec3 v_air_W = v - air_.wind();
        const double Va = v_air_W.norm();
        va_ = Va;
        const Vec3 eul = euler(R_);

        // ---- Synchronised second-order Butterworth filters (INDI) ----
        VecZ z_meas;
        z_meas << x_, eul(0), eul(1);
        Eigen::Matrix<double, 6, 1> y_meas;
        y_meas << acc_W, wdot_;
        if (!init_) {
            fz1_ = fz2_ = z_meas; fy1_ = fy2_ = y_meas; dfz_.setZero(); dfy_.setZero();
            sol_ = z_meas; att_cmd_ = Vec3(eul(0), eul(1), eul(2));
            init_ = true;
        }
        filt(fz1_, dfz_, z_meas, dt);
        filty(fy1_, dfy_, y_meas, dt);
        const VecZ z0 = fz1_;
        const Eigen::Matrix<double, 6, 1> ydot0 = fy1_;
        if (g_.ang_filt_hz > 0.0) {   // the angular increment through one first-order filter on both sides
            const Vec3 fa = f(z_meas, v_air_W, eul(2)).tail<3>();
            if (!ang_init_ || grounded_) { fa_lp_ = fa; wd_lp_ = grounded_ ? fa : wdot_; ang_init_ = true; }
            const double aa = 1.0 - std::exp(-dt * 2.0 * M_PI * g_.ang_filt_hz);
            fa_lp_ += aa * (fa - fa_lp_);
            wd_lp_ += aa * (wdot_ - wd_lp_);
        }
        if (g_.att_ff_hz > 0.0) {   // rate of the last two planned attitudes
            const Eigen::Vector2d rp = ff_init_ ? Eigen::Vector2d((att_cmd_ - att_prev_).head<2>() / dt) : Eigen::Vector2d(0.0, 0.0);
            att_prev_ = att_cmd_; ff_init_ = true;
            att_ff_ += (1.0 - std::exp(-dt * 2.0 * M_PI * g_.att_ff_hz)) * (rp - att_ff_);
        }

        // ---- Error controller ----
        const double psi = eul(2);
        const Mat3 Rc = Eigen::AngleAxisd(psi, Vec3::UnitZ()).toRotationMatrix();
        const double Kv = std::max(0.3, 1.0 - g_.kv_sched * Va);
        Vec3 a_des;
        if (g_.outer_sta) {   // our L1, identical law and gains
            const Vec3 e_p = p - pr_, e_v = v - vr_;
            const Vec3 s = e_v + g_.sta_lambda.cwiseProduct(e_p);
            if (grounded_) { w_sta_.setZero(); }
            const Vec3 u = px4_offboard::staReachingStep(s, w_sta_, sta_, g_.sta_w_limit, false, dt);
            a_des = ar_ - g_.sta_lambda.cwiseProduct(e_v) + u;
            if (g_.sta_heading_clamp) {
                Vec3 a_c = Rc.transpose() * (a_des - ar_);
                for (int i = 0; i < 3; ++i) { a_c(i) = std::clamp(a_c(i), -g_.a_max(i), g_.a_max(i)); }
                a_des = ar_ + Rc * a_c;
            }
            for (int i = 0; i < 3; ++i) { a_des(i) = std::clamp(a_des(i), -g_.sta_accel_max(i), g_.sta_accel_max(i)); }
        } else {
            const Vec3 v_cmd = vr_ + g_.kp_pos.cwiseProduct(pr_ - p);
            Vec3 a_c = Rc.transpose() * (g_.kv_lin.cwiseProduct(v_cmd - v));
            for (int i = 0; i < 3; ++i) { a_c(i) = std::clamp(a_c(i), -g_.a_max(i), g_.a_max(i)); }
            a_des = ar_ + Rc * a_c;
        }
        // Attitude: the allocation's last virtual roll/pitch; yaw rate from heading
        // tracking at low speed, the coordinated turn at speed.
        const double kc = std::clamp((Va - g_.coord_lo) / std::max(g_.coord_hi - g_.coord_lo, 0.1), 0.0, 1.0);
        const Vec3 v_air_b = R_.transpose() * v_air_W;
        // Desired yaw rate (the paper's psi_dot_d): the reference path's turn rate.
        const double vrh2 = vr_.head<2>().squaredNorm();
        const double psi_dot_d = vrh2 > 1.0 ? (vr_.x() * ar_.y() - vr_.y() * ar_.x()) / vrh2 : 0.0;
        double r_cmd_low = g_.k_psi * wrap(psir_ - psi) + psi_dot_d;
        // The paper's coordinated turn, r = g tan(phi)/V - K_beta v_y, is written in NED/FRD;
        // in ENU/FLU a positive roll banks LEFT-wing-up (a right turn, negative yaw rate)
        // and a positive body-y air velocity is air from the left, so both terms flip.
        double r_cmd_hi = (Va > 1.0 ? -m_.gravity * std::tan(eul(0)) / Va : 0.0) + g_.k_beta * v_air_b.y() +
                          0.5 * g_.k_psi * wrap(psir_ - psi) + psi_dot_d;
        double r_cmd = (1.0 - kc) * r_cmd_low + kc * r_cmd_hi;
        if (g_.r_max > 0.0) { r_cmd = std::clamp(r_cmd, -g_.r_max, g_.r_max); }
        if (imposed_) { r_cmd = 0.0; }   // the heading is free
        Vec3 om_cmd(Kv * g_.k_att(0) * (att_cmd_(0) - eul(0)), Kv * g_.k_att(1) * (att_cmd_(1) - eul(1)), r_cmd);
        if (g_.att_ff_hz > 0.0) { om_cmd(0) += att_ff_(0); om_cmd(1) += att_ff_(1); }
        // Euler-rate to body-rate (small-angle is enough for roll/pitch here)
        const Vec3 nu_ang(Kv * g_.k_rate(0) * (om_cmd(0) - om_(0)), Kv * g_.k_rate(1) * (om_cmd(1) - om_(1)),
                          Kv * g_.k_rate(2) * (om_cmd(2) - om_(2)));
        Eigen::Matrix<double, 6, 1> ydes;
        ydes << a_des, nu_ang;

        // ---- Incremental nonlinear allocation with attitude as virtual actuator ----
        // On the ground the plant cannot answer (the pad holds it), so the increment would
        // wind up; until airborne the allocation inverts the model directly (NDI).
        Eigen::Matrix<double, 6, 1> target = grounded_ ? ydes : Eigen::Matrix<double, 6, 1>(f(z0, v_air_W, psi) - ydot0 + ydes);
        if (g_.ang_filt_hz > 0.0 && !grounded_) { target.tail<3>() = fa_lp_ - wd_lp_ + nu_ang; }
        a_des_ = a_des; lin_target_ = target.head<3>();
        // bounds
        VecZ lo, hi, sc;
        for (int i = 0; i < 3; ++i) { lo(i) = m_.rotors[i].w_min; hi(i) = m_.rotors[i].w_max; sc(i) = 100.0; }
        lo(CHI0) = lo(CHI1) = m_.tilt_min; hi(CHI0) = hi(CHI1) = m_.tilt_max;
        for (int i = AIL_L; i <= RUD; ++i) { lo(i) = -m_.surf_max; hi(i) = m_.surf_max; }
        for (int i = CHI0; i < kNumAct; ++i) { sc(i) = 0.1; }
        for (const auto &f : stuck_) {   // pinned actuators (fault)
            lo(f.first) = hi(f.first) = f.second;
            if (f.first == AIL_L || f.first == AIL_R) {   // one aileron channel: both sides pinned
                const int o = (f.first == AIL_L) ? AIL_R : AIL_L;
                lo(o) = hi(o) = -f.second;
            }
        }
        lo(kNumAct) = -g_.roll_max; hi(kNumAct) = g_.roll_max; sc(kNumAct) = 0.1;
        lo(kNumAct + 1) = -g_.pitch_max; hi(kNumAct + 1) = g_.pitch_max; sc(kNumAct + 1) = 0.1;
        if (Va > g_.alpha_prot_speed) {   // AoA protection: alpha = theta_nose_up - gamma = -theta - gamma
            const double gam = std::asin(std::clamp(v_air_W.z() / std::max(Va, 1e-3), -1.0, 1.0));
            lo(kNumAct + 1) = std::max(lo(kNumAct + 1), -g_.alpha_max - gam);
            hi(kNumAct + 1) = std::min(hi(kNumAct + 1), -g_.alpha_min - gam);
            if (lo(kNumAct + 1) > hi(kNumAct + 1)) { lo(kNumAct + 1) = hi(kNumAct + 1) = 0.5 * (lo(kNumAct + 1) + hi(kNumAct + 1)); }
        }
        // preferred values and weights (secondary objective)
        // The paper's weights (motors 3, tilts 1.5 V_a, roll/pitch 100 - 15 V_a, bounded),
        // applied to actuators normalised by their ranges (attitude in radians), so the
        // level-attitude preference dominates at low speed as in the paper: there the
        // nacelles, not the airframe, make the horizontal force.
        VecZ ud, wu;
        for (int i = 0; i < 3; ++i) { ud(i) = m_.rotors[i].w_min; wu(i) = 3.0 / (m_.rotors[i].w_max - m_.rotors[i].w_min); }
        ud(CHI0) = ud(CHI1) = g_.tilt_pref; wu(CHI0) = wu(CHI1) = g_.w_tilt * 1.5 * Va / (m_.tilt_max - m_.tilt_min);
        for (int i = AIL_L; i <= RUD; ++i) { ud(i) = 0.0; wu(i) = 1.0 / m_.surf_max; }
        const double wa = g_.w_att * std::max(100.0 - 15.0 * Va, 10.0);
        ud(kNumAct) = 0.0; ud(kNumAct + 1) = 0.0; wu(kNumAct) = wu(kNumAct + 1) = wa;
        Eigen::Matrix<double, 6, 1> wv;
        wv << g_.w_lin, g_.w_lin, g_.w_lin_z, g_.w_ang, g_.w_ang, g_.w_ang;
        if (imposed_) { wv.head<3>() *= imposed_fw_; }   // the moments first

        const double wdt = g_.w_dtilt / (m_.tilt_max - m_.tilt_min);
        const int extra = g_.w_dtilt > 0.0 ? 1 : 0;
        const bool hr_on = g_.hr.mode > 0;
        const int hrx = hr_on ? 3 : 0;
        const double hb = m_.tilt_min;   // the backward stop
        if (hr_on) {
            for (int i = 0; i < 3; ++i) { hr_m_(i) = hr_init_ ? hr_.margin(i, fp_plan_, hb) : 0.0; }
        }
        const double whr = std::sqrt(g_.gamma) * g_.hr_weight / g_.hr_thrust_max;
        // Soft envelope on the propulsive force of a candidate solution (secondary objective).
        auto hrRes = [&](const VecZ &zz) {
            const Eigen::Vector2d F = propulsive(zz, v_air_W, psi);
            Eigen::Vector3d r;
            r << whr * over(hr_m_(0) - Headroom::distance(Headroom::kUp, F, hb, g_.hr_thrust_max)),
                 whr * over(hr_m_(1) - Headroom::distance(Headroom::kBack, F, hb, g_.hr_thrust_max)),
                 whr * over(hr_m_(2) - Headroom::distance(Headroom::kMax, F, hb, g_.hr_thrust_max));
            return r;
        };
        VecZ z;
        const bool cas = ext_att_ || g_.cascaded == 1 || (g_.cascaded == 2 && fault_);
        if (cas) {
            z = cascadedSolve(z0, ydot0, a_des, r_cmd, Kv, eul, lo, hi, sc, wv, wu, ud, wdt, v_air_W, psi);
        } else {
        z = sol_.cwiseMax(lo).cwiseMin(hi);
        z(AIL_R) = -z(AIL_L);
        auto cost = [&](const VecZ &zz) {
            const Eigen::Matrix<double, 6, 1> e = wv.cwiseProduct(f(zz, v_air_W, psi) - target);
            const VecZ s = std::sqrt(g_.gamma) * wu.cwiseProduct(zz - ud);
            const double dt_res = std::sqrt(g_.gamma) * wdt * (zz(CHI0) - zz(CHI1));
            const double hr_c = hr_on ? hrRes(zz).squaredNorm() : 0.0;
            return e.squaredNorm() + s.squaredNorm() + dt_res * dt_res + hr_c;
        };
        double c = cost(z);
        for (int it = 0; it < g_.iterations; ++it) {
            const Eigen::Matrix<double, 6, 1> f0 = f(z, v_air_W, psi);
            Eigen::Matrix<double, Eigen::Dynamic, NZ> A(6 + NZ + extra + hrx, NZ);
            Eigen::VectorXd b(6 + NZ + extra + hrx);
            A.setZero();
            const Eigen::Vector3d h0 = hr_on ? hrRes(z) : Eigen::Vector3d::Zero();
            for (int j = 0; j < NZ; ++j) {
                if (j == AIL_R) { continue; }
                VecZ zp = z;
                const double h = 1e-3 * sc(j);
                zp(j) += h;
                if (j == AIL_L) { zp(AIL_R) = -zp(AIL_L); }
                A.block<6, 1>(0, j) = wv.cwiseProduct((f(zp, v_air_W, psi) - f0) / h * sc(j));
                if (hr_on) { A.block<3, 1>(6 + NZ + extra, j) = (hrRes(zp) - h0) / h * sc(j); }
            }
            if (hr_on) { b.tail<3>() = -h0; }
            b.head<6>() = wv.cwiseProduct(target - f0);
            for (int j = 0; j < NZ; ++j) {
                const double w = std::sqrt(g_.gamma) * wu(j);
                A(6 + j, j) = w * sc(j);
                b(6 + j) = w * (ud(j) - z(j));
            }
            if (extra) {
                const double w = std::sqrt(g_.gamma) * wdt;
                A(6 + NZ, CHI0) = w * sc(CHI0);
                A(6 + NZ, CHI1) = -w * sc(CHI1);
                b(6 + NZ) = -w * (z(CHI0) - z(CHI1));
            }
            VecZ dlo, dhi;
            for (int j = 0; j < NZ; ++j) {
                dlo(j) = std::max((lo(j) - z(j)) / sc(j), -3.0);
                dhi(j) = std::min((hi(j) - z(j)) / sc(j), 3.0);
            }
            dlo(AIL_R) = dhi(AIL_R) = 0.0;
            A.row(6 + AIL_R).setZero(); b(6 + AIL_R) = 0.0;
            VecZ d = solveBoxLS<NZ>(A, b, dlo, dhi, 1e-6);
            d(AIL_R) = -d(AIL_L);
            bool ok = false;
            for (int ls = 0; ls < 5; ++ls) {
                VecZ zn = (z + d.cwiseProduct(sc)).cwiseMax(lo).cwiseMin(hi);
                zn(AIL_R) = -zn(AIL_L);
                const double cn = cost(zn);
                if (cn < c) { z = zn; c = cn; ok = true; break; }
                d *= 0.5;
            }
            if (!ok) { break; }
        }
        }   // combined
        sol_ = z;
        if (hr_on && !grounded_ && !cas) {   // the headroom statistics: the solution's propulsive force against its slow part
            const Eigen::Vector2d Fs = propulsive(z, v_air_W, psi);
            if (!hr_init_) { fp_plan_ = Fs; hr_init_ = true; }
            fp_plan_ += (1.0 - std::exp(-dt * 2.0 * M_PI * g_.hr_plan_hz)) * (Fs - fp_plan_);
            hr_.update(fp_plan_, Fs, hb, g_.hr_thrust_max, dt);
        }
        att_cmd_ = Vec3(z(kNumAct), z(kNumAct + 1), psi);
        cmd_ = z.head<kNumAct>();
        if (g_.inv_tau > 0.0) { cmd_ = invertLag(cmd_, dt); }
        // modelled actuator state (no feedback on the vehicle), from the command the actuators see now
        cmd_hist_.push_back(cmd_);
        const size_t nd = static_cast<size_t>(std::lround(std::max(g_.act_delay, 0.0) / dt)) + 1;
        while (cmd_hist_.size() > nd) { cmd_hist_.pop_front(); }
        x_ = dyn_.step(x_, cmd_hist_.front(), dt);
        if (g_.inv_tau > 0.0) { x_now_ = dyn_.step(x_now_, cmd_, dt); }
        if (fault_ && !band_.ready()) {
            if (!band_.started()) { band_.configure(SurvivableBandConfig()); band_.start(m_, dyn_.lo, dyn_.hi, va_); }
            band_.step();
        }
        return cmd_;
    }

    const Vec3 &attitudeCommand() const { return att_cmd_; }
    // For the force-error budget: the acceleration asked for, the one the allocation was given after the disturbance
    // estimate (world, gravity removed), and the actuators it chose.
    const Vec3 &accelerationDemand() const { return a_des_; }
    const Vec3 &linearTarget() const { return lin_target_; }
    Act solution() const { return sol_.head<kNumAct>(); }
    // Study switches (off unless called): roll and pitch planned by another controller (the actuators are then
    // allocated at the current attitude, stage 2 of the cascaded form), and the actuators driven by another
    // allocation when this controller only plans.
    void setExternalAttitude(double roll, double pitch) { ext_att_ = true; ext_roll_ = roll; ext_pitch_ = pitch; }
    // The governor's dive recovery: wings level at this pitch, heading free, force rows scaled by fw; NaN: off.
    void setReferencePitch(double pitch, double fw) {
        if (std::isfinite(pitch)) { imposed_ = true; imposed_fw_ = fw; setExternalAttitude(0.0, pitch); }
        else if (imposed_) { imposed_ = ext_att_ = false; }
    }
    void overrideActuators(const Act &x, const Act &cmd) {
        x_ = x; cmd_ = cmd;
        if (!cmd_hist_.empty()) { cmd_hist_.back() = cmd; }
    }
    const Act &command() const { return cmd_; }

private:
    // The command that takes every actuator the same fraction of the way to the solution, its own lag inverted (as
    // wrench_allocator.h, without its saturation flags), from the modelled state without the transport delay.
    Act invertLag(const Act &u, double dt) const {
        const double cl = 1.0 - std::exp(-dt / g_.inv_tau);
        Act c = u;
        for (int i = 0; i < kNumAct; ++i) {
            const double up = 1.0 - std::exp(-dt / dyn_.tau_up(i)), dn = 1.0 - std::exp(-dt / dyn_.tau_down(i)), r = dyn_.rate_max(i) * dt;
            const double hi = std::min(up * (dyn_.hi(i) - x_now_(i)), r), lo = std::max(dn * (dyn_.lo(i) - x_now_(i)), -r);
            const double dx = std::max(std::min(cl * (u(i) - x_now_(i)), hi), lo);
            c(i) = std::clamp(x_now_(i) + dx / (dx >= 0.0 ? up : dn), dyn_.lo(i), dyn_.hi(i));
        }
        return c;
    }
    // Box-constrained Gauss-Newton on ||wv (f(z) - target)||^2 + gamma ||wu (z - ud)||^2 (+ the differential-tilt
    // term), the same arithmetic as the combined allocation without the headroom term.
    VecZ gnSolve(VecZ z, const Eigen::Matrix<double, 6, 1> &target, const VecZ &lo, const VecZ &hi, const VecZ &sc,
                 const Eigen::Matrix<double, 6, 1> &wv, const VecZ &wu, const VecZ &ud, double wdt, const Vec3 &v_air_W,
                 double psi) const {
        const int extra = g_.w_dtilt > 0.0 ? 1 : 0;
        z = z.cwiseMax(lo).cwiseMin(hi);
        z(AIL_R) = -z(AIL_L);
        auto cost = [&](const VecZ &zz) {
            const Eigen::Matrix<double, 6, 1> e = wv.cwiseProduct(f(zz, v_air_W, psi) - target);
            const VecZ s = std::sqrt(g_.gamma) * wu.cwiseProduct(zz - ud);
            const double dt_res = std::sqrt(g_.gamma) * wdt * (zz(CHI0) - zz(CHI1));
            return e.squaredNorm() + s.squaredNorm() + dt_res * dt_res;
        };
        double c = cost(z);
        for (int it = 0; it < g_.iterations; ++it) {
            const Eigen::Matrix<double, 6, 1> f0 = f(z, v_air_W, psi);
            Eigen::Matrix<double, Eigen::Dynamic, NZ> A(6 + NZ + extra, NZ);
            Eigen::VectorXd b(6 + NZ + extra);
            A.setZero();
            for (int j = 0; j < NZ; ++j) {
                if (j == AIL_R || lo(j) == hi(j)) { continue; }
                VecZ zp = z;
                const double h = 1e-3 * sc(j);
                zp(j) += h;
                if (j == AIL_L) { zp(AIL_R) = -zp(AIL_L); }
                A.block<6, 1>(0, j) = wv.cwiseProduct((f(zp, v_air_W, psi) - f0) / h * sc(j));
            }
            b.head<6>() = wv.cwiseProduct(target - f0);
            for (int j = 0; j < NZ; ++j) {
                const double w = std::sqrt(g_.gamma) * wu(j);
                A(6 + j, j) = w * sc(j);
                b(6 + j) = w * (ud(j) - z(j));
            }
            if (extra) {
                const double w = std::sqrt(g_.gamma) * wdt;
                A(6 + NZ, CHI0) = w * sc(CHI0);
                A(6 + NZ, CHI1) = -w * sc(CHI1);
                b(6 + NZ) = -w * (z(CHI0) - z(CHI1));
            }
            VecZ dlo, dhi;
            for (int j = 0; j < NZ; ++j) {
                dlo(j) = std::max((lo(j) - z(j)) / sc(j), -3.0);
                dhi(j) = std::min((hi(j) - z(j)) / sc(j), 3.0);
            }
            dlo(AIL_R) = dhi(AIL_R) = 0.0;
            A.row(6 + AIL_R).setZero(); b(6 + AIL_R) = 0.0;
            VecZ d = solveBoxLS<NZ>(A, b, dlo, dhi, 1e-6);
            d(AIL_R) = -d(AIL_L);
            bool ok = false;
            for (int ls = 0; ls < 5; ++ls) {
                VecZ zn = (z + d.cwiseProduct(sc)).cwiseMax(lo).cwiseMin(hi);
                zn(AIL_R) = -zn(AIL_L);
                const double cn = cost(zn);
                if (cn < c) { z = zn; c = cn; ok = true; break; }
                d *= 0.5;
            }
            if (!ok) { break; }
        }
        return z;
    }
    // The cascaded allocation (IndiNcaGains::cascaded). Returns the physical actuators of stage 2 with the
    // attitude command of stage 1 in the last two entries.
    VecZ cascadedSolve(const VecZ &z0, const Eigen::Matrix<double, 6, 1> &ydot0, const Vec3 &a_des, double r_cmd, double Kv,
                       const Vec3 &eul, const VecZ &lo, const VecZ &hi, const VecZ &sc, Eigen::Matrix<double, 6, 1> wv,
                       VecZ wu, const VecZ &ud, double wdt, const Vec3 &v_air_W, double psi) {
        const bool fw = fault_ && g_.ftc_weights;
        auto incr = [&](const Eigen::Matrix<double, 6, 1> &ydes) {
            Eigen::Matrix<double, 6, 1> t = grounded_ ? ydes : Eigen::Matrix<double, 6, 1>(f(z0, v_air_W, psi) - ydot0 + ydes);
            if (g_.ang_filt_hz > 0.0 && !grounded_) { t.tail<3>() = fa_lp_ - wd_lp_ + ydes.tail<3>(); }
            return t;
        };
        // stage 1: the attitude, for the linear demand (angular demand zero)
        Eigen::Matrix<double, 6, 1> y1;
        Vec3 a_plan = a_des;
        if (g_.cas_plan_hz > 0.0) {
            if (!cas_init_) { a_fb_lp_ = a_des - ar_; }
            a_fb_lp_ += (1.0 - std::exp(-dt_ * 2.0 * M_PI * g_.cas_plan_hz)) * ((a_des - ar_) - a_fb_lp_);
            a_plan = ar_ + a_fb_lp_;
        }
        y1 << a_plan, Vec3::Zero();
        Eigen::Matrix<double, 6, 1> wv1 = wv;
        VecZ wu1 = wu;
        if (fw) {
            for (int i = 0; i < 3; ++i) { wu1(i) *= 7.0; }
            wu1(kNumAct) *= 0.01; wu1(kNumAct + 1) *= 0.01;
            wv1(0) *= 10.0; wv1(1) *= 10.0; wv1(2) *= 2.0;
            wv1.tail<3>() *= 0.1;
        }
        if (!cas_init_) { sol1_ = z0; sol2_ = z0; cas_init_ = true; }
        if (ext_att_) { sol1_(kNumAct) = ext_roll_; sol1_(kNumAct + 1) = ext_pitch_; }
        else { sol1_ = gnSolve(sol1_, incr(y1), lo, hi, sc, wv1, wu1, ud, wdt, v_air_W, psi); }
        const double phi_c = sol1_(kNumAct), th_c = sol1_(kNumAct + 1);
        // attitude error controller: Euler rates, then body rates by the ZYX kinematics (their Eq. 11)
        double phid = Kv * g_.k_att(0) * (phi_c - eul(0)), thd = Kv * g_.k_att(1) * (th_c - eul(1));
        const double psid = r_cmd;
        if (g_.att_ff_hz > 0.0) { phid += att_ff_(0); thd += att_ff_(1); }
        const double sf = std::sin(eul(0)), cf = std::cos(eul(0)), st = std::sin(eul(1)), ct = std::cos(eul(1));
        const Vec3 om_cmd(phid - st * psid, cf * thd + ct * sf * psid, -sf * thd + ct * cf * psid);
        const Vec3 nu_ang = Kv * g_.k_rate.cwiseProduct(om_cmd - om_);
        // stage 2: the physical actuators at the current attitude
        Eigen::Matrix<double, 6, 1> y2;
        y2 << a_des, nu_ang;
        Eigen::Matrix<double, 6, 1> wv2 = wv;
        if (fw) { wv2(5) *= 0.5; }
        VecZ lo2 = lo, hi2 = hi;
        lo2(kNumAct) = hi2(kNumAct) = z0(kNumAct);
        lo2(kNumAct + 1) = hi2(kNumAct + 1) = z0(kNumAct + 1);
        VecZ start = sol2_;
        start(kNumAct) = z0(kNumAct); start(kNumAct + 1) = z0(kNumAct + 1);
        sol2_ = gnSolve(start, incr(y2), lo2, hi2, sc, wv2, wu, ud, wdt, v_air_W, psi);
        VecZ out = sol2_;
        out(kNumAct) = phi_c; out(kNumAct + 1) = th_c;
        return out;
    }
    static double wrap(double a) { return unified::wrapAngle(a); }
    static double over(double x) { return x > 0.0 ? x : 0.0; }
    // Rotor thrust of a candidate solution, body x-z [N] (what the headroom constrains).
    Eigen::Vector2d propulsive(const VecZ &z, const Vec3 &v_air_W, double psi) const {
        const Mat3 Rv = rot(z(kNumAct), z(kNumAct + 1), psi);
        const RotorStates rs = rotorStates(m_, z.head<kNumAct>(), Rv.transpose() * v_air_W, om_);
        Vec3 F = Vec3::Zero();
        for (int i = 0; i < 3; ++i) { F += rs[i].thrust * rs[i].axis; }
        return Eigen::Vector2d(F.x(), F.z());
    }
    static Vec3 euler(const Mat3 &R) {
        return Vec3(std::atan2(R(2, 1), R(2, 2)), std::asin(std::clamp(-R(2, 0), -1.0, 1.0)), std::atan2(R(1, 0), R(0, 0)));
    }
    static Mat3 rot(double r, double p, double y) {
        return (Eigen::AngleAxisd(y, Vec3::UnitZ()) * Eigen::AngleAxisd(p, Vec3::UnitY()) *
                Eigen::AngleAxisd(r, Vec3::UnitX())).toRotationMatrix();
    }
    // Model accelerations at z = (actuators, roll, pitch): linear (world, with the
    // force rotated by the virtual attitude) and angular (body, at the current rates).
    Eigen::Matrix<double, 6, 1> f(const VecZ &z, const Vec3 &v_air_W, double psi) const {
        const Mat3 Rv = rot(z(kNumAct), z(kNumAct + 1), psi);
        const Act u = z.head<kNumAct>();
        const Vec3 vb = Rv.transpose() * v_air_W;
        const Wrench w = totalWrench(m_, u, vb, om_);
        Eigen::Matrix<double, 6, 1> out;
        out.head<3>() = Rv * w.F / m_.mass - m_.gravity * Vec3::UnitZ();
        out.tail<3>() = m_.inertia.inverse() * (w.M - om_.cross(m_.inertia * om_));
        return out;
    }
    // Critically damped second-order filter (Butterworth-like, natural frequency wn).
    template <typename V>
    void filt2(V &y, V &dy, const V &u, double dt) const {
        const double wn = g_.filt_wn, zeta = 0.7071;
        const V ddy = wn * wn * (u - y) - 2.0 * zeta * wn * dy;
        dy += ddy * dt;
        y += dy * dt;
    }
    void filt(VecZ &y, VecZ &dy, const VecZ &u, double dt) { filt2(y, dy, u, dt); }
    void filty(Eigen::Matrix<double, 6, 1> &y, Eigen::Matrix<double, 6, 1> &dy, const Eigen::Matrix<double, 6, 1> &u,
               double dt) { filt2(y, dy, u, dt); }

    VehicleModel m_;
    ActuatorDynamics dyn_;
    AirDataEstimator air_;
    std::vector<std::pair<int, double>> stuck_;
    SurvivableBand band_;
    bool fault_ = false;
    double va_ = 0.0;
    VehicleModel m_nom_;
    bool nominal_saved_ = false;
    IndiNcaGains g_;
    double dt_ = 0.01, state_delay_ = 0.0;
    Act x_ = Act::Zero(), cmd_ = Act::Zero();
    std::deque<Act> cmd_hist_;
    px4_offboard::StaGains sta_;
    Vec3 w_sta_ = Vec3::Zero();
    VecZ sol_ = VecZ::Zero(), fz1_ = VecZ::Zero(), fz2_ = VecZ::Zero(), dfz_ = VecZ::Zero();
    Eigen::Matrix<double, 6, 1> fy1_ = Eigen::Matrix<double, 6, 1>::Zero(), fy2_ = Eigen::Matrix<double, 6, 1>::Zero(),
                                dfy_ = Eigen::Matrix<double, 6, 1>::Zero();
    Vec3 p_m_ = Vec3::Zero(), v_m_ = Vec3::Zero(), om_ = Vec3::Zero(), a_spf_ = Vec3(0, 0, 9.81), wdot_ = Vec3::Zero();
    Mat3 R_ = Mat3::Identity();
    Vec3 pr_ = Vec3::Zero(), vr_ = Vec3::Zero(), ar_ = Vec3::Zero(), att_cmd_ = Vec3::Zero();
    double psir_ = 0.0;
    bool fresh_ = false, grounded_ = false, init_ = false;
    Headroom hr_;
    Eigen::Vector2d fp_plan_ = Eigen::Vector2d::Zero();
    Eigen::Vector3d hr_m_ = Eigen::Vector3d::Zero();
    bool hr_init_ = false;
    VecZ sol1_ = VecZ::Zero(), sol2_ = VecZ::Zero();
    bool cas_init_ = false;
    Vec3 a_fb_lp_ = Vec3::Zero();
    bool ext_att_ = false, imposed_ = false;
    double imposed_fw_ = 1.0;
    double ext_roll_ = 0.0, ext_pitch_ = 0.0;
    Vec3 a_des_ = Vec3::Zero(), lin_target_ = Vec3::Zero();
    Vec3 fa_lp_ = Vec3::Zero(), wd_lp_ = Vec3::Zero(), att_prev_ = Vec3::Zero();
    Eigen::Vector2d att_ff_ = Eigen::Vector2d::Zero();
    bool ff_init_ = false, ang_init_ = false;
    Act x_now_ = Act::Zero();
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_INDI_NCA_CONTROLLER_H
