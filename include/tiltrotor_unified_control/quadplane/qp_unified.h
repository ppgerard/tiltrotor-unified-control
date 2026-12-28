#ifndef TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_UNIFIED_H
#define TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_UNIFIED_H

// OUR ARCHITECTURE on the SECOND AIRFRAME (the TU Delft dual-axis tilting-rotor quad-plane, qp_model.h): the same
// layers as unified_controller.h, ported to 13 actuators. It flies the paper's model, as their controller does.
//
//   L1  translational super-twisting law on s = e_v + Lambda e_p (the T2's gains) and a force disturbance
//       observer (model residual, 4 Hz): F_req = m (a_des - g e3) - F_d.
//   L2  configuration layer, on the slow time scale: F_req low-passed (3 Hz), then roll and pitch chosen by
//       Gauss-Newton so that the force the rotors must supply, F_p = R^T F_req - F_aero(R), lies inside what the
//       tilting rotors can make (thrust under its bound, elevation inside [-120, +25] deg, azimuth inside
//       +-45 deg), with the wing's angle of attack under 15 deg, the airframe level at low speed, little rotor
//       force (power), little side force at speed, and smooth.
//   L3  attitude: geometric PD on (R_c, omega_c) with the incremental torque term (the measured angular
//       acceleration replaces the model's moment, as the T2's classical increment); force: the demand at the
//       CURRENT attitude, F_dem = R^T F_req - F_aero(R) (the fast channel delivers what the attitude has not yet),
//       corrected by the observer; then ONE allocation of [F_dem; M_dem] over the 13 actuators (box-constrained
//       Gauss-Newton on the nonlinear model, moments before forces), each actuator's lag inverted (first-order
//       equivalents of the second-order servos, rate limits respected).
// Yaw: the reference heading at low speed, the air-velocity heading (zero sideslip) at speed, blended 4 -> 8 m/s.
//
// FAULT MODE (the T2's, unified_controller.h, ported; entered when the controller is TOLD a fault): every layer's model
// knows it (a lost rotor's effectiveness is zero in the observers, the configuration's thrust bound and the
// allocation; a lost rotor's speed and tilts, or a jammed actuator, are frozen in the allocation and priced at their
// value); the faulted aircraft's steady trim (qp_fault.h) is solved at the current airspeed and refreshed at 5 Hz along
// the continuation, and the configuration layer prefers the TRIM attitude where it otherwise prefers level, with the
// roll bound opened to the airframe's 65 deg; at speed the yaw holds the trim's sideslip. The trim can lie far from level
// (65 / 45 deg in their FTC experiment, where no hover trim exists near level), so the attitude command moves toward
// it no faster than the healthy aircraft's attitude ever moves (30 deg/s, measured on fault-free flights:
// FAULT_SLEW_RULE.txt), roll and pitch together, the slewing rate fed forward. The survivable airspeed band
// is built one airspeed per cycle and exposed (no governor on this airframe yet). No detector is ported: told only.
//
// Frames: NED, FRD. ROS-free, header-only.

#include "tiltrotor_unified_control/common/wrap_angle.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <eigen3/Eigen/Eigen>

#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/common/sta_reaching_law.h"
#include "tiltrotor_unified_control/quadplane/qp_fault.h"
#include "tiltrotor_unified_control/quadplane/qp_model.h"

namespace qp {

struct UnifiedQpGains {
    // L1 (unified_controller.h defaults)
    Vec3 lambda = Vec3(1.5, 1.5, 2.0), k1 = Vec3(0.30, 0.30, 0.40), k2 = Vec3(0.12, 0.12, 0.20);
    Vec3 beta = Vec3(1.05, 1.05, 0.0), w_limit = Vec3(3, 3, 3), a_max = Vec3(6, 6, 6);
    double fdob_hz = 4.0, tdob_hz = 8.0;
    // L2
    double cin_hz = 3.0;
    int c_iters = 5;
    double w_feas = 4.0, w_power = 0.05, w_alpha = 40.0, alpha_max = 15.0 * M_PI / 180.0, alpha_min = 2.0 * M_PI / 180.0;
    double alpha_speed = 6.0;
    double w_side = 2.0, side_speed = 8.0;   // side force: free in hover, priced at speed
    double w_level_hover = 6.0, w_level = 0.3, level_speed = 14.0, w_smooth = 2.0;   // level to ~14 m/s: this wing needs ~12 m/s to carry the weight
    double roll_max = 40.0 * M_PI / 180.0, pitch_lo = -20.0 * M_PI / 180.0, pitch_hi = 80.0 * M_PI / 180.0;
    double thrust_use = 0.9;                 // fraction of the thrust bound the plan may use
    // L3
    Vec3 kR = Vec3(36.0, 36.0, 16.0), kW = Vec3(9.6, 9.6, 6.4);   // [1/s^2], [1/s]
    double k_psi = 1.5, yaw_lo = 4.0, yaw_hi = 8.0, r_max = 45.0 * M_PI / 180.0;
    double w_F = 1.0, w_M = 10.0, reg_motor = 0.02, reg_tilt = 0.05, reg_az = 0.2, reg_ail = 0.05;
    int a_iters = 4;
    double act_delay = 0.005;                // the actuator model's extra delay (loop) [s]
    int invert = 1;                          // 1: close on x_d at the closure rate, each lag inverted (the T2's ANDI)
    double closure_tau = 0.04;               // the T2's allocator closure [s]
    double w_move_ail = 1.0;                 // move penalty on the aileron (the T2: surfaces 1, rotors and tilts 0)
    // fault mode (told)
    int fault_parts = 3;                     // 1: trim attitude replaces level in L2; 2: trim sideslip in the yaw
    double roll_max_fault = 65.0 * M_PI / 180.0;   // the airframe's limit (their SciTech Table 1, both controllers)
    double retrim_hz = 5.0;                  // trim refresh along the continuation (the T2: 5 Hz)
    double fault_slew = 30.0 * M_PI / 180.0; // attitude-command slew in fault mode [rad/s]; 0: none
    double fault_slew_acc = 0.0;             // > 0: the slew also accelerates and brakes, at this rate [rad/s^2]
    double fault_reg_motor = 1.0, fault_reg_tilt = 1.0;   // fault-mode allocation preferences (x): motor speed
                                             // (margin, power) and tilt deflection (elevation and azimuth)
    double fault_zeta = 0.0;                 // > 0: in fault mode the attitude loop's damping ratio is at least this
                                             // (kW raised to 2 zeta sqrt(kR) per axis); 0: off
    int fault_joint = 0;                     // 1: in fault mode L2 chooses roll and pitch TOGETHER with the 13 actuators
                                             // on the full model (force made, moments balanced, motor margin); 0: off
    int fault_joint_iters = 5;               // Gauss-Newton iterations per cycle, warm-started
    double fault_joint_pref = 0.0;           // > 0: the fast allocation prefers the joint actuator solution (weight x)
    double fault_trim_v0 = 0.0;              // below this airspeed the faulted trim is planned at ZERO airspeed: no wing
                                             // lift counted on in hover, whatever the wind [m/s]; 0: off
    double fault_tau = 0.0;                  // > 0: EXPONENTIAL approach instead (time constant [s], rate capped
                                             // at fault_slew): fast through the untrimmable attitudes, no overshoot
    double fault_w_yaw = 1.0, fault_w_fz = 1.0, fault_w_fxy = 1.0;   // fault-mode allocation priorities (x): yaw
                                             // moment, vertical force, horizontal force

    void set(const std::string &k, double v) {
        if (k == "u_lam") { lambda *= v; }
        else if (k == "u_k1") { k1 *= v; }
        else if (k == "u_k2") { k2 *= v; }
        else if (k == "u_kr") { kR *= v; }
        else if (k == "u_kw") { kW *= v; }
        else if (k == "u_cin") { cin_hz = v; }
        else if (k == "u_wfeas") { w_feas = v; }
        else if (k == "u_wside") { w_side = v; }
        else if (k == "u_wlev") { w_level_hover = v; }
        else if (k == "u_lspeed") { level_speed = v; }
        else if (k == "u_wpow") { w_power = v; }
        else if (k == "u_fdob") { fdob_hz = v; }
        else if (k == "u_wM") { w_M = v; }
        else if (k == "u_regm") { reg_motor = v; }
        else if (k == "u_delay") { act_delay = v * 1e-3; }
        else if (k == "u_inv") { invert = static_cast<int>(v); }
        else if (k == "u_clos") { closure_tau = v; }
        else if (k == "u_tdob") { tdob_hz = v; }
        else if (k == "u_fparts") { fault_parts = static_cast<int>(v); }
        else if (k == "u_rollf") { roll_max_fault = v * M_PI / 180.0; }
        else if (k == "u_fslew") { fault_slew = v * M_PI / 180.0; }
        else if (k == "u_fsacc") { fault_slew_acc = v * M_PI / 180.0; }
        else if (k == "u_ftau") { fault_tau = v; }
        else if (k == "u_fregm") { fault_reg_motor = v; }
        else if (k == "u_ftv0") { fault_trim_v0 = v; }
        else if (k == "u_fjoint") { fault_joint = static_cast<int>(v); }
        else if (k == "u_fjit") { fault_joint_iters = static_cast<int>(v); }
        else if (k == "u_fjpref") { fault_joint_pref = v; }
        else if (k == "u_fzeta") { fault_zeta = v; }
        else if (k == "u_fregt") { fault_reg_tilt = v; }
        else if (k == "u_fwyaw") { fault_w_yaw = v; }
        else if (k == "u_fwfz") { fault_w_fz = v; }
        else if (k == "u_fwfxy") { fault_w_fxy = v; }
    }
};

class UnifiedQp {
public:
    using Vec6 = Eigen::Matrix<double, 6, 1>;
    void configure(const QpModel &m, const UnifiedQpGains &g, double dt) {
        m_ = m; g_ = g; dt_ = dt;
        lo_ = m.lo; hi_ = m.hi;
        act_.configure(m, dt);
        sta_.k1 = g.k1; sta_.k2 = g.k2; sta_.k4 = Vec3::Zero(); sta_.beta = g.beta;
    }
    void reset(const Act &u0) {
        act_.reset(u0); cmd_ = u0; x_cmd_hist_.assign(8, u0);
        init_ = false; w_sta_.setZero();
    }
    // The SAME air data as theirs (pitot airspeed, vane sideslip, alpha = pitch - flight path): the air velocity
    // vector is rebuilt from it at the measured attitude, so candidate attitudes see alpha change with pitch.
    void setState(const Vec3 &p, const Vec3 &v, const Mat3 &R, const Vec3 &w, const Vec3 &wdot, const Vec3 &f_b,
                  double va_pitot, double beta_vane) {
        p_ = p; v_ = v; R_ = R; om_ = w; wdot_ = wdot; f_b_ = f_b;
        const double va = std::max(0.0, va_pitot);
        vair_ = R * airDataBody(va, beta_vane, euler(R)(1), v.z());
    }
    void setReference(const Vec3 &p, const Vec3 &v, const Vec3 &a, double psi, double psi_dot, double) {
        pr_ = p; vr_ = v; ar_ = a; psir_ = psi; psidr_ = psi_dot;
    }
    Vec3 attitudeCommand() const { return slewing() ? Vec3(phi_s_, th_s_, psi_c_) : Vec3(phi_c_, th_c_, psi_c_); }

    // ---- fault mode: the controller is TOLD the fault ----
    // Rotor i keeps `keep` of its thrust and torque (0: lost, its speed pinned at the minimum and its tilts at zero,
    // as their Table 2 does for theirs).
    void setRotorEffectiveness(int i, double keep) {
        m_.eff[i] = std::clamp(keep, 0.0, 1.0);
        if (m_.eff[i] <= 0.0) {
            lo_(OM + i) = hi_(OM + i) = m_.lo(OM + i);
            lo_(EL + i) = hi_(EL + i) = std::clamp(0.0, m_.lo(EL + i), m_.hi(EL + i));
            lo_(AZ + i) = hi_(AZ + i) = std::clamp(0.0, m_.lo(AZ + i), m_.hi(AZ + i));
        }
        enterFault();
    }
    // Actuator i jammed at `value` (rad/s or rad): frozen in the allocation, priced at its value by every layer.
    void setActuatorStuck(int i, double value) {
        const double v = std::clamp(value, m_.lo(i), m_.hi(i));
        lo_(i) = hi_(i) = v;
        act_.lo(i) = act_.hi(i) = v; act_.x(i) = v; act_.xd(i) = 0.0;
        enterFault();
    }
    bool faultMode() const { return fault_; }
    const QpTrim::Result &trim() const { return trim_; }
    const QpBand &band() const { return band_; }

    const Act &update() {
        const double dt = dt_;
        const Vec3 eul = euler(R_);
        const double Va = vair_.norm();
        const Act &x = act_.x;                                   // modelled actuator state
        // ---- force observer: measured specific force against the model's, both world, 4 Hz ----
        const Wrench Wm = totalWrench(m_, x, R_.transpose() * vair_, om_);
        const Vec3 f_meas = m_.mass * (R_ * f_b_), f_mod = R_ * Wm.F;
        const Vec3 t_meas = m_.inertia * wdot_ + om_.cross(m_.inertia * om_);
        if (!init_) {
            fm_lp_ = f_meas; fmod_lp_ = f_mod; tm_lp_ = t_meas; tmod_lp_ = Wm.M;
            F_lp_ = m_.mass * (-m_.gravity) * Vec3::UnitZ(); phi_c_ = eul(0); th_c_ = eul(1); psi_c_ = eul(2);
            init_ = true;
        }
        const double af = 1.0 - std::exp(-dt * 2.0 * M_PI * g_.fdob_hz), at = 1.0 - std::exp(-dt * 2.0 * M_PI * g_.tdob_hz);
        fm_lp_ += af * (f_meas - fm_lp_); fmod_lp_ += af * (f_mod - fmod_lp_);
        tm_lp_ += at * (t_meas - tm_lp_); tmod_lp_ += at * (Wm.M - tmod_lp_);
        Vec3 Fd = fm_lp_ - fmod_lp_;
        if (Fd.norm() > 0.6 * m_.mass * m_.gravity) { Fd *= 0.6 * m_.mass * m_.gravity / Fd.norm(); }
        const Vec3 td = tm_lp_ - tmod_lp_;   // the moment residual (the increment's disturbance)

        // ---- L1: translational super-twisting law ----
        const Vec3 e_p = p_ - pr_, e_v = v_ - vr_;
        const Vec3 s = e_v + g_.lambda.cwiseProduct(e_p);
        const Vec3 u = px4_offboard::staReachingStep(s, w_sta_, sta_, g_.w_limit, false, dt);
        Vec3 a_des = ar_ - g_.lambda.cwiseProduct(e_v) + u;
        for (int i = 0; i < 3; ++i) { a_des(i) = std::clamp(a_des(i), -g_.a_max(i), g_.a_max(i)); }
        const Vec3 F_req = m_.mass * (a_des - m_.gravity * Vec3::UnitZ()) - Fd;

        // ---- fault mode: the faulted aircraft's trim at the current airspeed, refreshed along the continuation;
        // the band one airspeed per cycle ----
        if (fault_) {
            if (!band_.ready) { band_.step(m_, lo_, hi_); }
            trim_t_ -= dt;
            if (trim_t_ <= 0.0) {
                const bool warm = trim_.ok;   // along the continuation: the warm start only
                const QpTrim::Result r = QpTrim::solve(m_, lo_, hi_, trimSpeed(Va), warm ? &trim_ : nullptr, 4, 7, warm);
                const double period = 1.0 / std::max(g_.retrim_hz, 0.1);
                if (r.ok) { trim_ = r; trim_valid_ = true; trim_t_ = period; }
                else if (warm) { trim_.ok = false; trim_t_ = 0.0; }   // next cycle from the full set of starts
                else { trim_t_ = period; }   // no trim at this airspeed: the last valid one stays the reference
            }
        }
        const bool use_trim = fault_ && trim_valid_;   // a trim found for the CURRENT fault set

        // ---- yaw: reference heading at low speed, air-velocity heading at speed ----
        const double ky = std::clamp((Va - g_.yaw_lo) / (g_.yaw_hi - g_.yaw_lo), 0.0, 1.0);
        double psi_air = eul(2);
        if (vair_.head<2>().norm() > 1.0) {
            psi_air = std::atan2(vair_.y(), vair_.x());
            if (use_trim && (g_.fault_parts & 2)) { psi_air += trim_.sideslip(); }   // body heading = air + sideslip
        }
        const double psi_target = eul(2) + (1.0 - ky) * wrap(psir_ - eul(2)) + ky * wrap(psi_air - eul(2));
        double r_cmd = g_.k_psi * wrap(psi_target - eul(2)) + (1.0 - ky) * psidr_;
        r_cmd = std::clamp(r_cmd, -g_.r_max, g_.r_max);
        psi_c_ = psi_target;

        // ---- L2: configuration (roll, pitch) on the low-passed demand ----
        const double ac = 1.0 - std::exp(-dt * 2.0 * M_PI * g_.cin_hz);
        F_lp_ += ac * (F_req - F_lp_);
        if (fault_ && g_.fault_joint) { configureJoint(F_lp_, Va, eul(2)); }
        else { configure2(F_lp_, Va, eul(2), use_trim && (g_.fault_parts & 1)); }

        // ---- fault mode: the attitude command slews to L2's, roll and pitch together ----
        Vec3 w_slew = Vec3::Zero();   // commanded-frame body rate of the slew
        if (slewing()) {
            const Eigen::Vector2d d(phi_c_ - phi_s_, th_c_ - th_s_);
            Eigen::Vector2d st;
            if (g_.fault_tau > 0.0) {   // first order toward L2's command, the rate capped
                const double sp = std::min(g_.fault_slew, d.norm() / g_.fault_tau);
                st = d.norm() > 1e-12 ? Eigen::Vector2d(d * (sp * dt / d.norm())) : d;
                if (st.norm() > d.norm()) { st = d; }
            } else if (g_.fault_slew_acc > 0.0) {   // rate- and acceleration-limited: accelerate, cruise, brake to a stop
                const double a = g_.fault_slew_acc;
                const double sp = std::min(g_.fault_slew, std::sqrt(2.0 * a * d.norm()));
                const Eigen::Vector2d v_want = d.norm() > 1e-9 ? Eigen::Vector2d(d * (sp / d.norm())) : Eigen::Vector2d::Zero();
                Eigen::Vector2d dv = v_want - slew_v_;
                if (dv.norm() > a * dt) { dv *= a * dt / dv.norm(); }
                slew_v_ += dv;
                st = slew_v_ * dt;
                if (st.norm() > d.norm()) { st = d; slew_v_.setZero(); }
            } else {
                const double step = g_.fault_slew * dt;
                st = d.norm() > step ? Eigen::Vector2d(d * (step / d.norm())) : d;
            }
            phi_s_ += st(0); th_s_ += st(1);
            const double phid = st(0) / dt, thd = st(1) / dt;
            w_slew = Vec3(phid, std::cos(phi_s_) * thd, -std::sin(phi_s_) * thd);
        }
        const double phi_cmd = slewing() ? phi_s_ : phi_c_, th_cmd = slewing() ? th_s_ : th_c_;

        // ---- L3: attitude (geometric PD + incremental torque) ----
        const Mat3 Rc = rot(phi_cmd, th_cmd, eul(2));
        Mat3 E = 0.5 * (Rc.transpose() * R_ - R_.transpose() * Rc);
        const Vec3 eR(E(2, 1), E(0, 2), E(1, 0));
        const Vec3 om_c = slewing() ? Vec3(R_.transpose() * Rc * (w_slew + Vec3(0.0, 0.0, r_cmd)))
                                    : Vec3(R_.transpose() * Rc * Vec3(0.0, 0.0, r_cmd));
        const Vec3 eW = om_ - om_c;
        Vec3 kW = g_.kW;
        if (fault_ && g_.fault_zeta > 0.0) {
            for (int k = 0; k < 3; ++k) { kW(k) = std::max(kW(k), 2.0 * g_.fault_zeta * std::sqrt(g_.kR(k))); }
        }
        const Vec3 alpha_des = -g_.kR.cwiseProduct(eR) - kW.cwiseProduct(eW);
        // the moment to make: J alpha_des + w x Jw minus the residual the measurement shows (the unbounded
        // observer form of the increment, as the T2's inner loop)
        const Vec3 M_cmd = m_.inertia * alpha_des + om_.cross(m_.inertia * om_) - td;
        // force at the CURRENT attitude: what the rotors must supply now
        const Vec3 vb = R_.transpose() * vair_;
        const Vec3 Faero_b = aeroWrench(m_, x, vb, om_).F;
        const Vec3 F_dem = R_.transpose() * F_req - Faero_b;
        // ---- allocation over the 13 actuators, lags inverted ----
        // the allocation matches the TOTAL wrench of the model (rotors and wing) to the total needed: R^T F_req
        allocate(R_.transpose() * F_req, M_cmd, vb, F_dem);
        if (std::getenv("QP_DEBUG") && (++dbg_ % 20) == 0) {
            const Wrench Wd = totalWrench(m_, xd_prev_, vb, om_);
            std::printf("UDBG Va %.1f F_req [%.1f %.1f %.1f] Fd [%.1f %.1f %.1f] Faero_b [%.1f %.1f %.1f] F_dem [%.1f %.1f %.1f] F(xd) [%.1f %.1f %.1f] M_cmd [%.2f %.2f %.2f] M(xd) [%.2f %.2f %.2f] thc %.1f\n",
                Va, F_req(0), F_req(1), F_req(2), Fd(0), Fd(1), Fd(2), Faero_b(0), Faero_b(1), Faero_b(2), F_dem(0), F_dem(1), F_dem(2),
                Wd.F(0), Wd.F(1), Wd.F(2), M_cmd(0), M_cmd(1), M_cmd(2), Wd.M(0), Wd.M(1), Wd.M(2), th_c_ * 57.3);
            const Vec3 Fx = Wm.F, Fm = m_.mass * f_b_;
            std::printf("     model F at x [%.1f %.1f %.1f] measured m*f_b [%.1f %.1f %.1f] | x: W %.0f %.0f %.0f %.0f b %.0f %.0f %.0f %.0f | xd: W %.0f %.0f %.0f %.0f b %.0f %.0f %.0f %.0f\n",
                Fx(0), Fx(1), Fx(2), Fm(0), Fm(1), Fm(2), x(0), x(1), x(2), x(3), x(4) * 57.3, x(5) * 57.3, x(6) * 57.3, x(7) * 57.3,
                xd_prev_(0), xd_prev_(1), xd_prev_(2), xd_prev_(3), xd_prev_(4) * 57.3, xd_prev_(5) * 57.3, xd_prev_(6) * 57.3, xd_prev_(7) * 57.3);
        }
        act_.step(cmd_);
        return cmd_;
    }

    static Vec3 euler(const Mat3 &R) {
        return Vec3(std::atan2(R(2, 1), R(2, 2)), std::asin(std::clamp(-R(2, 0), -1.0, 1.0)), std::atan2(R(1, 0), R(0, 0)));
    }
    static Mat3 rot(double phi, double th, double psi) {
        return (Eigen::AngleAxisd(psi, Vec3::UnitZ()) * Eigen::AngleAxisd(th, Vec3::UnitY()) *
                Eigen::AngleAxisd(phi, Vec3::UnitX())).toRotationMatrix();
    }

private:
    static double wrap(double a) { return unified::wrapAngle(a); }
    double thrustMax(double Va) const {
        if (!fault_) { return kRot * m_.kT0 * kFactor(m_, Va) * m_.hi(OM) * m_.hi(OM); }   // the nominal form, bit-exact
        double s = 0.0;
        for (int i = 0; i < kRot; ++i) { s += m_.eff[i] * hi_(OM + i) * hi_(OM + i); }
        return m_.kT0 * kFactor(m_, Va) * s;
    }
    bool slewing() const { return fault_ && g_.fault_slew > 0.0; }

    // FAULT MODE L2 on the full model (their stage 1, in our architecture): roll, pitch and the 13 actuators together,
    // so that the actuators that remain make the low-passed force demand F_req (world) AND balance the moments, with
    // motor margin. Residual (N-equivalent): force [1/N]; moments [w_M per N m]; motor speed above 80 % of its maximum
    // [1 per fraction] and a small power term; tilts near zero [0.02/rad]; the attitude near the previous plan
    // [0.5/rad, continuity: no branch jumps]. Attitude box: the airframe's (QpAttitudeBox). Box-constrained
    // Gauss-Newton, warm-started each cycle; the first plan starts from the faulted trim.
    void configureJoint(const Vec3 &F_req, double Va, double psi) {
        constexpr int N = kAct + 2, NR = 6 + 2 * kRot + 2 * kRot + 2;
        using VecN = Eigen::Matrix<double, N, 1>;
        using VecR = Eigen::Matrix<double, NR, 1>;
        const QpAttitudeBox box;
        VecN lo, hi, sc;
        lo.head<kAct>() = lo_; hi.head<kAct>() = hi_;
        lo(kAct) = -box.roll; hi(kAct) = box.roll; lo(kAct + 1) = box.pitch_lo; hi(kAct + 1) = box.pitch_hi;
        for (int j = 0; j < kAct; ++j) { sc(j) = std::max(0.5 * (m_.hi(j) - m_.lo(j)), 1e-6); }
        sc(kAct) = sc(kAct + 1) = 0.5;
        if (!joint_init_) {
            if (trim_valid_) { uj_ = trim_.u(); phj_ = trim_.roll(); thj_ = trim_.pitch(); }
            else { uj_ = act_.x; phj_ = phi_c_; thj_ = th_c_; }
            joint_init_ = true;
        }
        const double ph0 = phj_, th0 = thj_;
        const Vec3 vair = (Va < g_.fault_trim_v0) ? Vec3::Zero() : vair_;
        auto res = [&](const VecN &y) {
            VecR r = VecR::Zero();
            const Mat3 R = rot(y(kAct), y(kAct + 1), psi);
            const Wrench w = totalWrench(m_, y.head<kAct>(), R.transpose() * vair, Vec3::Zero());
            r.head<3>() = R * w.F - F_req;
            r.segment<3>(3) = g_.w_M * w.M;
            int k = 6;
            for (int i = 0; i < kRot; ++i) {
                const bool live = m_.eff[i] > 0.0;
                r(k++) = live ? std::max(0.0, y(OM + i) - 0.8 * m_.hi(OM + i)) / m_.hi(OM + i) : 0.0;
                r(k++) = live ? 0.05 * y(OM + i) / m_.hi(OM + i) : 0.0;
            }
            for (int i = 0; i < kRot; ++i) { r(k++) = 0.02 * y(EL + i); r(k++) = 0.02 * y(AZ + i); }
            r(k++) = 0.5 * (y(kAct) - ph0); r(k++) = 0.5 * (y(kAct + 1) - th0);
            return r;
        };
        VecN y; y.head<kAct>() = uj_; y(kAct) = phj_; y(kAct + 1) = thj_;
        y = y.cwiseMax(lo).cwiseMin(hi);
        VecR r = res(y);
        double c = r.squaredNorm();
        for (int it = 0; it < g_.fault_joint_iters; ++it) {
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
            const Eigen::VectorXd b = -r;
            VecN d = unified::solveBoxLS<N>(A, b, dlo, dhi, 1e-9);
            bool ok = false;
            for (int ls = 0; ls < 5; ++ls) {
                const VecN yn = (y + d.cwiseProduct(sc)).cwiseMax(lo).cwiseMin(hi);
                const VecR rn = res(yn);
                if (rn.squaredNorm() < c) { y = yn; r = rn; c = rn.squaredNorm(); ok = true; break; }
                d *= 0.5;
            }
            if (!ok) { break; }
        }
        uj_ = y.head<kAct>(); phj_ = y(kAct); thj_ = y(kAct + 1);
        phi_c_ = phj_; th_c_ = thj_;
    }
    double trimSpeed(double Va) const { return Va < g_.fault_trim_v0 ? 0.0 : Va; }
    void enterFault() {
        if (!fault_) { phi_s_ = phi_c_; th_s_ = th_c_; }   // the slew starts from the command in force
        fault_ = true;
        band_.begin(vair_.norm());
        trim_ = QpTrim::solve(m_, lo_, hi_, trimSpeed(vair_.norm()));
        trim_valid_ = trim_.ok;
        trim_t_ = 1.0 / std::max(g_.retrim_hz, 0.1);
    }

    // The rotors' attainable force (body): elevation in [-120, 25] deg from up toward forward/backward (thrust
    // direction angle chi = -b from up, positive forward), azimuth |g| <= 45 deg, |F| <= thrust bound.
    // Violation vector (each >= 0): magnitude excess, backward excess, forward excess, lateral excess [N].
    Eigen::Vector4d violation(const Vec3 &Fp, double Tmax) const {
        Eigen::Vector4d v = Eigen::Vector4d::Zero();
        const double n = Fp.norm();
        v(0) = std::max(0.0, n - g_.thrust_use * Tmax);
        if (n < 1e-6) { return v; }
        const double up = -Fp.z();                              // FRD: up = -z
        const double chi = std::atan2(Fp.x(), up);               // fore-aft angle from up (forward positive)
        const double chi_back = -m_.hi(EL), chi_fwd = -m_.lo(EL);   // -25 deg, +120 deg
        const double fa = std::hypot(Fp.x(), up);
        if (chi < chi_back) { v(1) = fa * std::sin(chi_back - chi); }
        if (chi > chi_fwd) { v(2) = fa * std::sin(chi - chi_fwd); }
        const double lat = std::atan2(std::abs(Fp.y()), std::max(fa, 1e-6));
        if (lat > -m_.lo(AZ)) { v(3) = n * std::sin(lat + m_.lo(AZ)); }
        return v;
    }

    void configure2(const Vec3 &F_req, double Va, double psi, bool trim_ref) {
        const double Tmax = thrustMax(Va);
        // the attitude preferred where nothing else decides: level, or in fault mode the faulted aircraft's trim
        const double ph_ref = trim_ref ? trim_.roll() : 0.0, th_ref = trim_ref ? trim_.pitch() : 0.0;
        const double roll_max = fault_ ? std::max(g_.roll_max, g_.roll_max_fault) : g_.roll_max;
        const double w_lev = g_.w_level + (g_.w_level_hover - g_.w_level) * std::clamp(1.0 - Va / g_.level_speed, 0.0, 1.0);
        const double w_side = g_.w_side * std::clamp(Va / g_.side_speed, 0.0, 1.0);
        const double phi0 = phi_c_, th0 = th_c_;
        auto res = [&](double ph, double th) {
            Eigen::Matrix<double, 11, 1> r;
            const Mat3 R = rot(ph, th, psi);
            const Vec3 vb = R.transpose() * vair_;
            const Vec3 Fa = aeroWrench(m_, act_.x, vb, Vec3::Zero()).F;
            const Vec3 Fp = R.transpose() * F_req - Fa;
            const Eigen::Vector4d v = violation(Fp, Tmax);
            r.head<4>() = g_.w_feas * v;
            r(4) = std::sqrt(g_.w_power) * std::sqrt(std::max(Fp.norm(), 1e-6));
            double Vb, al, be; alphaBeta(vb, Vb, al, be);
            const double wa = Va > g_.alpha_speed ? g_.w_alpha : 0.0;
            r(5) = wa * std::max(0.0, al - g_.alpha_max);
            r(6) = wa * std::max(0.0, g_.alpha_min - al);
            r(7) = w_side * Fp.y() / std::max(m_.mass * m_.gravity, 1.0) * 10.0;
            r(8) = w_lev * (ph - ph_ref); r(9) = w_lev * (th - th_ref);
            r(10) = g_.w_smooth * std::hypot(ph - phi0, th - th0);
            return r;
        };
        // the SAME angle-of-attack protection as their controller (their Eqs. 19-21, Table V) as hard pitch bounds:
        // the paper's model has no stall, so a soft price lets the solver buy lift past it
        double th_lo = g_.pitch_lo, th_hi = g_.pitch_hi;
        if (Va > 3.0) {
            const double zd = vair_.z();
            const double gam = (Va <= zd) ? 0.0 : std::asin(std::clamp(-zd / Va, -1.0, 1.0));
            th_hi = std::min(th_hi, g_.alpha_max + gam);
            if (Va > g_.alpha_speed) { th_lo = std::max(th_lo, g_.alpha_min + gam); }
            if (th_lo > th_hi) { th_lo = th_hi = 0.5 * (th_lo + th_hi); }
        }
        double ph = std::clamp(phi_c_, -roll_max, roll_max), th = std::clamp(th_c_, th_lo, th_hi);
        for (int it = 0; it < g_.c_iters; ++it) {
            const auto r0 = res(ph, th);
            const double h = 1e-4;
            Eigen::Matrix<double, 11, 2> J;
            J.col(0) = (res(ph + h, th) - r0) / h;
            J.col(1) = (res(ph, th + h) - r0) / h;
            const Eigen::Matrix2d H = J.transpose() * J + 1e-6 * Eigen::Matrix2d::Identity();
            Eigen::Vector2d d = -H.ldlt().solve(J.transpose() * r0);
            const double c0 = r0.squaredNorm();
            bool ok = false;
            for (int ls = 0; ls < 6; ++ls) {
                const double pn = std::clamp(ph + d(0), -roll_max, roll_max);
                const double tn = std::clamp(th + d(1), th_lo, th_hi);
                if (res(pn, tn).squaredNorm() < c0) { ph = pn; th = tn; ok = true; break; }
                d *= 0.5;
            }
            if (!ok) { break; }
        }
        phi_c_ = ph; th_c_ = th;
    }

    // One allocation over the 13 actuators, as the T2's wrench_allocator.h: the TARGET actuator state x_d (full
    // range, warm-started, a move penalty on the aileron) by box-constrained Gauss-Newton on
    // [w_F (F(x_d) - F_tot); w_M (M(x_d) - M_dem)] + regularisation; then every actuator moves the same fraction
    // of the way per cycle (closure), its own lag inverted and bounded by what it can reach this cycle (ANDI).
    void allocate(const Vec3 &F_tot, const Vec3 &M_dem, const Vec3 &vb, const Vec3 &F_dem) {
        const double dt = dt_;
        const Act &x = act_.x;
        Act a, lo, hi, pref, wr, sc;
        for (int i = 0; i < kAct; ++i) {
            const double tau = (i < EL) ? 1.0 / 25.0 : (i == AIL) ? 1.0 / 20.0 : (i < AZ ? 2.0 * 1.5 / 60.0 : 2.0 * 1.6 / 45.0);
            a(i) = 1.0 - std::exp(-dt / tau);
            lo(i) = lo_(i); hi(i) = hi_(i);   // a frozen actuator: lo = hi
            sc(i) = 0.5 * (m_.hi(i) - m_.lo(i));
        }
        // preferred: motors low (power), elevation toward the force's fore-aft direction, azimuth and aileron 0
        const double chi_d = std::atan2(F_dem.x(), std::max(-F_dem.z(), 1e-3));
        for (int i = 0; i < kRot; ++i) {
            pref(OM + i) = m_.lo(OM); wr(OM + i) = g_.reg_motor;
            pref(EL + i) = std::clamp(-chi_d, m_.lo(EL), m_.hi(EL)); wr(EL + i) = g_.reg_tilt;
            pref(AZ + i) = 0.0; wr(AZ + i) = g_.reg_az;
        }
        pref(AIL) = 0.0; wr(AIL) = g_.reg_ail;
        if (fault_ && g_.fault_joint && g_.fault_joint_pref > 0.0 && joint_init_) {   // L2's joint actuator solution
            for (int i = 0; i < kAct; ++i) { pref(i) = uj_(i); wr(i) = std::max(wr(i), 0.02) * g_.fault_joint_pref; }
        }
        if (fault_) {
            for (int i = 0; i < kRot; ++i) {
                wr(OM + i) *= g_.fault_reg_motor; wr(EL + i) *= g_.fault_reg_tilt; wr(AZ + i) *= g_.fault_reg_tilt;
            }
        }
        const Act xprev = xd_prev_init_ ? xd_prev_ : x;
        auto res = [&](const Act &xd) {
            Eigen::Matrix<double, 7 + kAct, 1> r;
            const Wrench W = totalWrench(m_, xd, vb, om_);
            r.head<3>() = g_.w_F * (W.F - F_tot);
            r.segment<3>(3) = g_.w_M * (W.M - M_dem);
            if (fault_) {   // body x, y, z force; body yaw moment
                r(0) *= g_.fault_w_fxy; r(1) *= g_.fault_w_fxy; r(2) *= g_.fault_w_fz; r(5) *= g_.fault_w_yaw;
            }
            r.segment<kAct>(6) = wr.cwiseProduct((xd - pref).cwiseQuotient(sc));
            r(6 + kAct) = std::sqrt(g_.w_move_ail) * (xd(AIL) - xprev(AIL)) / sc(AIL);
            return r;
        };
        Act xd = xprev.cwiseMax(lo).cwiseMin(hi);
        double c = res(xd).squaredNorm();
        for (int it = 0; it < g_.a_iters; ++it) {
            const auto r0 = res(xd);
            Eigen::Matrix<double, Eigen::Dynamic, kAct> A(7 + kAct, kAct);
            for (int j = 0; j < kAct; ++j) {
                Act xp = xd; const double h = 1e-4 * sc(j); xp(j) += h;
                A.col(j) = (res(xp) - r0) / h * sc(j);
            }
            Act dlo, dhi;
            for (int j = 0; j < kAct; ++j) {   // trust region: no iteration moves an actuator past half its range
                dlo(j) = std::max((lo(j) - xd(j)) / sc(j), -0.5); dhi(j) = std::min((hi(j) - xd(j)) / sc(j), 0.5);
            }
            const Eigen::VectorXd b = -r0;
            Act d = unified::solveBoxLS<kAct>(A, b, dlo, dhi, 1e-9);
            bool ok = false;
            for (int ls = 0; ls < 5; ++ls) {
                const Act xn = (xd + d.cwiseProduct(sc)).cwiseMax(lo).cwiseMin(hi);
                const double cn = res(xn).squaredNorm();
                if (cn < c) { xd = xn; c = cn; ok = true; break; }
                d *= 0.5;
            }
            if (!ok) { break; }
        }
        xd_prev_ = xd; xd_prev_init_ = true;
        const double closure = 1.0 - std::exp(-dt / std::max(g_.closure_tau, 1e-3));
        for (int i = 0; i < kAct; ++i) {
            if (!g_.invert) { cmd_(i) = xd(i); continue; }
            double dx = closure * (xd(i) - x(i));
            double r = 1e9;
            if (i >= EL && i < AIL) { r = (i < AZ ? 11.34 : 9.95) * dt; }   // the servos' rate limit
            dx = std::clamp(dx, std::max(a(i) * (m_.lo(i) - x(i)), -r), std::min(a(i) * (m_.hi(i) - x(i)), r));
            cmd_(i) = std::clamp(x(i) + dx / a(i), lo_(i), hi_(i));
        }
    }

    QpModel m_;
    UnifiedQpGains g_;
    Act lo_, hi_;                            // the allocation's box: the model's limits, a frozen actuator lo = hi
    bool fault_ = false, trim_valid_ = false;
    QpTrim::Result trim_;
    QpBand band_;
    double trim_t_ = 0.0;
    double phi_s_ = 0.0, th_s_ = 0.0;        // the slewed attitude command (fault mode)
    Act uj_ = Act::Zero();                   // the joint L2 plan (fault mode): actuators, roll, pitch
    double phj_ = 0.0, thj_ = 0.0;
    bool joint_init_ = false;
    Eigen::Vector2d slew_v_ = Eigen::Vector2d::Zero();
    double dt_ = 0.005;
    QpActuators act_;
    Act cmd_ = Act::Zero(), xd_prev_ = Act::Zero();
    bool xd_prev_init_ = false;
    std::vector<Act> x_cmd_hist_;
    px4_offboard::StaGains sta_;
    Vec3 w_sta_ = Vec3::Zero();
    bool init_ = false;
    long dbg_ = 0;
    Vec3 fm_lp_ = Vec3::Zero(), fmod_lp_ = Vec3::Zero(), tm_lp_ = Vec3::Zero(), tmod_lp_ = Vec3::Zero(), F_lp_ = Vec3::Zero();
    double phi_c_ = 0.0, th_c_ = 0.0, psi_c_ = 0.0;
    Vec3 p_ = Vec3::Zero(), v_ = Vec3::Zero(), om_ = Vec3::Zero(), wdot_ = Vec3::Zero(), f_b_ = Vec3(0, 0, -9.81),
         vair_ = Vec3::Zero();
    Mat3 R_ = Mat3::Identity();
    Vec3 pr_ = Vec3::Zero(), vr_ = Vec3::Zero(), ar_ = Vec3::Zero();
    double psir_ = 0.0, psidr_ = 0.0;
};

}  // namespace qp

#endif  // TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_UNIFIED_H
