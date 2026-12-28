#ifndef TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_INDI_H
#define TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_INDI_H

// THEIR CONTROLLER on THEIR aircraft: the unified incremental nonlinear controller of Mancinelli, Remes, de Croon and
// Smeur (IEEE T-RO 41, 2025), as published:
//   - coordinated-turn block (Eqs. 12-15; K_beta 0.15 s/m, V_psi 4 -> 6 m/s -- printed swapped in Eq. 14);
//   - error controller (Fig. 5, Table I, Table II): speed references saturated in the control frame, speed gains
//     1/1/3 s^-1, lateral speed feedback faded by K_y0 = 1 - K_psi_air, acceleration saturations; Euler-angle
//     errors x Kv mapped to body rates by T^-1, rate errors x 4Kv/4Kv/5Kv; Kv = 1 - 0.03 Va;
//   - one nonlinear allocation over the 13 physical actuators AND theta, phi (Eqs. 7-11, 22-24): cost
//     ||W_nu (f(x0,u) - f(x0,u0) + y0dot - nu)||^2 + gamma_u ||W_u (u - u_d)||^2 on actuators normalised by half
//     their range (Eq. 10), W_nu = diag(.005,.005,.008,.015,.015,.015), W_u = diag(3 x4, 0 x4, 1.5 Va x4, 0.5,
//     100 - 15 Va x2), gamma_u 1e-6, u_d = (150 x4, 0 x8, 0, theta_d, phi_d); bounds Table IV, roll +-40 deg, pitch
//     by the AoA protection (Table V, Eqs. 19-21), the vertical specific force below g - 2.5 m/s^2 (Eq. 24);
//   - the measured accelerations and f(x0, u0) through the same second-order filter (13 rad/s, Fig. 3); the
//     actuator state u0 from the identified actuator model (Table III) driven by the commands.
// What differs, all stated: SQP (fmincon) is replaced by box-constrained Gauss-Newton warm-started from the last
// solution (the October faithfulness check matched their Fig. 6 cases with the same cost); Eq. 24 enters as a stiff
// one-sided penalty; one loop rate for both controllers; the navigation feeds speed references from a position
// error (speed reference = path speed + k_pos * position error, the published loop has no position term) and,
// optionally, the reference acceleration as a feedforward. `outer_sta` replaces the error controller's linear part
// by OUR translational law (the isolation arm, as on the T2).
//
// Frames: NED, FRD. ROS-free, header-only.

#include "tiltrotor_unified_control/common/wrap_angle.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <eigen3/Eigen/Eigen>

#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/common/sta_reaching_law.h"
#include "tiltrotor_unified_control/quadplane/qp_model.h"

namespace qp {

struct TudGains {
    double kv_slope = 0.03;
    double k_att = 1.0, k_pq = 4.0, k_r = 5.0;             // x Kv [1/s] (Table I)
    Vec3 k_speed = Vec3(1.0, 1.0, 3.0);                     // [1/s]
    Vec3 v_lo = Vec3(-4, -8, -3), v_hi = Vec3(15, 8, 3);   // speed saturations (control frame, NED) [m/s]
    Vec3 a_lo = Vec3(-2, -7, -4), a_hi = Vec3(7, 7, 4);    // acceleration saturations [m/s^2]
    double k_pos = 1.0;                                     // navigation: position error -> speed reference [1/s]
    bool a_ff = true;                                       // navigation: reference acceleration feedforward
    double v_psi_lo = 4.0, v_psi_hi = 6.0, k_beta = 0.15, k_psi = 1.0;
    double filt_wn = 13.0;
    Eigen::Matrix<double, 6, 1> w_nu = (Eigen::Matrix<double, 6, 1>() << .005, .005, .008, .015, .015, .015).finished();
    double gamma_u = 1e-6;
    double roll_max = 40.0 * M_PI / 180.0, th_hard_lo = -20.0 * M_PI / 180.0, th_hard_hi = 80.0 * M_PI / 180.0;
    double alpha_lo = 2.0 * M_PI / 180.0, alpha_hi = 15.0 * M_PI / 180.0, v_prot = 6.0;
    double sigma_z = 2.5, w_eq24 = 10.0;
    int iterations = 10;
    bool warm_start = false;                                // their SQP starts from u0 (false); true: last solution
    // THEIR FAULT-TOLERANT SCHEME (Mancinelli, Voss & Smeur, AIAA SciTech 2025) with that paper's settings: cascaded
    // allocation (stage 1: physical actuators AND attitude for the linear demand, angular demand 0; their attitude
    // error controller; stage 2: physical actuators at the current attitude), Table 1 limits, Table 3 weights (default
    // and failure sets), Table 2 failure constraints (failed motor at 150 rad/s, its tilts at 0, roll restricted to the
    // failed side), u_d = (150 x4, 0 x9, 0, 0).
    bool ftc = false;
    // isolation arm: OUR translational law instead of the linear error controller
    bool outer_sta = false;
    Vec3 sta_lambda = Vec3(1.5, 1.5, 2.0), sta_k1 = Vec3(0.30, 0.30, 0.40), sta_k2 = Vec3(0.12, 0.12, 0.20);   // OUR L1 (unified_controller.h)
    Vec3 sta_beta = Vec3(1.05, 1.05, 0.0), sta_w_limit = Vec3(3, 3, 3), sta_a_max = Vec3(6, 6, 6);
};

class TudController {
public:
    static constexpr int NZ = kAct + 2;   // actuators, theta, phi
    using VecZ = Eigen::Matrix<double, NZ, 1>;
    using Vec6 = Eigen::Matrix<double, 6, 1>;

    void configure(const QpModel &m, const TudGains &g, double dt) {
        m_ = m; g_ = g; dt_ = dt;
        act_.configure(m, dt);
        sta_.k1 = g.sta_k1; sta_.k2 = g.sta_k2; sta_.k4 = Vec3::Zero(); sta_.beta = g.sta_beta;
        half_.head<kAct>() = 0.5 * (m.hi - m.lo);
        half_(kAct) = 0.5 * (g.th_hard_hi - g.th_hard_lo);
        half_(kAct + 1) = g.roll_max;
        if (g.ftc) {   // their SciTech 2025 Table 1 ranges (Eq. 10 normalisation)
            const double D = M_PI / 180.0;
            for (int i = 0; i < kRot; ++i) { half_(OM + i) = 440.0; half_(EL + i) = 75.0 * D; half_(AZ + i) = 95.0 * D; }
            half_(kAct) = 30.0 * D; half_(kAct + 1) = 65.0 * D;
        }
        init_ = false;
    }
    void reset(const Act &u0) { act_.reset(u0); cmd_ = u0; init_ = false; w_sta_.setZero(); }
    // Measurements: position, velocity (NED), attitude R (body FRD -> NED), body rates, body angular acceleration,
    // specific force (body), pitot airspeed and vane sideslip (their air data, Eqs. 19-20).
    void setState(const Vec3 &p, const Vec3 &v, const Mat3 &R, const Vec3 &w, const Vec3 &wdot, const Vec3 &f_b,
                  double va_pitot, double beta_vane) {
        p_ = p; v_ = v; R_ = R; om_ = w; wdot_ = wdot; f_b_ = f_b; va_ = std::max(0.0, va_pitot); beta_ = beta_vane;
    }
    void setReference(const Vec3 &p, const Vec3 &v, const Vec3 &a, double psi, double psi_dot) {
        pr_ = p; vr_ = v; ar_ = a; psir_ = psi; psidr_ = psi_dot;
    }
    const Act &actuatorModel() const { return act_.x; }
    // Told that motor i (0-based; their motor i+1) failed: their Table 2 constraints and failure weights (ftc mode).
    void setMotorFailure(int i) { failed_ = i; }
    Vec3 attitudeCommand() const { return Vec3(phi_c_, th_c_, 0.0); }

    const Act &update() {
        const double dt = dt_;
        const Vec3 eul = euler(R_);
        const double phi = eul(0), th = eul(1), psi = eul(2);
        const double Va = va_;
        const double Kv = std::max(0.2, 1.0 - g_.kv_slope * Va);
        const Vec3 a_W = R_ * f_b_ + m_.gravity * Vec3::UnitZ();   // measured linear acceleration, NED
        Vec6 y0;
        y0 << a_W, wdot_;
        if (!init_) { phi_c_ = phi; th_c_ = th; sol_.head<kAct>() = act_.x; sol_(kAct) = th; sol_(kAct + 1) = phi; }
        VecZ z0;
        z0.head<kAct>() = act_.x;
        z0(kAct) = th; z0(kAct + 1) = phi;
        const Vec6 f0 = f(z0, psi);
        if (!init_) { fy_ = y0; dfy_.setZero(); ff_ = f0; dff_.setZero(); init_ = true; }
        filt(fy_, dfy_, y0, dt);
        filt(ff_, dff_, f0, dt);

        // ---- coordinated turn (Eqs. 12-15) ----
        const double kpa = std::clamp((Va - g_.v_psi_lo) / (g_.v_psi_hi - g_.v_psi_lo), 0.0, 1.0);
        double lat_rot = 0.0;
        for (int i = 0; i < kRot; ++i) {
            const double W = act_.x(OM + i);
            lat_rot += W * W * std::sin(act_.x(AZ + i)) * std::cos(act_.x(EL + i));
        }
        const double yc = f_b_.y() - m_.kT0 * kFactor(m_, Va) / m_.mass * lat_rot;
        const double psi_dot_m = (1.0 - kpa) * (g_.k_psi * wrap(psir_ - psi) + psidr_);
        const double psi_dot_ref = 9.81 * std::tan(phi) / std::max(10.0, Va) * kpa - yc * g_.k_beta + psi_dot_m;

        // ---- error controller ----
        const Mat3 Rc = Eigen::AngleAxisd(psi, Vec3::UnitZ()).toRotationMatrix();   // control frame -> NED
        Vec3 a_des_W;
        if (g_.outer_sta) {   // OUR translational law (isolation arm)
            const Vec3 e_p = p_ - pr_, e_v = v_ - vr_;
            const Vec3 s = e_v + g_.sta_lambda.cwiseProduct(e_p);
            const Vec3 u = px4_offboard::staReachingStep(s, w_sta_, sta_, g_.sta_w_limit, false, dt);
            a_des_W = ar_ - g_.sta_lambda.cwiseProduct(e_v) + u;
            for (int i = 0; i < 3; ++i) { a_des_W(i) = std::clamp(a_des_W(i), -g_.sta_a_max(i), g_.sta_a_max(i)); }
        } else {
            Vec3 vref_c = Rc.transpose() * (vr_ + g_.k_pos * (pr_ - p_));
            for (int i = 0; i < 3; ++i) { vref_c(i) = std::clamp(vref_c(i), g_.v_lo(i), g_.v_hi(i)); }
            const Vec3 v_c = Rc.transpose() * v_;
            const double ky0 = 1.0 - kpa;
            Vec3 a_c(g_.k_speed(0) * (vref_c(0) - v_c(0)), g_.k_speed(1) * (vref_c(1) - ky0 * v_c(1)),
                     g_.k_speed(2) * (vref_c(2) - v_c(2)));
            for (int i = 0; i < 3; ++i) { a_c(i) = std::clamp(a_c(i), g_.a_lo(i), g_.a_hi(i)); }
            a_des_W = Rc * a_c + (g_.a_ff ? ar_ : Vec3::Zero());
        }
        if (g_.ftc) { return updateFtc(z0, a_des_W, psi_dot_ref, phi, th, psi, Kv, dt); }
        // attitude: Euler errors x Kv -> body rates by T^-1 (Eq. 29) -> rate errors x gains
        const double phid = g_.k_att * Kv * (phi_c_ - phi), thd = g_.k_att * Kv * (th_c_ - th);
        const double sf = std::sin(phi), cf = std::cos(phi), st = std::sin(th), ct = std::cos(th);
        const Vec3 om_ref(phid - st * psi_dot_ref, cf * thd + sf * ct * psi_dot_ref, -sf * thd + cf * ct * psi_dot_ref);
        const Vec3 nu_ang(g_.k_pq * Kv * (om_ref(0) - om_(0)), g_.k_pq * Kv * (om_ref(1) - om_(1)),
                          g_.k_r * Kv * (om_ref(2) - om_(2)));
        Vec6 nu;
        nu << a_des_W, nu_ang;
        const Vec6 target = ff_ - fy_ + nu;   // f(x0,u) - f(x0,u0) = nu - y0dot

        // ---- allocation ----
        VecZ lo, hi;
        lo.head<kAct>() = m_.lo; hi.head<kAct>() = m_.hi;
        lo(kAct) = g_.th_hard_lo; hi(kAct) = g_.th_hard_hi;
        lo(kAct + 1) = -g_.roll_max; hi(kAct + 1) = g_.roll_max;
        if (Va > g_.v_prot) {   // AoA protection (Eqs. 19-21)
            const double zd = v_.z();
            const double gam = (Va <= 3.0 || Va <= zd) ? 0.0 : std::asin(std::clamp(-zd / Va, -1.0, 1.0));
            lo(kAct) = std::max(lo(kAct), g_.alpha_lo + gam);
            hi(kAct) = std::min(hi(kAct), g_.alpha_hi + gam);
            if (lo(kAct) > hi(kAct)) { lo(kAct) = hi(kAct) = 0.5 * (lo(kAct) + hi(kAct)); }
        }
        VecZ ud = VecZ::Zero(), wu = VecZ::Zero();
        for (int i = 0; i < kRot; ++i) { ud(OM + i) = 150.0; wu(OM + i) = 3.0; wu(AZ + i) = 1.5 * Va; }
        wu(AIL) = 0.5;
        const double vab = std::clamp(Va, 0.0, 100.0 / 15.0);
        wu(kAct) = wu(kAct + 1) = 100.0 - 15.0 * vab;
        // their SQP starts from u0 (the actuator model and the current attitude), as in their Fig. 6
        const VecZ z = solveAllocation(g_.warm_start ? sol_ : z0, target, lo, hi, ud, wu, psi, g_.iterations, eq24_);
        sol_ = z;
        if (std::getenv("QP_DEBUG") && (++dbg_ % 100) == 0) {
            const Vec6 fz = f(z, psi);
            std::printf("DBG Va %.1f nu [%.2f %.2f %.2f | %.2f %.2f %.2f] y0f [%.2f %.2f %.2f] f0f [%.2f %.2f %.2f] tgt [%.2f %.2f %.2f] f(z) [%.2f %.2f %.2f | %.2f %.2f %.2f] th %.1f (lo %.1f hi %.1f) phi %.1f W %.0f %.0f %.0f %.0f b %.0f %.0f %.0f %.0f\n",
                Va, nu(0), nu(1), nu(2), nu(3), nu(4), nu(5), fy_(0), fy_(1), fy_(2), ff_(0), ff_(1), ff_(2),
                target(0), target(1), target(2), fz(0), fz(1), fz(2), fz(3), fz(4), fz(5), z(kAct) * 57.3,
                lo(kAct) * 57.3, hi(kAct) * 57.3, z(kAct + 1) * 57.3, z(0), z(1), z(2), z(3), z(4) * 57.3, z(5) * 57.3,
                z(6) * 57.3, z(7) * 57.3);
            VecZ za = z0; za.head<kAct>() = z.head<kAct>();   // actuators only
            VecZ zt = z0; zt(kAct) = z(kAct); zt(kAct + 1) = z(kAct + 1);   // attitude only
            const Vec6 fa = f(za, psi), ft = f(zt, psi);
            std::printf("    u0 W %.0f %.0f %.0f %.0f b %.0f %.0f %.0f %.0f | th0 %.1f | f(z0) z %.2f, actuators-only z %.2f, attitude-only z %.2f\n",
                z0(0), z0(1), z0(2), z0(3), z0(4) * 57.3, z0(5) * 57.3, z0(6) * 57.3, z0(7) * 57.3, z0(kAct) * 57.3,
                f0(2), fa(2), ft(2));
        }
        th_c_ = z(kAct); phi_c_ = z(kAct + 1);
        cmd_ = z.head<kAct>();
        act_.step(cmd_);   // the actuator model (u0 for the next cycle)
        return cmd_;
    }

    static Vec3 euler(const Mat3 &R) {
        return Vec3(std::atan2(R(2, 1), R(2, 2)), std::asin(std::clamp(-R(2, 0), -1.0, 1.0)), std::atan2(R(1, 0), R(0, 0)));
    }
    static Mat3 rot(double phi, double th, double psi) {
        return (Eigen::AngleAxisd(psi, Vec3::UnitZ()) * Eigen::AngleAxisd(th, Vec3::UnitY()) *
                Eigen::AngleAxisd(phi, Vec3::UnitX())).toRotationMatrix();
    }

    // TEST HOOK (their Fig. 6): one allocation at rest (wings level, no climb, zero rates) from z0 with increment dnu,
    // airspeed Va, preferred attitude (th_d, ph_d); `figure` = the settings their figure evidently used (elevation
    // >= -130 deg, no AoA bounds, no Eq. 24), else Table IV and Table V. Runs the controller's own solver to convergence.
    VecZ allocateStatic(const VecZ &z0, const Vec6 &dnu, double Va, double th_d, double ph_d, bool figure) {
        va_ = Va; beta_ = 0.0; v_.setZero(); om_.setZero();
        const Vec6 target = f(z0, 0.0) + dnu;
        VecZ lo, hi;
        lo.head<kAct>() = m_.lo; hi.head<kAct>() = m_.hi;
        lo(kAct) = g_.th_hard_lo; hi(kAct) = g_.th_hard_hi;
        lo(kAct + 1) = -g_.roll_max; hi(kAct + 1) = g_.roll_max;
        if (figure) { for (int i = 0; i < kRot; ++i) { lo(EL + i) = -130.0 * M_PI / 180.0; } }
        else if (Va > g_.v_prot) { lo(kAct) = std::max(lo(kAct), g_.alpha_lo); hi(kAct) = std::min(hi(kAct), g_.alpha_hi); }
        VecZ ud = VecZ::Zero(), wu = VecZ::Zero();
        for (int i = 0; i < kRot; ++i) { ud(OM + i) = 150.0; wu(OM + i) = 3.0; wu(AZ + i) = 1.5 * Va; }
        wu(AIL) = 0.5;
        ud(kAct) = th_d; ud(kAct + 1) = ph_d;
        const double vab = std::clamp(Va, 0.0, 100.0 / 15.0);
        wu(kAct) = wu(kAct + 1) = 100.0 - 15.0 * vab;
        return solveAllocation(z0, target, lo, hi, ud, wu, 0.0, 300, !figure);
    }

    // Their Fig. 7 (SciTech 2025): the STAGE-1 cost with the attitude FIXED at (theta, phi), hover, motor `failed`
    // lost (Table 2 constraints and failure weights, the roll half-range constraint NOT applied), the actuators
    // optimised. They read each motor's roll constraint off this surface: the half of the roll range holding its
    // global minimum ("each motor failure case requires a unique constraint").
    double ftcStage1CostAt(int failed, double theta, double phi, int iterations = 100) {
        va_ = 0.0; beta_ = 0.0; v_.setZero(); om_.setZero();
        VecZ lo, hi, ud, wu1, wu2;
        Vec6 wn1, wn2;
        ftcSetup(failed, lo, hi, ud, wu1, wu2, wn1, wn2);
        lo(kAct) = hi(kAct) = theta; lo(kAct + 1) = hi(kAct + 1) = phi;
        VecZ z0 = VecZ::Zero();
        const double wh = std::sqrt(m_.mass * m_.gravity / 3.0 / m_.kT0);
        for (int i = 0; i < kRot; ++i) { z0(OM + i) = (i == failed) ? 150.0 : wh; }
        z0(kAct) = theta; z0(kAct + 1) = phi;
        const VecZ z = solveAllocationW(z0, Vec6::Zero(), lo, hi, ud, wu1, 0.0, iterations, false, wn1, kFtcGamma);
        const double sg = std::sqrt(kFtcGamma);
        return wn1.cwiseProduct(f(z, 0.0)).squaredNorm() + (sg * wu1.cwiseProduct((z - ud).cwiseQuotient(half_))).squaredNorm();
    }

private:
    static constexpr double kFtcGamma = 3e-7;
    // The roll half per lost motor, by THEIR procedure: the half of their Fig. 7 stage-1 cost surface holding its
    // global minimum (test/qp_fig7.cpp; motor 3: global minimum theta 63, phi 90 deg and local minimum -18 / -87 deg,
    // against their 67 / 90 and -15 / -90). It follows the lost rotor's SPIN direction, not its side: motors 1 and 3
    // roll >= 0, motors 2 and 4 roll <= 0 -- their stated cases (motor 3: roll >= 0; back-left motor 4: roll <= 0)
    // agree. A side rule (right-side motors 2, 3: roll >= 0) is wrong for the two front motors.
    static constexpr int kFtcRollSign[kRot] = {+1, -1, +1, -1};
    // Their Tables 1-3 (SciTech 2025): constraints, desired actuator state and weights, default (failed < 0) or with
    // motor `failed` lost (Table 2 without the roll half-range, which updateFtc adds).
    void ftcSetup(int failed, VecZ &lo, VecZ &hi, VecZ &ud, VecZ &wu1, VecZ &wu2, Vec6 &wn1, Vec6 &wn2) const {
        const bool fail = failed >= 0;
        const double D = M_PI / 180.0;
        for (int i = 0; i < kRot; ++i) {   // Table 1
            lo(OM + i) = 120.0; hi(OM + i) = 1000.0;
            lo(EL + i) = -130.0 * D; hi(EL + i) = 20.0 * D;
            lo(AZ + i) = -95.0 * D; hi(AZ + i) = 95.0 * D;
        }
        lo(AIL) = m_.lo(AIL); hi(AIL) = m_.hi(AIL);
        lo(kAct) = -15.0 * D; hi(kAct) = 45.0 * D;
        lo(kAct + 1) = -65.0 * D; hi(kAct + 1) = 65.0 * D;
        if (fail) {   // Table 2
            lo(OM + failed) = hi(OM + failed) = 150.0;
            lo(EL + failed) = hi(EL + failed) = 0.0;
            lo(AZ + failed) = hi(AZ + failed) = 0.0;
        }
        ud = VecZ::Zero();
        for (int i = 0; i < kRot; ++i) { ud(OM + i) = 150.0; }
        // Table 3 (their units), stage 1 and stage 2, default / failure
        wu1 = VecZ::Zero(); wu2 = VecZ::Zero();
        for (int i = 0; i < kRot; ++i) { wu1(OM + i) = fail ? 70.0 : 10.0; wu2(OM + i) = 20.0; }
        wu1(AIL) = wu2(AIL) = 0.5;
        wu1(kAct) = wu1(kAct + 1) = fail ? 1.0 : 100.0;
        if (fail) { wn1 << 0.1, 0.1, 0.1, 0.01, 0.01, 0.01; } else { wn1 << 0.01, 0.01, 0.05, 0.1, 0.1, 0.1; }
        wn2 << 0.01, 0.01, 0.05, 0.1, 0.1, fail ? 0.05 : 0.1;
    }
    // Their cascaded fault-tolerant allocation (SciTech 2025, Section II.D, Tables 1-3).
    const Act &updateFtc(const VecZ &z0, const Vec3 &a_des_W, double psi_dot_ref, double phi, double th, double psi,
                         double Kv, double dt) {
        (void)dt;
        const bool fail = failed_ >= 0;
        VecZ lo, hi, ud, wu1, wu2;
        Vec6 wn1, wn2;
        ftcSetup(failed_, lo, hi, ud, wu1, wu2, wn1, wn2);
        if (fail) {   // their Table 2 roll constraint: the half of the roll range holding the global minimum
            if (kFtcRollSign[failed_] > 0) { lo(kAct + 1) = 0.0; } else { hi(kAct + 1) = 0.0; }
        }
        const double gam = kFtcGamma;
        // stage 1: the attitude, for the linear demand (angular demand zero)
        Vec6 y1; y1 << a_des_W, Vec3::Zero();
        const Vec6 t1 = ff_ - fy_ + y1;
        VecZ start1 = ftc_init_ ? sol1_ : z0;
        sol1_ = solveAllocationW(start1, t1, lo, hi, ud, wu1, psi, g_.iterations, false, wn1, gam);
        ftc_init_ = true;
        th_c_ = sol1_(kAct); phi_c_ = sol1_(kAct + 1);
        // their attitude error controller (Eq. 11 kinematics), the T-RO gains
        const double phid = g_.k_att * Kv * (phi_c_ - phi), thd = g_.k_att * Kv * (th_c_ - th);
        const double sf = std::sin(phi), cf = std::cos(phi), st = std::sin(th), ct = std::cos(th);
        const Vec3 om_ref(phid - st * psi_dot_ref, cf * thd + sf * ct * psi_dot_ref, -sf * thd + cf * ct * psi_dot_ref);
        const Vec3 nu_ang(g_.k_pq * Kv * (om_ref(0) - om_(0)), g_.k_pq * Kv * (om_ref(1) - om_(1)),
                          g_.k_r * Kv * (om_ref(2) - om_(2)));
        // stage 2: the physical actuators at the current attitude
        Vec6 y2; y2 << a_des_W, nu_ang;
        const Vec6 t2 = ff_ - fy_ + y2;
        VecZ lo2 = lo, hi2 = hi;
        lo2(kAct) = hi2(kAct) = z0(kAct); lo2(kAct + 1) = hi2(kAct + 1) = z0(kAct + 1);
        VecZ wu2b = wu2; wu2b(kAct) = wu2b(kAct + 1) = 0.0;
        const VecZ z2 = solveAllocationW(z0, t2, lo2, hi2, ud, wu2b, psi, g_.iterations, false, wn2, gam);
        cmd_ = z2.head<kAct>();
        act_.step(cmd_);
        return cmd_;
    }
    // Box-constrained Gauss-Newton on the allocation cost (Eqs. 7, 10, 22-24), from z_start.
    VecZ solveAllocation(const VecZ &z_start, const Vec6 &target, const VecZ &lo, const VecZ &hi, const VecZ &ud,
                         const VecZ &wu, double psi, int iterations, bool eq24) const {
        return solveAllocationW(z_start, target, lo, hi, ud, wu, psi, iterations, eq24, g_.w_nu, g_.gamma_u);
    }
    VecZ solveAllocationW(const VecZ &z_start, const Vec6 &target, const VecZ &lo, const VecZ &hi, const VecZ &ud,
                          const VecZ &wu, double psi, int iterations, bool eq24, const Vec6 &wnu, double gam) const {
        const double sg = std::sqrt(gam);
        auto res = [&](const VecZ &z) {
            Eigen::Matrix<double, 6 + NZ + 1, 1> r;
            const Vec6 fz = f(z, psi);
            r.head<6>() = wnu.cwiseProduct(fz - target);
            r.segment<NZ>(6) = sg * wu.cwiseProduct((z - ud).cwiseQuotient(half_));
            r(6 + NZ) = eq24 ? g_.w_eq24 * std::max(0.0, fz(2) - (m_.gravity - g_.sigma_z)) : 0.0;
            return r;
        };
        VecZ z = z_start.cwiseMax(lo).cwiseMin(hi);
        double c = res(z).squaredNorm();
        for (int it = 0; it < iterations; ++it) {
            const auto r0 = res(z);
            Eigen::Matrix<double, Eigen::Dynamic, NZ> A(6 + NZ + 1, NZ);
            for (int j = 0; j < NZ; ++j) {
                VecZ zp = z;
                const double h = 1e-5 * half_(j);
                zp(j) += h;
                A.col(j) = (res(zp) - r0) / h * half_(j);   // columns in normalised units
            }
            VecZ dlo, dhi;
            for (int j = 0; j < NZ; ++j) {
                dlo(j) = std::max((lo(j) - z(j)) / half_(j), -0.5);
                dhi(j) = std::min((hi(j) - z(j)) / half_(j), 0.5);
            }
            const Eigen::VectorXd b = -r0;
            VecZ d = unified::solveBoxLS<NZ>(A, b, dlo, dhi, 1e-12);
            bool ok = false;
            for (int ls = 0; ls < 8; ++ls) {
                const VecZ zn = (z + d.cwiseProduct(half_)).cwiseMax(lo).cwiseMin(hi);
                const double cn = res(zn).squaredNorm();
                if (cn < c) { z = zn; c = cn; ok = true; break; }
                d *= 0.5;
            }
            if (!ok) { break; }
        }
        return z;
    }
    static double wrap(double a) { return unified::wrapAngle(a); }
    // Model accelerations (Eq. 43) at z: linear in NED with the force rotated by the virtual attitude, angular in
    // body axes at the current rates; the aerodynamics at Va (pitot), beta (vane) and alpha = theta - gamma (Eq. 19)
    // with theta the VIRTUAL pitch, as in their allocation.
    Vec6 f(const VecZ &z, double psi) const {
        const Mat3 Rv = rot(z(kAct + 1), z(kAct), psi);
        const Act u = z.head<kAct>();
        const Vec3 vb = airDataBody(va_, beta_, z(kAct), v_.z());
        const Wrench w = totalWrench(m_, u, vb, om_);
        Vec6 out;
        out.head<3>() = Rv * w.F / m_.mass + m_.gravity * Vec3::UnitZ();
        out.tail<3>() = m_.inertia.inverse() * (w.M - om_.cross(m_.inertia * om_));
        return out;
    }
    void filt(Vec6 &y, Vec6 &dy, const Vec6 &u, double dt) const {
        const double wn = g_.filt_wn, zeta = 0.7071;
        dy += (wn * wn * (u - y) - 2.0 * zeta * wn * dy) * dt;
        y += dy * dt;
    }

    QpModel m_;
    TudGains g_;
    double dt_ = 0.005;
    QpActuators act_;
    VecZ sol_ = VecZ::Zero(), half_ = VecZ::Ones();
    Act cmd_ = Act::Zero();
    Vec6 fy_ = Vec6::Zero(), dfy_ = Vec6::Zero(), ff_ = Vec6::Zero(), dff_ = Vec6::Zero();
    double phi_c_ = 0.0, th_c_ = 0.0;
    bool init_ = false, eq24_ = true, ftc_init_ = false;
    int failed_ = -1;
    VecZ sol1_ = VecZ::Zero();
    long dbg_ = 0;
    Vec3 p_ = Vec3::Zero(), v_ = Vec3::Zero(), om_ = Vec3::Zero(), wdot_ = Vec3::Zero(), f_b_ = Vec3(0, 0, -9.81);
    double va_ = 0.0, beta_ = 0.0;
    Mat3 R_ = Mat3::Identity();
    Vec3 pr_ = Vec3::Zero(), vr_ = Vec3::Zero(), ar_ = Vec3::Zero();
    double psir_ = 0.0, psidr_ = 0.0;
    px4_offboard::StaGains sta_;
    Vec3 w_sta_ = Vec3::Zero();
};

}  // namespace qp

#endif  // TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_INDI_H
