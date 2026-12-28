#ifndef TILTROTOR_UNIFIED_CONTROL_MPC_BASELINE_H
#define TILTROTOR_UNIFIED_CONTROL_MPC_BASELINE_H

// A second state-of-the-art baseline, the MODEL-PREDICTIVE unified family, on the T2: a nonlinear MPC of the structure
// of Chen, Hu, Geng, Bai, Mousaei and Scherer, "A Unified MPC Strategy for a Tilt-rotor VTOL UAV Towards Seamless Mode
// Transitioning", AIAA SciTech 2024 (arXiv 2402.07375).
//
//  - Velocity-tracking NMPC, horizon 25 x 10 ms (their Sec. 4.1). Prediction state: velocity, common nacelle tilt,
//    roll, pitch, yaw. Inputs: front-pair thrust, tail thrust, tilt rate (|.| <= pi/4 rad/s, their Eq. 17), roll /
//    pitch / yaw setpoints (|roll|, |pitch| <= pi/3, their Eq. 16). Forces: each rotor's thrust along its axis plus the
//    T2 model's aerodynamics at the estimated air velocity; the predicted PITCH moment (rotors at their positions, the
//    aerodynamics at the current surface positions) is kept near zero -- the one moment the MPC's own inputs set on
//    the T2; roll and yaw belong to the allocation (differential thrust and tilt, surfaces) (their prediction model
//    carries I^-1 tau, Eq. 23; without it the front/tail split ran the elevator into its stop and departed at 15 m/s).
//    The attitude follows its setpoint as a first-order lag (the
//    inner loop's closed loop). Cost, their Table 2: velocity error 20 / 10 / 50 (along-track, cross-track, vertical;
//    terminal the same), attitude 10 / 20 / 10 (roll and pitch toward level, yaw toward the reference heading),
//    attitude rate 3, inputs (thrust 0.025, tilt rate 1, setpoints 10 / 20 / 10).
//    Solved by Gauss-Newton single shooting with the box constraints, the inputs held over 5 blocks of 5 steps (move
//    blocking), warm-started. THEIR solver: CasADi multiple shooting at full input resolution -- a stated difference.
//  - Their inner loop (Eqs. 21-22): attitude P to a rate setpoint, rate PD to a torque.
//  - Their allocation (Eqs. 24-29): the wrench (the MPC's first-step force and the inner loop's torque, as linear and
//    angular accelerations, unweighted) linearised at the previous command, least squares within the actuator bounds,
//    least-norm as their text says (a small Tikhonov term) and with a per-cycle step limit -- the standard stabilisers of
//    an incremental allocation, which their paper does not detail (without them it diverged above ~11 m/s here);
//    the common tilt comes from the MPC directly, as in their scheme. On the T2 the differential tilt is an
//    allocation variable (it is the T2's yaw actuator).
//  - A position loop in front (their MPC tracks velocity only): v_sp = v_ref + k_pos (p_ref - p), the reference
//    acceleration fed along the horizon.
//  - Their soft tilt term (Eq. 20) is NOT reproduced: its constants and their Table 3 disagree (Table 3 cannot be
//    obtained from Eq. 20 with the tilt in degrees or radians). A tunable penalty on forward tilt at low airspeed
//    stands for it.
// Parameters the paper does not give (inner-loop gains, the attitude lag, the position gain, the soft-term weight and
// speed) are tuned by CMA-ES with the same budget as every other baseline. The infrastructure (air data, latency
// compensation, actuator model) is identical to IndiNcaController, so only the control law differs.
//
// Frames: ENU world, FLU body (the T2 model's). ROS-free, header-only.

#include "tiltrotor_unified_control/common/wrap_angle.h"
#include <algorithm>
#include <array>
#include <cmath>

#include <eigen3/Eigen/Eigen>

#include "tiltrotor_unified_control/air_data.h"
#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/vehicle_model.h"
#include "tiltrotor_unified_control/wrench_allocator.h"

namespace unified {

struct MpcGains {
    double k_pos = 0.8;                                    // position loop [1/s]
    Vec3 q_v = Vec3(20.0, 10.0, 50.0);                     // along, cross, vertical (their Table 2)
    Vec3 q_att = Vec3(10.0, 20.0, 10.0);                   // roll, pitch, yaw - yaw_ref
    double q_rate = 3.0;
    double r_thrust = 0.025, r_tilt_rate = 1.0;
    Vec3 r_sp = Vec3(10.0, 20.0, 10.0);                    // roll, pitch, yaw setpoints
    double tau_att = 0.2, tau_yaw = 0.4;                   // the inner loop's closed loop in the prediction [s]
    double w_soft = 10.0, v_soft = 8.0;                    // forward-tilt penalty below v_soft [m/s]
    int iterations = 2;
    double q_m = 100.0;                                    // predicted pitch moment [per (N m)^2]
    double alloc_lambda = 1e-3, alloc_step = 0.2;          // least-norm term; step limit (normalised units per cycle)
    // DIAGNOSTIC variant, not their method: the wrench handed to OUR allocator (wrench_allocator.h, priorities and
    // lag inversion) instead of their least squares -- isolates the planning layer from the allocation
    bool alloc_ours = false;
    double alloc_closure = 0.04;
    bool alloc_pref_tilt = false;   // with alloc_ours: the allocator's tilt preference is the MPC's planned tilt
    Vec3 kp_att = Vec3(5.0, 5.0, 2.5);                     // attitude P [1/s]
    Vec3 kp_rate = Vec3(20.0, 20.0, 10.0);                 // rate P [1/s]
    Vec3 kd_rate = Vec3(0.02, 0.02, 0.01);                 // rate D on the measured angular acceleration [s]
};

class MpcBaselineController {
public:
    static constexpr int NS = 25, NB = 5, NU = 6, NZ = NB * NU;   // steps, blocks, inputs per block, decisions
    static constexpr int NR = NS * 11 + NB * NU + 3;              // residuals
    using VecZ = Eigen::Matrix<double, NZ, 1>;
    using VecR = Eigen::Matrix<double, NR, 1>;

    void configure(const VehicleModel &m, const ActuatorDynamics &dyn, const AirDataConfig &air, const MpcGains &g,
                   double dt) {
        m_ = m; dyn_ = dyn; g_ = g; dt_ = dt;
        air_.configure(m, air);
        alloc_.configure(m, dyn, dt, g.alloc_closure);
        reset();
    }
    MpcGains &gains() { return g_; }
    AirDataEstimator &airData() { return air_; }
    void reset() {
        x_.setZero();
        x_.head<3>().setConstant(std::sqrt(m_.mass * m_.gravity / 3.0 / m_.rotors[0].k));
        cmd_ = x_;
        alloc_.reset(x_);
        air_.reset();
        init_ = false;
        state_delay_ = 0.0;
    }
    void setStateDelay(double d) { state_delay_ = d; }
    void setState(const Vec3 &p, const Vec3 &v, const Mat3 &R, const Vec3 &w) { p_m_ = p; v_m_ = v; R_ = R; om_ = w; }
    void setImu(const Vec3 &a_spf_b, const Vec3 &omega_dot_b, bool fresh) { a_spf_ = a_spf_b; wdot_ = omega_dot_b; fresh_ = fresh; }
    void setReference(const Vec3 &p, const Vec3 &v, const Vec3 &a, double psi) { pr_ = p; vr_ = v; ar_ = a; psir_ = psi; }
    const Act &actuatorState() const { return x_; }

    const Act &update() {
        const double dt = dt_;
        // latency compensation and air data, identical to the other controllers
        const Vec3 acc_W = R_ * a_spf_ - m_.gravity * Vec3::UnitZ();
        const Vec3 p = p_m_ + v_m_ * state_delay_ + 0.5 * acc_W * state_delay_ * state_delay_;
        const Vec3 v = v_m_ + acc_W * state_delay_;
        if (fresh_) { air_.update(a_spf_, v, R_, om_, x_, dt, ar_); }
        wind_ = air_.wind();
        const Vec3 eul = euler(R_);
        if (!init_) {
            const double W = m_.mass * m_.gravity;
            for (int b = 0; b < NB; ++b) {
                z_.segment<NU>(b * NU) << 2.0 / 3.0 * W, W / 3.0, 0.0, eul(0), eul(1), eul(2);
            }
            init_ = true;
        }
        // ---- the velocity setpoint: position loop in front of the MPC ----
        v_sp0_ = vr_ + g_.k_pos * (pr_ - p);
        s0_ << v, 0.5 * (x_(CHI0) + x_(CHI1)), eul(0), eul(1), eul(2);
        // ---- NMPC: Gauss-Newton single shooting with box constraints ----
        VecZ lo, hi, sc;
        const double Tmax = m_.rotors[0].k * m_.rotors[0].w_max * m_.rotors[0].w_max;
        for (int b = 0; b < NB; ++b) {
            const int k = b * NU;
            lo(k) = 0.0; hi(k) = 2.0 * Tmax; sc(k) = Tmax;
            lo(k + 1) = 0.0; hi(k + 1) = Tmax; sc(k + 1) = 0.5 * Tmax;
            lo(k + 2) = -M_PI / 4.0; hi(k + 2) = M_PI / 4.0; sc(k + 2) = M_PI / 4.0;
            lo(k + 3) = -M_PI / 3.0; hi(k + 3) = M_PI / 3.0; sc(k + 3) = 0.5;
            lo(k + 4) = -M_PI / 3.0; hi(k + 4) = M_PI / 3.0; sc(k + 4) = 0.5;
            lo(k + 5) = psir_ - M_PI / 2.0; hi(k + 5) = psir_ + M_PI / 2.0; sc(k + 5) = 0.5;
            z_(k + 5) = psir_ + wrap(z_(k + 5) - psir_);   // keep the yaw setpoint on the reference's branch
        }
        z_ = z_.cwiseMax(lo).cwiseMin(hi);
        VecR r = rollout(z_);
        double c = r.squaredNorm();
        for (int it = 0; it < g_.iterations; ++it) {
            Eigen::Matrix<double, Eigen::Dynamic, NZ> A(NR, NZ);
            for (int j = 0; j < NZ; ++j) {
                VecZ zp = z_; const double h = 1e-4 * sc(j); zp(j) += h;
                A.col(j) = (rollout(zp) - r) / h * sc(j);
            }
            VecZ dlo, dhi;
            for (int j = 0; j < NZ; ++j) {
                dlo(j) = std::max((lo(j) - z_(j)) / sc(j), -0.5); dhi(j) = std::min((hi(j) - z_(j)) / sc(j), 0.5);
            }
            const Eigen::VectorXd bvec = -r;
            VecZ d = solveBoxLS<NZ>(A, bvec, dlo, dhi, 1e-6);
            bool ok = false;
            for (int ls = 0; ls < 5; ++ls) {
                const VecZ zn = (z_ + d.cwiseProduct(sc)).cwiseMax(lo).cwiseMin(hi);
                const VecR rn = rollout(zn);
                if (rn.squaredNorm() < c) { z_ = zn; r = rn; c = rn.squaredNorm(); ok = true; break; }
                d *= 0.5;
            }
            if (!ok) { break; }
        }
        // the first step's force and tilt, the first block's attitude setpoint
        const double Tf = z_(0), Tt = z_(1), chid = z_(2);
        const Vec3 att_sp(z_(3), z_(4), z_(5));
        const double chi_c = std::clamp(s0_(3) + chid * dt, m_.tilt_min, m_.tilt_max);
        const Vec3 F_b = forceBody(s0_, Tf, Tt);   // body force of the first step (rotors and aerodynamics)

        // ---- inner loop (their Eqs. 21-22): attitude P -> rate setpoint, rate PD -> torque ----
        const Vec3 e_att(att_sp(0) - eul(0), att_sp(1) - eul(1), wrap(att_sp(2) - eul(2)));
        const Vec3 ed = g_.kp_att.cwiseProduct(e_att);   // Euler-rate setpoint
        const double sf = std::sin(eul(0)), cf = std::cos(eul(0)), st = std::sin(eul(1)), ct = std::cos(eul(1));
        const Vec3 w_sp(ed(0) - st * ed(2), cf * ed(1) + sf * ct * ed(2), -sf * ed(1) + cf * ct * ed(2));
        const Vec3 alpha = g_.kp_rate.cwiseProduct(w_sp - om_) - g_.kd_rate.cwiseProduct(wdot_);

        if (g_.alloc_ours) {   // diagnostic: our allocator realises the same wrench
            if (g_.alloc_pref_tilt) {
                // The MPC plans the tilt (their scheme): our allocator regularises the nacelles toward the MPC's
                // planned common tilt, as our own controller hands it the configuration layer's. Without it the
                // allocator's preference stays at its default (nacelles vertical) and the MPC's tilt plan is lost.
                Act pref = Act::Zero();
                for (int i = 0; i < 3; ++i) { pref(i) = m_.rotors[i].w_min; }
                pref(CHI0) = pref(CHI1) = chi_c;
                alloc_.setPreferred(pref);
            }
            Wrench tgt;
            tgt.F = F_b;
            tgt.M = m_.inertia * alpha + om_.cross(m_.inertia * om_);
            cmd_ = alloc_.step(tgt, R_.transpose() * (v - wind_), om_);
            x_ = alloc_.dynamics().step(x_, cmd_, dt);
            return cmd_;
        }
        // ---- allocation (their Eqs. 24-29): linear and angular accelerations, linearised at the last command ----
        Act u0 = cmd_;
        u0(CHI0) = chi_c + 0.5 * (cmd_(CHI0) - cmd_(CHI1));
        u0(CHI1) = chi_c - 0.5 * (cmd_(CHI0) - cmd_(CHI1));
        const Vec3 v_air_b = R_.transpose() * (v - wind_);
        auto acc = [&](const Act &u) {
            const Wrench w = totalWrench(m_, u, v_air_b, om_);
            Eigen::Matrix<double, 6, 1> y;
            y << w.F / m_.mass, m_.inertia.inverse() * w.M;
            return y;
        };
        Eigen::Matrix<double, 6, 1> y_sp;
        y_sp << F_b / m_.mass, alpha + m_.inertia.inverse() * om_.cross(m_.inertia * om_);
        const Eigen::Matrix<double, 6, 1> y0 = acc(u0);
        constexpr int NA = 8;   // 3 rotor speeds, differential tilt, 4 surfaces
        const int idx[NA] = {W0, W1, W2, -1, AIL_L, AIL_R, ELEV, RUD};
        Eigen::Matrix<double, NA, 1> alo, ahi, asc;
        Eigen::Matrix<double, Eigen::Dynamic, NA> A(6, NA);
        for (int j = 0; j < NA; ++j) {
            Act up = u0;
            double s;
            if (idx[j] >= 0) {
                const int i = idx[j];
                s = (i <= W2) ? 0.5 * (dyn_.hi(i) - dyn_.lo(i)) : m_.surf_max;
                up(i) += 1e-4 * s;
                alo(j) = std::max((dyn_.lo(i) - u0(i)) / s, -g_.alloc_step);
                ahi(j) = std::min((dyn_.hi(i) - u0(i)) / s, g_.alloc_step);
            } else {
                s = 0.2;
                up(CHI0) += 1e-4 * s; up(CHI1) -= 1e-4 * s;
                const double dmax = std::min({dyn_.hi(CHI0) - u0(CHI0), u0(CHI1) - dyn_.lo(CHI1)});
                const double dmin = std::max({dyn_.lo(CHI0) - u0(CHI0), u0(CHI1) - dyn_.hi(CHI1)});
                alo(j) = std::max(dmin / s, -g_.alloc_step); ahi(j) = std::min(dmax / s, g_.alloc_step);
            }
            asc(j) = s;
            A.col(j) = (acc(up) - y0) / 1e-4;
        }
        const Eigen::VectorXd db = y_sp - y0;
        const Eigen::Matrix<double, NA, 1> du = solveBoxLS<NA>(A, db, alo.cwiseMin(0.0), ahi.cwiseMax(0.0), g_.alloc_lambda);
        Act cmd = u0;
        for (int j = 0; j < NA; ++j) {
            if (idx[j] >= 0) { cmd(idx[j]) += du(j) * asc(j); }
            else { cmd(CHI0) += du(j) * asc(j); cmd(CHI1) -= du(j) * asc(j); }
        }
        cmd_ = cmd.cwiseMax(dyn_.lo).cwiseMin(dyn_.hi);
        x_ = dyn_.step(x_, cmd_, dt);
        // warm start: the plan moves one step on (blocks of 5 steps: shift by a fifth of a block, kept simple)
        return cmd_;
    }

    static Vec3 euler(const Mat3 &R) {
        return Vec3(std::atan2(R(2, 1), R(2, 2)), std::asin(std::clamp(-R(2, 0), -1.0, 1.0)), std::atan2(R(1, 0), R(0, 0)));
    }

private:
    static double wrap(double a) { return unified::wrapAngle(a); }
    static Mat3 rot(double ph, double th, double ps) {
        return (Eigen::AngleAxisd(ps, Vec3::UnitZ()) * Eigen::AngleAxisd(th, Vec3::UnitY()) *
                Eigen::AngleAxisd(ph, Vec3::UnitX())).toRotationMatrix();
    }
    // body wrench: front pair (thrust Tf shared, along the common tilt's axis) + tail (fixed, along body z), at their
    // positions with their reaction torques, + the model's aerodynamics with the rotors off and the surfaces where the
    // allocation last put them
    Wrench wrenchBody(const Eigen::Matrix<double, 7, 1> &s, double Tf, double Tt) const {
        const Mat3 R = rot(s(4), s(5), s(6));
        Act u = Act::Zero();
        u(CHI0) = u(CHI1) = s(3);
        for (int i = AIL_L; i <= RUD; ++i) { u(i) = cmd_(i); }
        Wrench w = totalWrench(m_, u, R.transpose() * (s.head<3>() - wind_), Vec3::Zero());
        for (int i = 0; i < 3; ++i) {
            const Rotor &ro = m_.rotors[i];
            const double tilt = (ro.tilt >= 0) ? s(3) : 0.0;
            const double T = (i < 2) ? 0.5 * Tf : Tt;
            const Vec3 ax = rotorAxis(tilt), f = T * ax;
            w.F += f;
            w.M += rotorPosition(ro, tilt).cross(f) - ro.spin * ro.km * T * ax;
        }
        return w;
    }
    Vec3 forceBody(const Eigen::Matrix<double, 7, 1> &s, double Tf, double Tt) const { return wrenchBody(s, Tf, Tt).F; }
    VecR rollout(const VecZ &z) const {
        VecR r = VecR::Zero();
        Eigen::Matrix<double, 7, 1> s = s0_;
        const double h = 0.01;
        const double c_ps = std::cos(psir_), s_ps = std::sin(psir_);
        const Vec3 sq_v = g_.q_v.cwiseSqrt(), sq_a = g_.q_att.cwiseSqrt(), sq_r = g_.r_sp.cwiseSqrt();
        const double sq_rate = std::sqrt(g_.q_rate);
        int k = 0;
        for (int n = 0; n < NS; ++n) {
            const int b = n / (NS / NB);
            const double Tf = z(b * NU), Tt = z(b * NU + 1), chid = z(b * NU + 2);
            const Vec3 sp(z(b * NU + 3), z(b * NU + 4), z(b * NU + 5));
            const Mat3 R = rot(s(4), s(5), s(6));
            const Wrench wb = wrenchBody(s, Tf, Tt);
            const Vec3 a = R * wb.F / m_.mass - m_.gravity * Vec3::UnitZ();
            const Vec3 rates((sp(0) - s(4)) / g_.tau_att, (sp(1) - s(5)) / g_.tau_att, wrap(sp(2) - s(6)) / g_.tau_yaw);
            s.head<3>() += a * h;
            s(3) = std::clamp(s(3) + chid * h, m_.tilt_min, m_.tilt_max);
            s.tail<3>() += rates * h;
            const Vec3 e = s.head<3>() - (v_sp0_ + ar_ * (n + 1) * h);
            const Vec3 eh(c_ps * e.x() + s_ps * e.y(), -s_ps * e.x() + c_ps * e.y(), e.z());   // along, cross, up
            r.segment<3>(k) = sq_v.cwiseProduct(eh); k += 3;
            r.segment<3>(k) = sq_a.cwiseProduct(Vec3(s(4), s(5), wrap(s(6) - psir_))); k += 3;
            r.segment<3>(k) = sq_rate * rates; k += 3;
            r(k++) = std::sqrt(g_.q_m) * wb.M.y();
            const double Va = (s.head<3>() - wind_).norm();
            r(k++) = std::sqrt(g_.w_soft) * std::max(0.0, s(3)) * std::max(0.0, 1.0 - Va / std::max(g_.v_soft, 0.1));
        }
        for (int b = 0; b < NB; ++b) {
            const double sr = std::sqrt(g_.r_thrust);
            r(k++) = sr * z(b * NU); r(k++) = sr * z(b * NU + 1);
            r(k++) = std::sqrt(g_.r_tilt_rate) * z(b * NU + 2);
            r(k++) = sq_r(0) * z(b * NU + 3); r(k++) = sq_r(1) * z(b * NU + 4); r(k++) = sq_r(2) * wrap(z(b * NU + 5) - psir_);
        }
        const Vec3 e = s.head<3>() - (v_sp0_ + ar_ * NS * h);
        r.segment<3>(k) = sq_v.cwiseProduct(Vec3(c_ps * e.x() + s_ps * e.y(), -s_ps * e.x() + c_ps * e.y(), e.z()));
        return r;
    }

    VehicleModel m_;
    ActuatorDynamics dyn_;
    MpcGains g_;
    double dt_ = 0.01;
    AirDataEstimator air_;
    WrenchAllocator alloc_;
    Act x_ = Act::Zero(), cmd_ = Act::Zero();
    VecZ z_ = VecZ::Zero();
    Eigen::Matrix<double, 7, 1> s0_ = Eigen::Matrix<double, 7, 1>::Zero();
    Vec3 v_sp0_ = Vec3::Zero(), wind_ = Vec3::Zero();
    bool init_ = false, fresh_ = false;
    double state_delay_ = 0.0;
    Vec3 p_m_ = Vec3::Zero(), v_m_ = Vec3::Zero(), om_ = Vec3::Zero(), a_spf_ = Vec3(0, 0, 9.81), wdot_ = Vec3::Zero();
    Mat3 R_ = Mat3::Identity();
    Vec3 pr_ = Vec3::Zero(), vr_ = Vec3::Zero(), ar_ = Vec3::Zero();
    double psir_ = 0.0;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_MPC_BASELINE_H
