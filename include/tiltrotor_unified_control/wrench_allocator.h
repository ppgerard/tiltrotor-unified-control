#ifndef TILTROTOR_UNIFIED_CONTROL_WRENCH_ALLOCATOR_H
#define TILTROTOR_UNIFIED_CONTROL_WRENCH_ALLOCATOR_H

// Allocation of a desired TOTAL body wrench (propulsion + aerodynamics) over all
// nine actuators of the T2, with every actuator's dynamics inverted (ANDI).
//
//   - The wrench model is vehicle_model.h's totalWrench(): rotor thrust with
//     the inflow law, nacelle tilt geometry, reaction torques, surfaces with
//     their deflections and the rotor wakes. So the same solve uses the tail
//     rotor in hover and the elevator in cruise, the nacelles as yaw actuators
//     in hover and as roll actuators at 90 deg, without being told which.
//   - Linearised every cycle at the MODELLED actuator state x (not the
//     command), where the incremental problem is linear: J dx = closure * err.
//   - dx is bounded by what each actuator can actually move in one cycle
//     (position limits through its lag, and its slew rate), and the command is
//     x + dx / alpha_i, alpha_i = 1 - exp(-dt/tau_i): the actuator's own lag
//     inverted, so the fast and the slow actuators close on the wrench at ONE
//     rate (closure_tau) instead of the fast ones fighting the slow ones.
//
// ROS-free, header-only.

#include <algorithm>
#include <cmath>
#include <deque>

#include <eigen3/Eigen/Eigen>

#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/vehicle_model.h"

namespace unified {

using Vec6 = Eigen::Matrix<double, 6, 1>;

// First-order lag (direction-dependent time constant) plus slew limit, per
// actuator. Rotors spin down slower than they spin up.
struct ActuatorDynamics {
    Act tau_up, tau_down, rate_max, lo, hi;
    // servo_tau: the tilt servo's time constant (plant v2+ 30 ms; the thesis plant's
    // joint is a stiff relay that reaches its command within a cycle).
    static ActuatorDynamics t2(const VehicleModel &m, double servo_tau = 0.030) {
        ActuatorDynamics d;
        for (int i = 0; i < 3; ++i) {
            d.tau_up(i) = 0.036; d.tau_down(i) = 0.072; d.rate_max(i) = 1e9;
            d.lo(i) = m.rotors[i].w_min; d.hi(i) = m.rotors[i].w_max;
        }
        for (int i = CHI0; i <= CHI1; ++i) {
            d.tau_up(i) = d.tau_down(i) = servo_tau;
            d.rate_max(i) = 600.0 * M_PI / 180.0;   // the real servo
            d.lo(i) = m.tilt_min; d.hi(i) = m.tilt_max;
        }
        for (int i = AIL_L; i <= RUD; ++i) {
            d.tau_up(i) = d.tau_down(i) = 0.040;
            d.rate_max(i) = 600.0 * M_PI / 180.0;
            d.lo(i) = -m.surf_max; d.hi(i) = m.surf_max;
        }
        return d;
    }
    // One step of the actuator response to command c from state x.
    Act step(const Act &x, const Act &c, double dt) const {
        Act out = x;
        for (int i = 0; i < kNumAct; ++i) {
            const double tau = (c(i) >= x(i)) ? tau_up(i) : tau_down(i);
            double dx = (1.0 - std::exp(-dt / tau)) * (c(i) - x(i));
            const double r = rate_max(i) * dt;
            dx = std::clamp(dx, -r, r);
            out(i) = std::clamp(x(i) + dx, lo(i), hi(i));
        }
        return out;
    }
};

struct AllocatorWeights {
    // Wrench rows: Fx Fy Fz Mx My Mz. PRIORITY, not balance: the moments
    // (attitude) come first and the forces get what is left -- 0.01 N m of
    // moment error costs what 1 N of force error does. A force the actuators
    // cannot make at the current attitude (more wing lift than wanted, which
    // with coupled ailerons nothing fast can remove) must stay a force error;
    // with yaw weighted below the forces the solve paid for it in yaw
    // (rudder to 28 deg, front rotors 965/346 rad/s) and the heading went.
    // The body cannot make side force except through the rudder and the
    // fuselage, so Fy is nearly free.
    Vec6 wrench = (Vec6() << 0.5, 0.1, 1.0, 100.0, 100.0, 100.0).finished();
    // Regularisation of each actuator toward a preferred value (slowly).
    // Rotors: none (their speeds follow the wrench). Tilts: toward the
    // propulsive direction (set each cycle). Surfaces: toward centre.
    // Every actuator has a cost: an actuator with none (the front rotors
    // had 0) takes every change in the demand, and the null space then
    // drifts with the history -- measured as 330/850 rad/s of differential
    // thrust holding a 15 m/s turn while the ailerons sat at 1 deg.
    Act reg = (Act() << 1e-3, 1e-3, 1e-3, 0.05, 0.05, 1e-3, 1e-3, 1e-3, 1e-3).finished();
    // Differential tilt and differential front thrust toward zero (the pairs
    // otherwise drift apart freely in directions the wrench does not see;
    // per unit of roll moment an aileron at 15 m/s is ~8x a thrust split).
    double diff_tilt = 0.05;
    double diff_thrust = 0.05;
    // Keep each rotor in its propulsive regime: advance ratio below this
    // fraction of the zero-thrust J0. Past J0 the thrust AND its gradient
    // are zero, and the solve loses that actuator for good.
    double j_frac_max = 0.9;
    // The real T2 drives both ailerons from ONE output (factory ArduPilot
    // SERVO1_FUNCTION 4, PX4 CA_SV_CS_COUNT 3 on the vehicle): they can only
    // deflect antisymmetrically, never as flaps. AIL_R = -AIL_L exactly.
    bool coupled_ailerons = true;
    // Penalty on each actuator's MOVE from last cycle's solution (scaled
    // units). Without it the solution's null-space directions are set by a
    // negligible regularisation, and an ineffective actuator (a surface at
    // low dynamic pressure) jumps to wherever the new solution lands --
    // torque noise times 1/q. With it, increments go to the actuators that
    // are effective NOW, which is the WLS incremental allocation of INDI.
    Act move = (Act() << 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0).finished();
    // Exploration switches (defaults = shipped).
    bool invert_dynamics = true;   // false: command the solution directly; each actuator follows at its own lag
    double fz_sat = 1.0;           // [N] an Fz residual beyond this counts as saturation
    int iterations = 3;            // Gauss-Newton iterations per cycle
};

class WrenchAllocator {
public:
    void configure(const VehicleModel &model, const ActuatorDynamics &dyn, double dt,
                   double closure_tau) {
        model_ = model;
        dyn_ = dyn;
        phys_ = dyn;
        jam_mask_ = 0;
        dt_ = dt;
        closure_ = 1.0 - std::exp(-dt / std::max(closure_tau, 1e-3));
        for (int i = 0; i < kNumAct; ++i) {
            alpha_up_(i) = 1.0 - std::exp(-dt / dyn.tau_up(i));
            alpha_down_(i) = 1.0 - std::exp(-dt / dyn.tau_down(i));
        }
        // Variable scaling for the solve: ~100 rad/s per rotor unit, 0.1 rad
        // per angle unit, so the Jacobian's columns are commensurate.
        scale_.setConstant(0.1);
        scale_.head<3>().setConstant(100.0);
        pref_ = Act::Zero();
        for (int i = 0; i < 3; ++i) { pref_(i) = model.rotors[i].w_min; }
    }
    void setWeights(const AllocatorWeights &w) { weights_ = w; }
    // Fault reconfiguration (no reset): a new model (e.g. a weakened rotor), and an
    // actuator frozen at v -- its limits collapse onto v and every modelled copy of
    // its state (current, desired, as seen through the transport delay) takes v.
    void setModel(const VehicleModel &m) { model_ = m; }
    const ActuatorDynamics &dynamics() const { return dyn_; }
    void freezeActuator(int i, double v) {
        dyn_.lo(i) = dyn_.hi(i) = v;
        x_(i) = v; cmd_(i) = v; x_des_(i) = v; x_seen_(i) = v;
        for (auto &c : cmd_hist_) { c(i) = v; }
        for (auto &s : seen_hist_) { s(i) = v; }
    }
    // An actuator whose COMMAND is stuck at c, its position now p: the planning view (dynamics()) sees it at c, as for
    // a frozen actuator, while the modelled state goes on from p to c through the actuator's own dynamics (a
    // runaway to c takes the servo's travel time; a seized servo is p = c).
    void jamActuator(int i, double c, double p) {
        dyn_.lo(i) = dyn_.hi(i) = c;
        jam_mask_ |= (1u << i); jam_cmd_(i) = c;
        x_(i) = p; cmd_(i) = c; x_des_(i) = p; x_seen_(i) = p;
        for (auto &h : cmd_hist_) { h(i) = c; }
        for (auto &h : seen_hist_) { h(i) = p; }
    }
    void setPreferred(const Act &pref) { pref_ = pref; }
    void reset(const Act &x0) { x_ = x0; cmd_ = x0; x_des_ = x0; x_seen_ = x0; cmd_hist_.clear(); seen_hist_.clear(); }
    // Transport delay between the command and the actuators [s] (DDS link + autopilot output path).
    // The dynamics inversion plans on the undelayed state (where the actuators WILL be); the
    // observers must compare the measured acceleration against where they ARE, which is the state
    // propagated from the command `act_delay` ago. 0 = one state (bit-exact the undelayed model).
    void setActuatorDelay(double d) { act_delay_ = std::max(d, 0.0); }

    // One allocation step toward the total body wrench `target` at body air
    // velocity v_air_b and rate omega_b. Returns the actuator COMMAND; the
    // modelled state advances to where that command takes the actuators.
    //
    // Two stages. (1) WHERE the actuators should be: the weighted nonlinear
    // least-squares allocation of the wrench (with the regularisation),
    // solved by box-constrained Gauss-Newton with a backtracking line search
    // on the TRUE cost, warm-started from last cycle's solution -- a descent
    // method, so an infeasible demand settles at the best compromise instead
    // of wandering. (2) HOW FAST: each actuator covers the same fraction of
    // the way per cycle (closure), its own lag inverted, so the slow and the
    // fast actuators reach the solution together (ANDI).
    const Act &step(const Wrench &target, const Vec3 &v_air_b, const Vec3 &omega_b) {
        last_target_ = target; last_vair_ = v_air_b; last_omega_ = omega_b; last_xdes_in_ = x_des_;
        model_wrench_ = totalWrench(model_, x_, v_air_b, omega_b);
        const Vec6 tgt = target.vec();
        x_des_ = x_des_.cwiseMax(dyn_.lo).cwiseMin(dyn_.hi);
        const bool cpl = weights_.coupled_ailerons;
        if (cpl) { x_des_(AIL_R) = -x_des_(AIL_L); }
        x_prev_ = x_des_;
        // Rotor lower bounds this cycle: no windmilling (axial inflow at the
        // tilt of the warm start; the tilts move little within a cycle).
        lo_eff_ = dyn_.lo;
        {
            const RotorStates rs = rotorStates(model_, x_des_, v_air_b, omega_b);
            for (int i = 0; i < 3; ++i) {
                const Rotor &r = model_.rotors[i];
                const double v_ax = (v_air_b + omega_b.cross(rs[i].pos)).dot(rs[i].axis);
                if (v_ax > 0.0) {
                    const double w_j = 2.0 * M_PI * v_ax / (weights_.j_frac_max * r.j0 * r.diameter);
                    lo_eff_(i) = std::min(std::max(dyn_.lo(i), w_j), dyn_.hi(i));
                }
            }
            x_des_.head<3>() = x_des_.head<3>().cwiseMax(lo_eff_.head<3>());
        }
        // Solve bounds: the planning limits, except that an actuator with a stuck command can only be where its
        // dynamics take it this cycle.
        hi_eff_ = dyn_.hi;
        if (jam_mask_) {
            const Act pred = phys_.step(x_, jam_cmd_, dt_);
            for (int i = 0; i < kNumAct; ++i) {
                if (jam_mask_ & (1u << i)) { lo_eff_(i) = hi_eff_(i) = x_des_(i) = pred(i); }
            }
        }
        double cost = costAt(x_des_, tgt, v_air_b, omega_b);
        for (int it = 0; it < weights_.iterations; ++it) {
            const Vec6 w0 = totalWrench(model_, x_des_, v_air_b, omega_b).vec();
            Eigen::Matrix<double, 6, kNumAct> J;
            for (int j = 0; j < kNumAct; ++j) {
                Act xp = x_des_;
                const double h = 1e-3 * scale_(j);
                xp(j) += h;
                J.col(j) = (totalWrench(model_, xp, v_air_b, omega_b).vec() - w0) / h * scale_(j);
            }
            if (cpl) {   // one variable: AIL_L moves, AIL_R mirrors it
                J.col(AIL_L) -= J.col(AIL_R);
                J.col(AIL_R).setZero();
            }
            const int rows = 6 + kNumAct + 2 + kNumAct;
            Eigen::Matrix<double, Eigen::Dynamic, kNumAct> A(rows, kNumAct);
            Eigen::VectorXd b(rows);
            A.setZero();
            for (int r = 0; r < 6; ++r) {
                A.row(r) = weights_.wrench(r) * J.row(r);
                b(r) = weights_.wrench(r) * (tgt(r) - w0(r));
            }
            for (int i = 0; i < kNumAct; ++i) {
                const double w = std::sqrt(weights_.reg(i));
                A(6 + i, i) = w;
                b(6 + i) = w * (pref_(i) - x_des_(i)) / scale_(i);
            }
            A(6 + kNumAct, CHI0) = weights_.diff_tilt;
            A(6 + kNumAct, CHI1) = -weights_.diff_tilt;
            b(6 + kNumAct) = -weights_.diff_tilt * (x_des_(CHI0) - x_des_(CHI1)) / scale_(CHI0);
            A(7 + kNumAct, W0) = weights_.diff_thrust;
            A(7 + kNumAct, W1) = -weights_.diff_thrust;
            b(7 + kNumAct) = -weights_.diff_thrust * (x_des_(W0) - x_des_(W1)) / scale_(W0);
            for (int i = 0; i < kNumAct; ++i) {
                const double w = std::sqrt(weights_.move(i));
                A(8 + kNumAct + i, i) = w;
                b(8 + kNumAct + i) = w * (x_prev_(i) - x_des_(i)) / scale_(i);
            }
            Act lo, hi;
            for (int i = 0; i < kNumAct; ++i) {
                lo(i) = (lo_eff_(i) - x_des_(i)) / scale_(i);
                hi(i) = (hi_eff_(i) - x_des_(i)) / scale_(i);
                // trust region: no single iteration moves far from where the
                // linearisation holds
                lo(i) = std::max(lo(i), -kTrust);
                hi(i) = std::min(hi(i), kTrust);
            }
            if (cpl) {
                A.row(6 + AIL_R).setZero(); b(6 + AIL_R) = 0.0;   // its reg is AIL_L's
                A.row(8 + kNumAct + AIL_R).setZero(); b(8 + kNumAct + AIL_R) = 0.0;
                lo(AIL_R) = hi(AIL_R) = 0.0;
            }
            Act dxs = solveBoxLS<kNumAct>(A, b, lo, hi, 1e-6);
            if (cpl) { dxs(AIL_R) = -dxs(AIL_L); }
            double step = 1.0;
            bool improved = false;
            for (int ls = 0; ls < 5; ++ls) {
                Act xn = x_des_ + step * dxs.cwiseProduct(scale_);
                xn = xn.cwiseMax(lo_eff_).cwiseMin(hi_eff_);
                const double cn = costAt(xn, tgt, v_air_b, omega_b);
                if (cn < cost) { x_des_ = xn; cost = cn; improved = true; break; }
                step *= 0.5;
            }
            if (!improved) { break; }
        }
        cost_ = cost;

        // Dynamics inversion toward x_des: the same fraction for every
        // actuator, bounded by what each can reach this cycle.
        saturated_ = false;
        sat_mask_ = 0;
        if (!weights_.invert_dynamics) {
            // Plain allocation: the solution is the command; each actuator gets
            // there through its own lag. Saturation from the residual only.
            cmd_ = x_des_.cwiseMax(dyn_.lo).cwiseMin(dyn_.hi);
            if (cpl) { cmd_(AIL_R) = -cmd_(AIL_L); }
        }
        for (int i = 0; i < kNumAct && weights_.invert_dynamics; ++i) {
            double dx = closure_ * (x_des_(i) - x_(i));
            const double r = dyn_.rate_max(i) * dt_;
            const double up = std::min(alpha_up_(i) * (dyn_.hi(i) - x_(i)), r);
            const double dn = std::max(alpha_down_(i) * (dyn_.lo(i) - x_(i)), -r);
            // A reach limit is saturation only when it withholds a material
            // part of the move: an actuator parked on its bound (the tail
            // rotor in cruise) is clamped by a sliver every cycle -- the
            // closure (40 ms) outruns its spin-down (72 ms) on the last
            // fraction of a rad/s -- and counting that froze the outer
            // loop's integral for half of every cruise.
            const double want = dx;
            if (dx > up) { dx = up; }
            if (dx < dn) { dx = dn; }
            if (std::abs(want - dx) > kReachTol * scale_(i)) { saturated_ = true; sat_mask_ |= (1 << i); }
            const double a = (dx >= 0.0) ? alpha_up_(i) : alpha_down_(i);
            cmd_(i) = std::clamp(x_(i) + dx / a, dyn_.lo(i), dyn_.hi(i));
        }
        if (cpl && weights_.invert_dynamics) { cmd_(AIL_R) = -cmd_(AIL_L); }
        for (int i = 0; i < kNumAct; ++i) { if (jam_mask_ & (1u << i)) { cmd_(i) = jam_cmd_(i); } }
        // A wrench the solution cannot reach is saturation too (anti-windup).
        const Vec6 res = tgt - totalWrench(model_, x_des_, v_air_b, omega_b).vec();
        if (std::abs(res(2)) > weights_.fz_sat) { saturated_ = true; sat_mask_ |= (1 << 10); }
        if (res.segment<3>(3).cwiseAbs().maxCoeff() > 0.15) { saturated_ = true; sat_mask_ |= (1 << 11); }
        residual_ = res;
        x_ = phys_.step(x_, cmd_, dt_);   // physical limits: a stuck command's actuator travels
        if (act_delay_ > 0.0) {
            cmd_hist_.push_back(cmd_);
            const size_t nd = static_cast<size_t>(std::lround(act_delay_ / dt_)) + 1;
            while (cmd_hist_.size() > nd) { cmd_hist_.pop_front(); }
            x_seen_ = phys_.step(x_seen_, cmd_hist_.front(), dt_);
        } else {
            x_seen_ = x_;
        }
        seen_hist_.push_back(x_seen_);
        while (seen_hist_.size() > kSeenHist) { seen_hist_.pop_front(); }
        return cmd_;
    }

    // Study switch (planner run beside the controller that flies): the actuators are another allocation's.
    void overrideState(const Act &x_seen, const Act &cmd) {
        x_seen_ = x_seen;
        cmd_ = cmd;
        x_ = act_delay_ > 0.0 ? phys_.step(x_seen, cmd, dt_) : x_seen;
        if (!cmd_hist_.empty()) { cmd_hist_.back() = cmd; }
        if (!seen_hist_.empty()) { seen_hist_.back() = x_seen; }
    }
    const Act &state() const { return x_; }
    // The actuator state the plant has NOW (state() delayed by the transport delay).
    // With an extra delay set (a measurement older than its nominal age), the state the plant had that much
    // earlier: the observers must compare a measurement with the actuators of ITS sample time.
    const Act &stateSeen() const {
        if (extra_cycles_ == 0 || seen_hist_.empty()) { return x_seen_; }
        const size_t k = std::min(static_cast<size_t>(extra_cycles_), seen_hist_.size() - 1);
        return seen_hist_[seen_hist_.size() - 1 - k];
    }
    // Extra delay of the measurements beyond the nominal one [s], rounded to cycles, at most 150 ms. 0 = off.
    void setSeenExtraDelay(double extra) {
        extra_cycles_ = static_cast<int>(std::clamp<long>(std::lround(std::max(extra, 0.0) / dt_), 0,
                                                          static_cast<long>(kSeenHist) - 1));
    }
    const Act &command() const { return cmd_; }
    const Act &solution() const { return x_des_; }
    const Wrench &modelWrench() const { return model_wrench_; }
    const Vec6 &residual() const { return residual_; }
    // Inputs of the last step (replay/debug).
    const Wrench &lastTarget() const { return last_target_; }
    const Vec3 &lastAir() const { return last_vair_; }
    const Vec3 &lastOmega() const { return last_omega_; }
    const Act &lastWarmStart() const { return last_xdes_in_; }
    const AllocatorWeights &weights() const { return weights_; }
    // Cost of a candidate solution for the last step's inputs (replay/debug).
    double evalCost(const Act &x) const { return costAt(x, last_target_.vec(), last_vair_, last_omega_); }
    bool saturated() const { return saturated_; }
    int saturationMask() const { return sat_mask_; }   // bit i: actuator i hit its reach; 10: Fz; 11: moments
    double cost() const { return cost_; }

private:
    static constexpr double kTrust = 3.0;   // scaled units per iteration
    static constexpr double kReachTol = 0.05;   // scaled units: 5 rad/s of rotor, 0.3 deg of angle

    double costAt(const Act &x, const Vec6 &tgt, const Vec3 &v_air_b, const Vec3 &omega_b) const {
        const Vec6 e = tgt - totalWrench(model_, x, v_air_b, omega_b).vec();
        double c = 0.0;
        for (int r = 0; r < 6; ++r) { c += std::pow(weights_.wrench(r) * e(r), 2); }
        for (int i = 0; i < kNumAct; ++i) { c += weights_.reg(i) * std::pow((x(i) - pref_(i)) / scale_(i), 2); }
        c += std::pow(weights_.diff_tilt * (x(CHI0) - x(CHI1)) / scale_(CHI0), 2);
        c += std::pow(weights_.diff_thrust * (x(W0) - x(W1)) / scale_(W0), 2);
        for (int i = 0; i < kNumAct; ++i) { c += weights_.move(i) * std::pow((x(i) - x_prev_(i)) / scale_(i), 2); }
        return c;
    }

    VehicleModel model_;
    ActuatorDynamics dyn_;
    AllocatorWeights weights_;
    double dt_ = 0.01;
    double closure_ = 0.25;
    Act alpha_up_ = Act::Constant(0.2), alpha_down_ = Act::Constant(0.2);
    Act scale_ = Act::Ones();
    Act pref_ = Act::Zero();
    Act x_ = Act::Zero();
    Act x_seen_ = Act::Zero();
    ActuatorDynamics phys_;          // physical limits (dyn_ is the planning view, collapsed for jams)
    unsigned jam_mask_ = 0;
    Act jam_cmd_ = Act::Zero(), hi_eff_ = Act::Zero();
    std::deque<Act> cmd_hist_;
    static constexpr size_t kSeenHist = 16;
    std::deque<Act> seen_hist_;
    int extra_cycles_ = 0;
    double act_delay_ = 0.0;
    Act cmd_ = Act::Zero();
    Act x_des_ = Act::Zero();
    Act x_prev_ = Act::Zero();
    Act lo_eff_ = Act::Zero();
    Vec6 residual_ = Vec6::Zero();
    Wrench model_wrench_;
    Wrench last_target_;
    Vec3 last_vair_ = Vec3::Zero(), last_omega_ = Vec3::Zero();
    Act last_xdes_in_ = Act::Zero();
    bool saturated_ = false;
    int sat_mask_ = 0;
    double cost_ = 0.0;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_WRENCH_ALLOCATOR_H
