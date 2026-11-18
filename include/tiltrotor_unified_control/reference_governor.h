#ifndef TILTROTOR_UNIFIED_CONTROL_REFERENCE_GOVERNOR_H
#define TILTROTOR_UNIFIED_CONTROL_REFERENCE_GOVERNOR_H

// Reference governor: time-scaling of a planned trajectory so that a demand the
// airframe cannot meet becomes LAG along the path instead of a departure from it.
//
// The planned trajectory r(tau) is flown at a variable rate tau_dot = kappa:
//
//     p_r = r(tau),   v_r = kappa r'(tau),   a_r = kappa^2 r''(tau) + kappa_dot r'(tau)
//
// kappa targets two limits, the smaller wins:
//   - along-track error: behind the reference by more than a deadband, the
//     reference slows; ahead of it (a deceleration the airframe cannot brake),
//     it speeds up. This is the virtual-target coupling of path following.
//   - airspeed: the along-track airspeed the scaled reference asks for, with the
//     estimated wind, stays below v_air_max (beyond the level-flight maximum the
//     reference is infeasible whatever the controller does).
// and a FEASIBILITY term acts on the path rate directly: the configuration
// reports the part of its planned propulsive force outside the (tightened)
// envelope the fast actuators can make; its along-track component a_t is
// acceleration the airframe cannot produce, and the along-track acceleration of
// the scaled reference is kappa^2 s'(tau) + kappa_dot s(tau), so removing a_t
// takes kappa_dot -= a_t / s. Braking beyond the tilt stop advances the
// reference (no overshoot to catch up), thrust beyond the limit slows it. A
// leaky integral c of a_t (time constant feas_tau, leak feas_leak) carries it,
// so the correction holds while the plan sits on the envelope's edge.
// kappa follows its target through a critically damped second-order filter, so
// kappa_dot is continuous and the acceleration feedforward has no steps.
//
// Disabled (the default), r(t) is returned unchanged. ROS-free, header-only.

#include <algorithm>
#include <cmath>

#include <eigen3/Eigen/Eigen>

#include "tiltrotor_unified_control/trajectory.h"

namespace unified {

struct GovernorConfig {
    bool enable = false;
    double deadband = 0.5;     // along-track error left alone [m]
    double span = 2.0;         // error beyond the deadband at which kappa moves by 1 [m]
    double kappa_min = 0.3;
    double kappa_max = 1.5;
    double v_air_max = 0.0;    // along-track airspeed cap [m/s]; 0: off
    double v_min_dir = 1.0;    // below this planned speed there is no along-track direction [m/s]
    double omega = 1.0;        // kappa filter bandwidth [rad/s]
    double kappa_dot_max = 0.3;   // [1/s]
    double feas_tau = 0.0;     // feasibility integral time constant [s]; 0: off
    double feas_leak = 3.0;    // ... its leak [s]
    double feas_c_max = 4.0;   // bound on the removed along-track acceleration [m/s^2]
};

class ReferenceGovernor {
public:
    void configure(const GovernorConfig &c) { cfg_ = c; reset(); }
    void reset() { tau_ = 0.0; kappa_ = 1.0; kappa_dot_ = 0.0; c_ = 0.0; a_inf_.setZero(); }
    // The plan's infeasible propulsive force divided by the mass, world [m/s^2].
    void setInfeasibleAccel(const Eigen::Vector3d &a) { a_inf_ = a; }
    double feasibilityCorrection() const { return c_; }
    const GovernorConfig &config() const { return cfg_; }
    double tau() const { return tau_; }
    double kappa() const { return kappa_; }

    // One step: advance the trajectory clock and return the scaled reference at
    // the NEW clock. p: vehicle position (world), wind: estimated wind (world).
    RefPoint step(const EnvelopeTrajectory &traj, double t, double dt, const Eigen::Vector3d &p,
                  const Eigen::Vector3d &wind) {
        if (!cfg_.enable) { tau_ = t; return traj.at(t); }
        const RefPoint r0 = traj.at(tau_);
        double target = 1.0;
        const double speed = r0.v.norm();
        double kd_feas = 0.0;
        if (cfg_.feas_tau > 0.0) {
            const double at = (speed > cfg_.v_min_dir) ? a_inf_.dot(r0.v / speed) : 0.0;
            c_ += dt * (at / cfg_.feas_tau - c_ / cfg_.feas_leak);
            c_ = std::clamp(c_, -cfg_.feas_c_max, cfg_.feas_c_max);
            if (speed > cfg_.v_min_dir) { kd_feas = -c_ / speed; }
        }
        if (speed > cfg_.v_min_dir) {
            const Eigen::Vector3d u = r0.v / speed;
            const double e = (p - r0.p).dot(u);   // > 0: ahead of the reference
            double k = 1.0;
            if (std::abs(e) > cfg_.deadband) {
                k = 1.0 + (e - std::copysign(cfg_.deadband, e)) / cfg_.span;
            }
            target = k;
            if (cfg_.v_air_max > 0.0) {
                // along-track airspeed = kappa * speed - wind . u
                const double k_air = (cfg_.v_air_max + wind.dot(u)) / speed;
                target = std::min(target, k_air);
            }
        }
        target = std::clamp(target, cfg_.kappa_min, cfg_.kappa_max);
        const double w = cfg_.omega;
        const double kdd = w * w * (target - kappa_) - 2.0 * w * kappa_dot_;
        kappa_dot_ = std::clamp(kappa_dot_ + kdd * dt, -cfg_.kappa_dot_max, cfg_.kappa_dot_max);
        double kd = kappa_dot_ + kd_feas;
        kappa_ += kd * dt;
        if (kappa_ <= cfg_.kappa_min || kappa_ >= cfg_.kappa_max) {   // at a bound: no rate into it
            kappa_ = std::clamp(kappa_, cfg_.kappa_min, cfg_.kappa_max);
            kappa_dot_ = 0.0;
            kd = 0.0;
        }
        tau_ = std::min(tau_ + kappa_ * dt, traj.duration());
        RefPoint r = traj.at(tau_);
        r.a = kappa_ * kappa_ * r.a + kd * r.v;
        r.v = kappa_ * r.v;
        r.speed *= kappa_;
        return r;
    }

private:
    GovernorConfig cfg_;
    double tau_ = 0.0, kappa_ = 1.0, kappa_dot_ = 0.0, c_ = 0.0;
    Eigen::Vector3d a_inf_ = Eigen::Vector3d::Zero();
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_REFERENCE_GOVERNOR_H
