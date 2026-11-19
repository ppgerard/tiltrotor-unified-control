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
// Envelope protection: with an airspeed floor set (after a fault, from the
// survivable band), a reference that asks for less airspeed than the floor for
// half a second -- a deceleration to hover the aircraft can no longer fly -- is
// REPLACED: straight, level flight along the current track at the floor plus a
// margin, entered from the aircraft's own position and velocity. It latches;
// what to fly next (a loiter, a landing) is mission management's decision.
//
// Underspeed (energy) protection: with an airspeed floor set, an aircraft below
// it is given height to trade for speed. The reference altitude yields (sinks)
// in proportion to the airspeed deficit, up to a sink rate and a height budget,
// and climbs back slowly once the airspeed is restored -- the airspeed-over-
// altitude priority of TECS's underspeed protection. Holding altitude instead,
// the aircraft pitches up, loses more speed and stalls (seen after a front-rotor
// loss on the downwind leg of a turn: 11.7 m/s against a 10 m/s trim limit).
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
    double v_air_min = 0.0;    // along-track airspeed floor [m/s]; 0: off. Wins over every other term.
    double v_min_dir = 1.0;    // below this planned speed there is no along-track direction [m/s]
    double omega = 1.0;        // kappa filter bandwidth [rad/s]
    double kappa_dot_max = 0.3;   // [1/s]
    double feas_tau = 0.0;     // feasibility integral time constant [s]; 0: off
    double feas_leak = 3.0;    // ... its leak [s]
    double feas_c_max = 4.0;   // bound on the removed along-track acceleration [m/s^2]
    // Underspeed protection (acts only while an airspeed floor is set).
    double yield_gain = 1.5;      // reference sink rate per m/s below the floor [1]
    double yield_sink_max = 3.0;  // [m/s]
    double yield_climb = 0.5;     // climb-back rate once above the floor [m/s]
    double yield_hyst = 0.5;      // airspeed above the floor before climbing back [m/s]
    double yield_max = 15.0;      // height budget [m]
    double yield_tau = 0.5;       // sink-rate filter [s]
    // Envelope protection (acts only while an airspeed floor is set).
    bool protect = true;
    double protect_margin = 1.0;  // airspeed above the floor [m/s]
    double protect_delay = 0.5;   // reference below the floor this long before it engages [s]
    double protect_tau = 1.5;     // velocity ramp toward the protected speed [s]
};

class ReferenceGovernor {
public:
    void configure(const GovernorConfig &c) { cfg_ = c; reset(); }
    void reset() {
        tau_ = 0.0; kappa_ = 1.0; kappa_dot_ = 0.0; c_ = 0.0; a_inf_.setZero(); dz_ = dz_rate_ = 0.0;
        protect_on_ = false; low_t_ = 0.0;
    }
    // The plan's infeasible propulsive force divided by the mass, world [m/s^2].
    void setInfeasibleAccel(const Eigen::Vector3d &a) { a_inf_ = a; }
    double feasibilityCorrection() const { return c_; }
    // Run-time airspeed band (after an actuator fault); 0 leaves the configured value.
    void setAirspeedBand(double v_min, double v_max) { band_min_ = v_min; band_max_ = v_max; }
    // The vehicle's estimated airspeed (magnitude), for the underspeed protection.
    void setAirspeed(double v) { v_air_ = v; }
    double heightYield() const { return dz_; }
    // The vehicle's velocity (world), for entering envelope protection without a step.
    void setVehicleVelocity(const Eigen::Vector3d &v) { v_veh_ = v; }
    bool protecting() const { return protect_on_; }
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
            double vmax = cfg_.v_air_max;
            if (band_max_ > 0.0) { vmax = (vmax > 0.0) ? std::min(vmax, band_max_) : band_max_; }
            if (vmax > 0.0) {
                // along-track airspeed = kappa * speed - wind . u
                const double k_air = (vmax + wind.dot(u)) / speed;
                target = std::min(target, k_air);
            }
            const double vmin = std::max(cfg_.v_air_min, band_min_);
            if (vmin > 0.0) { target = std::max(target, (vmin + wind.dot(u)) / speed); }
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
        const double vmin_e = std::max(cfg_.v_air_min, band_min_);
        // Envelope protection: replace a reference below the floor by straight flight above it.
        if (cfg_.protect && vmin_e > 0.0) {
            if (!protect_on_) {
                const double v_ref_air = (r.v - wind).head<2>().norm();
                low_t_ = (v_ref_air < vmin_e) ? low_t_ + dt : 0.0;
                if (low_t_ > cfg_.protect_delay) {
                    protect_on_ = true;
                    // along the track when moving; from a hover, into the wind (the floor airspeed is then
                    // reached at a lower ground speed), else along the heading
                    const Eigen::Vector2d vh = v_veh_.head<2>(), wh = wind.head<2>();
                    const Eigen::Vector2d u2 = (vh.norm() > 3.0) ? Eigen::Vector2d(vh.normalized())
                                             : (wh.norm() > 1.0) ? Eigen::Vector2d(-wh.normalized())
                                                                 : Eigen::Vector2d(std::cos(r.psi), std::sin(r.psi));
                    pu_ = Eigen::Vector3d(u2.x(), u2.y(), 0.0);
                    pp_ = Eigen::Vector3d(p.x(), p.y(), r.p.z());
                    pv_ = Eigen::Vector3d(v_veh_.x(), v_veh_.y(), 0.0);
                }
            }
            if (protect_on_) {
                const double vg = std::max(vmin_e + cfg_.protect_margin + wind.dot(pu_), 0.0);
                const double ap = 1.0 - std::exp(-dt / std::max(cfg_.protect_tau, 1e-3));
                const Eigen::Vector3d v_prev = pv_;
                pv_ += ap * (vg * pu_ - pv_);
                pp_ += pv_ * dt;
                r.p = pp_;
                r.v = pv_;
                r.a = (pv_ - v_prev) / dt;
                r.psi = std::atan2(pu_.y(), pu_.x());
                r.speed = pv_.norm();
            }
        }
        // Underspeed protection: the reference altitude yields while below the floor.
        double rate_t = 0.0;
        if (vmin_e > 0.0 && v_air_ >= 0.0 && v_air_ < vmin_e) {
            rate_t = (dz_ > -cfg_.yield_max) ? -std::min(cfg_.yield_gain * (vmin_e - v_air_), cfg_.yield_sink_max) : 0.0;
        } else if (dz_ < 0.0 && (vmin_e <= 0.0 || v_air_ > vmin_e + cfg_.yield_hyst)) {
            rate_t = cfg_.yield_climb;
        }
        const double ay = 1.0 - std::exp(-dt / std::max(cfg_.yield_tau, 1e-3));
        const double rate_prev = dz_rate_;
        dz_rate_ += ay * (rate_t - dz_rate_);
        dz_ += dz_rate_ * dt;
        if (dz_ >= 0.0) { dz_ = 0.0; dz_rate_ = std::min(dz_rate_, 0.0); }
        if (dz_ != 0.0 || dz_rate_ != 0.0) {
            r.p.z() += dz_;
            r.v.z() += dz_rate_;
            r.a.z() += (dz_rate_ - rate_prev) / dt;
        }
        return r;
    }

private:
    GovernorConfig cfg_;
    double tau_ = 0.0, kappa_ = 1.0, kappa_dot_ = 0.0, c_ = 0.0;
    double band_min_ = 0.0, band_max_ = 0.0;
    double v_air_ = -1.0, dz_ = 0.0, dz_rate_ = 0.0;
    Eigen::Vector3d v_veh_ = Eigen::Vector3d::Zero();
    bool protect_on_ = false;
    double low_t_ = 0.0;
    Eigen::Vector3d pp_ = Eigen::Vector3d::Zero(), pv_ = Eigen::Vector3d::Zero(), pu_ = Eigen::Vector3d::UnitX();
    Eigen::Vector3d a_inf_ = Eigen::Vector3d::Zero();
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_REFERENCE_GOVERNOR_H
