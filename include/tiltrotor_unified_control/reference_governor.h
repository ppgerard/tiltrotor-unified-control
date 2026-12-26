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
// Dive recovery (off by default): below the LOWEST airspeed the faulted aircraft can trim, no reference in steady
// flight exists and a slow sink gains almost no airspeed: the remaining actuators cannot hold the weight with the
// moments balanced, and the aircraft rolls over (every front-rotor loss in hover). The reference is then the manoeuvre
// that reaches a trimmable airspeed with the least height:
//   dive      accelerate forward and down, until the airspeed is dive_speed times the lowest trimmable one;
//   pull-out  turn the airspeed vector up at the normal acceleration the lift allows. The lowest trim carries the
//             weight, so at V the lift is worth g (V / V_trim)^2; dive_lift of it is used;
//   then envelope protection takes over, level, from where the aircraft is.
// The reference is re-anchored to the aircraft at every cycle (no position or velocity error to chase): only the
// acceleration is commanded. The attitude is imposed with it, wings level at a given pitch (nose down in the dive, then
// the path plus an angle of attack): left to itself, the configuration layer keeps the nose up and the aircraft falls
// flat. The heading is free: the controller takes the one of least rotation (config_solver.h, exitHeading), because by
// the time the fault is known the aircraft has rolled past 60 deg and rolling back to a given heading costs the height
// the dive has. The moments go before the forces meanwhile (UnifiedGains::dive_force_weight). The height is the price of the airspeed; the least
// height from each airspeed is the aircraft's height-velocity diagram after the fault.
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
    // Dive recovery (acts only while an airspeed floor is set).
    bool dive = false;
    double floor_margin = 1.3;    // the floor over the lowest trimmable airspeed (SurvivableBandConfig::speed_margin)
    double dive_fwd = 4.0;        // forward acceleration asked for in the dive [m/s^2]
    double dive_down = 6.0;       // downward acceleration asked for in the dive [m/s^2]
    double dive_speed = 1.2;      // airspeed that ends the dive, over the lowest trimmable airspeed
    double dive_lift = 0.8;       // share of the lift available used by the pull-out
    double dive_level = 0.1;      // sin of the descent angle at which the pull-out ends
    double dive_timeout = 6.0;    // [s]
    double dive_pitch = 60.0 * M_PI / 180.0;   // nose-down attitude held in the dive (0: the configuration layer decides) [rad]
    double dive_alpha = 10.0 * M_PI / 180.0;   // angle of attack held in the pull-out [rad]
    double dive_exit_accel = 1.5;   // change of the reference velocity after the pull-out [m/s^2]
    double dive_rate = 3.0;       // slew of the imposed pitch [rad/s]
    // No dive is started with less height above the ground than this many times 3 V_t^2 / 2g, the least height that brings an aircraft at rest to
    // level flight at its lowest trimmable airspeed V_t; 0: no check. With too little height the dive costs aircraft (offline: worse than no dive
    // with 15 m, even with 20 m, better from 25 m on, V_t 10 m/s).
    double dive_height_factor = 0.0;
};

class ReferenceGovernor {
public:
    void configure(const GovernorConfig &c) { cfg_ = c; reset(); }
    void reset() {
        tau_ = 0.0; kappa_ = 1.0; kappa_dot_ = 0.0; c_ = 0.0; a_inf_.setZero(); dz_ = dz_rate_ = 0.0;
        protect_on_ = false; low_t_ = 0.0; dive_ = kNoDive; dive_t_ = 0.0;
    }
    // The plan's infeasible propulsive force divided by the mass, world [m/s^2].
    void setInfeasibleAccel(const Eigen::Vector3d &a) { a_inf_ = a; }
    double feasibilityCorrection() const { return c_; }
    // Run-time airspeed band (after an actuator fault); 0 leaves the configured value.
    void setAirspeedBand(double v_min, double v_max) { band_min_ = v_min; band_max_ = v_max; }
    // The vehicle's height above the ground, for dive_height_factor; never given, no dive starts when the check is on.
    void setHeightAboveGround(double h) { height_ = h; }
    // The vehicle's estimated airspeed (magnitude), for the underspeed protection.
    void setAirspeed(double v) { v_air_ = v; }
    double heightYield() const { return dz_; }
    // The vehicle's velocity (world), for entering envelope protection without a step.
    void setVehicleVelocity(const Eigen::Vector3d &v) { v_veh_ = v; }
    bool protecting() const { return protect_on_; }
    int divePhase() const { return dive_; }   // 0 none, 1 dive, 2 pull-out, 3 done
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
        if (cfg_.dive && vmin_e > 0.0 && diveStep(dt, vmin_e / cfg_.floor_margin, p, wind, r)) { return r; }
        // Envelope protection: replace a reference below the floor by straight flight above it.
        if (cfg_.protect && vmin_e > 0.0) {
            if (!protect_on_) {
                const double v_ref_air = (r.v - wind).head<2>().norm();
                low_t_ = (v_ref_air < vmin_e) ? low_t_ + dt : 0.0;
                if (low_t_ > cfg_.protect_delay) {
                    protect_on_ = true;
                    pu_ = protectDirection(wind, r.psi);
                    pp_ = Eigen::Vector3d(p.x(), p.y(), r.p.z());
                    pv_ = Eigen::Vector3d(v_veh_.x(), v_veh_.y(), 0.0);
                }
            }
            if (protect_on_) {
                const double vg = std::max(vmin_e + cfg_.protect_margin + wind.dot(pu_), 0.0);
                const double ap = 1.0 - std::exp(-dt / std::max(cfg_.protect_tau, 1e-3));
                const Eigen::Vector3d v_prev = pv_;
                Eigen::Vector3d dv = ap * (vg * pu_ - pv_);
                if (dive_ == kDiveDone && dv.norm() > cfg_.dive_exit_accel * dt) { dv *= cfg_.dive_exit_accel * dt / dv.norm(); }
                pv_ += dv;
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
    enum Dive { kNoDive = 0, kDive, kPullOut, kDiveDone };
    // The horizontal direction flown after the fault: along the track when moving; from a hover, into the wind (the
    // floor airspeed is then reached at a lower ground speed), else along the heading.
    Eigen::Vector3d protectDirection(const Eigen::Vector3d &wind, double psi) const {
        const Eigen::Vector2d vh = v_veh_.head<2>(), wh = wind.head<2>();
        const Eigen::Vector2d u2 = (vh.norm() > 3.0) ? Eigen::Vector2d(vh.normalized())
                                 : (wh.norm() > 1.0) ? Eigen::Vector2d(-wh.normalized())
                                                     : Eigen::Vector2d(std::cos(psi), std::sin(psi));
        return Eigen::Vector3d(u2.x(), u2.y(), 0.0);
    }
    // The dive recovery's reference; false when it is not (or no longer) flying.
    bool diveStep(double dt, double v_trim, const Eigen::Vector3d &p, const Eigen::Vector3d &wind, RefPoint &r) {
        if (dive_ == kDiveDone || v_air_ < 0.0) { return false; }
        if (dive_ == kNoDive) {
            if (v_air_ >= v_trim) { return false; }
            if (cfg_.dive_height_factor > 0.0 && !(height_ >= cfg_.dive_height_factor * 3.0 * v_trim * v_trim / (2.0 * 9.81))) { return false; }   // not given (NaN): no dive
            dive_ = kDive; dive_t_ = 0.0;
            pu_ = protectDirection(wind, r.psi);
            dive_pitch_ref_ = 0.0;
        }
        dive_t_ += dt;
        const double g = 9.81;
        const Eigen::Vector3d va = v_veh_ - wind;
        const double V = std::max(va.norm(), 0.1);
        const Eigen::Vector3d ua = va / V;   // direction of the airspeed
        if (dive_ == kDive && v_air_ >= cfg_.dive_speed * v_trim) { dive_ = kPullOut; }
        if ((dive_ == kPullOut && -ua.z() <= cfg_.dive_level) || dive_t_ > cfg_.dive_timeout) {
            dive_ = kDiveDone;
            // envelope protection from here: level, at the aircraft's own position, height and velocity
            protect_on_ = true;
            pp_ = p;
            pv_ = Eigen::Vector3d(v_veh_.x(), v_veh_.y(), 0.0);
            pu_ = protectDirection(wind, r.psi);   // on along the track it came out on, not back to the old one
            dz_ = dz_rate_ = 0.0;
            return false;
        }
        r.p = p;
        r.v = v_veh_;
        r.psi = std::atan2(pu_.y(), pu_.x());
        r.speed = v_veh_.norm();
        if (dive_ == kDive) {
            r.a = cfg_.dive_fwd * pu_ - cfg_.dive_down * Eigen::Vector3d::UnitZ();
        } else {   // normal to the airspeed, upward, in its vertical plane: the lift available less the weight it carries
            const Eigen::Vector3d n = (Eigen::Vector3d::UnitZ() - ua.z() * ua).normalized();
            const double lift = cfg_.dive_lift * g * (v_air_ / v_trim) * (v_air_ / v_trim);
            r.a = std::max(lift - g * n.z(), 0.0) * n;
        }
        if (cfg_.dive_pitch > 0.0) {   // nose-down positive: held in the dive, then the path plus an angle of attack
            const double path = std::asin(std::clamp(-ua.z(), -1.0, 1.0));
            const double goal = dive_ == kDive ? cfg_.dive_pitch : std::min(path - cfg_.dive_alpha, cfg_.dive_pitch);
            dive_pitch_ref_ += std::clamp(goal - dive_pitch_ref_, -cfg_.dive_rate * dt, cfg_.dive_rate * dt);
            r.pitch = dive_pitch_ref_;
        }
        return true;
    }
    GovernorConfig cfg_;
    double tau_ = 0.0, kappa_ = 1.0, kappa_dot_ = 0.0, c_ = 0.0;
    double band_min_ = 0.0, band_max_ = 0.0;
    double v_air_ = -1.0, dz_ = 0.0, dz_rate_ = 0.0;
    Eigen::Vector3d v_veh_ = Eigen::Vector3d::Zero();
    bool protect_on_ = false;
    int dive_ = kNoDive;
    double dive_t_ = 0.0, dive_pitch_ref_ = 0.0, height_ = std::nan("");
    double low_t_ = 0.0;
    Eigen::Vector3d pp_ = Eigen::Vector3d::Zero(), pv_ = Eigen::Vector3d::Zero(), pu_ = Eigen::Vector3d::UnitX();
    Eigen::Vector3d a_inf_ = Eigen::Vector3d::Zero();
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_REFERENCE_GOVERNOR_H
