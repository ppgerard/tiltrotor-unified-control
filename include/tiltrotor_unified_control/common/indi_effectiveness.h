#ifndef TILTROTOR_UNIFIED_CONTROL_INDI_EFFECTIVENESS_H
#define TILTROTOR_UNIFIED_CONTROL_INDI_EFFECTIVENESS_H

// Online estimate of the CONTROL EFFECTIVENESS scale for the incremental law.
// ROS-free and header-only, so test/indi_controller_test.cpp exercises it offline.
//
// WHY THIS EXISTS, AND WHY IT IS ONE SCALAR
// ----------------------------------------
// The incremental law's whole virtue is that it needs no plant model -- except the
// effectiveness. `tau_cmd = tau_0 + J*(nu - omega_dot_0)` still carries J, and the
// actuator-space form still carries G = d(wrench)/d(actuators), which is built from
// `ct`, `km` and the arm lengths. This project has shipped `km` wrong by 2.8x,
// `maxRotVelocity` wrong by 32% and the thrust authority wrong by 73%, so that is
// the one term worth estimating. Smeur, Chu & de Croon (JGCD 2016) is titled
// *Adaptive* Incremental Nonlinear Dynamic Inversion for exactly this reason.
//
// It is ONE SCALAR on purpose. A full matrix has 15 entries for this airframe and
// most of them are not identifiable from ordinary landing motion -- and this project
// already paid for estimating an unidentifiable parameter: `b_cam`'s lateral offset
// "does not converge at all" with the yaw this mission has, and "estimating it
// anyway costs real accuracy... because an unobservable state absorbs error that
// belongs to the position". A multiplicative scale on the whole effectiveness IS
// identifiable from every cycle's increment, because every cycle provides the pair
// (what the increment predicted, what the aircraft did).
//
// ADAPTATION IS NOT A ROBUSTNESS MECHANISM. It is an ACCURACY mechanism for the
// input gain, and an adaptive law without projection and without an excitation gate
// loses robustness to unmodelled dynamics -- the classic result. So all three
// guards below are mandatory rather than optional:
//
//   1. PROJECTION. theta is clamped into [theta_min, theta_max]. The bound is what
//      keeps a bad estimate from becoming a bad loop gain, and it is what the
//      convergence argument needs: an incremental law with effectiveness error
//      theta has loop gain theta, so the bound IS the stability margin.
//   2. EXCITATION GATE. theta is only updated when the increment actually demanded
//      something measurable. Without it the regression divides by noise during a
//      settled hover and random-walks.
//   3. FORGETTING, not integration. rls_forget < 1 gives finite memory, so an
//      estimate formed during one regime decays rather than persisting into the
//      next. `rls_forget = 0` DISABLES the whole path and leaves theta at exactly
//      1.0, which is how it A/Bs against one binary.

#include <algorithm>
#include <cmath>

#include <eigen3/Eigen/Eigen>

namespace px4_offboard {

struct IndiEffectivenessConfig {
    // 0 disables adaptation entirely and leaves the scale at exactly 1.0.
    double rls_forget = 0.0;
    // Projection bounds. An incremental law with effectiveness error theta has loop
    // gain theta, so these ARE the stability margin: 0.5 means "never believe the
    // aircraft is less than half as effective as modelled".
    double theta_min = 0.5;
    double theta_max = 1.5;
    // Minimum predicted increment [rad/s^2] before the estimate is allowed to move.
    double excitation_min = 0.20;
    // Low-pass on the reported scale, so a noisy estimate does not modulate the
    // loop gain at the noise's own frequency. [Hz]; 0 = no filtering.
    double filter_hz = 0.5;
};

class IndiEffectiveness {
public:
    void configure(const IndiEffectivenessConfig &cfg, double dt) {
        cfg_ = cfg;
        dt_ = dt;
        reset();
    }

    void reset() {
        theta_raw_ = 1.0;
        theta_ = 1.0;
        p_ = 1.0;
        updates_ = 0;
    }

    // predicted: the angular acceleration change the increment ASKED for this cycle,
    //            i.e. (nu - omega_dot_0) as commanded.
    // measured:  the angular acceleration change that actually happened.
    //
    // Both are 3-vectors; the regression is taken along the PREDICTED direction, so
    // it measures delivery along the axis actually being driven rather than mixing
    // axes that were not excited.
    void update(const Eigen::Vector3d &predicted, const Eigen::Vector3d &measured) {
        if (!(cfg_.rls_forget > 0.0) || !(cfg_.rls_forget <= 1.0)) {
            theta_raw_ = 1.0;
            theta_ = 1.0;
            return;
        }
        const double mag = predicted.norm();
        if (!(mag > cfg_.excitation_min) || !predicted.allFinite() || !measured.allFinite()) {
            // GATED. Hold, and let the filter walk the reported value toward the
            // held raw estimate rather than freezing the output mid-transient.
            advanceFilter();
            return;
        }
        const double x = mag;
        const double y = measured.dot(predicted) / mag;
        const double denom = cfg_.rls_forget + x * p_ * x;
        if (!(denom > 1e-12)) {
            advanceFilter();
            return;
        }
        const double k = (p_ * x) / denom;
        theta_raw_ += k * (y - theta_raw_ * x);
        p_ = (p_ - k * x * p_) / cfg_.rls_forget;
        // PROJECTION, and it is not optional -- see the header comment.
        theta_raw_ = std::clamp(theta_raw_, cfg_.theta_min, cfg_.theta_max);
        if (!std::isfinite(theta_raw_)) {
            theta_raw_ = 1.0;
            p_ = 1.0;
        }
        ++updates_;
        advanceFilter();
    }

    // The scale to apply to the modelled effectiveness. Exactly 1.0 when disabled.
    double scale() const { return theta_; }
    // How many times the estimate was actually allowed to move. A campaign where
    // this is zero has measured the NOMINAL law wearing an adaptive label, which is
    // the silent-no-op trap this project keeps paying for -- so it is reported.
    int updates() const { return updates_; }

private:
    void advanceFilter() {
        if (!(cfg_.filter_hz > 0.0) || !(dt_ > 0.0)) {
            theta_ = theta_raw_;
            return;
        }
        const double tau = 1.0 / (2.0 * M_PI * cfg_.filter_hz);
        const double alpha = dt_ / (tau + dt_);
        theta_ += alpha * (theta_raw_ - theta_);
    }

    IndiEffectivenessConfig cfg_;
    double dt_ = 0.01;
    double theta_raw_ = 1.0;
    double theta_ = 1.0;
    double p_ = 1.0;
    int updates_ = 0;
};

}  // namespace px4_offboard

#endif  // TILTROTOR_UNIFIED_CONTROL_INDI_EFFECTIVENESS_H
