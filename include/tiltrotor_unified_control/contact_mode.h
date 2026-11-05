#pragma once
// Contact mode for the disturbance observers (ROS-free).
//
// The observers model FREE flight: whatever the measured and modelled wrenches disagree on is booked as an
// aerodynamic disturbance and cancelled. A ground contact wrench is outside that model -- cancelling the pad's
// reaction on a banked landing is dynamic rollover -- so it has to be recognised and not cancelled
// (Tomic, Lutz, Schmid, Mathers & Haddadin, "Simultaneous contact and aerodynamic force estimation (s-CAFE)
// for aerial robots", IJRR 39(6), 2020).
//
// Contact is declared when it is
//  - GEOMETRICALLY POSSIBLE: the collision hull (a box in body axes) at the measured height and attitude is
//    within `margin` of the ground; and
//  - STATISTICALLY ANOMALOUS: the squared Mahalanobis distance of the torque residual from its own free-flight
//    mean, with its free-flight variance (both learned online while contact is impossible), exceeds `chi2`
//    (chi^2_3 at a stated false-alarm rate) for `confirm_s`; or no free-flight statistics exist yet (lift-off).
// It ends when contact is no longer possible, or the residual has been nominal for `exit_s`.
// The caller holds the observers at their free-flight means while contact() is true.
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace unified {

struct ContactModeConfig {
    Eigen::Vector3d box_c = Eigen::Vector3d(-0.01, 0.0, -0.08);   // [m] body, the T2 model's collision box
    Eigen::Vector3d box_s = Eigen::Vector3d(0.55, 2.144, 0.05);   // [m]
    double margin = 0.05;        // [m] hull clearance below which contact is possible
    double chi2 = 21.11;         // chi^2_3(1 - 1e-4)
    double stat_tau = 3.0;       // [s] averaging of the free-flight residual statistics
    double sigma_min = 0.02;     // [N m] residual resolution (floor on its std)
    double confirm_s = 0.03, exit_s = 0.3;
};

class ContactMode {
public:
    // Lowest point of the hull above the ground, for the body origin at height h with attitude R (world z up).
    static double hullClearance(const ContactModeConfig &c, const Eigen::Matrix3d &R, double h) {
        double zmin = 1e9;
        for (int k = 0; k < 8; ++k) {
            const Eigen::Vector3d b(c.box_c.x() + ((k & 1) ? 0.5 : -0.5) * c.box_s.x(),
                                    c.box_c.y() + ((k & 2) ? 0.5 : -0.5) * c.box_s.y(),
                                    c.box_c.z() + ((k & 4) ? 0.5 : -0.5) * c.box_s.z());
            zmin = std::min(zmin, (R * b).z());
        }
        return h + zmin;
    }

    // r: torque residual [N m]; clearance from hullClearance(); h_ok: the height is fresh. Returns contact().
    bool update(const ContactModeConfig &c, const Eigen::Vector3d &r, double clearance, bool h_ok,
                bool grounded, double dt) {
        if (grounded) { contact_ = false; on_t_ = off_t_ = 0.0; return contact_; }
        const bool possible = h_ok && clearance < c.margin;
        const bool ready = stat_time_ >= c.stat_tau;
        d2_ = 0.0;
        for (int i = 0; i < 3; ++i) {
            const double v = std::max(var_(i), c.sigma_min * c.sigma_min);
            d2_ += (r(i) - mu_(i)) * (r(i) - mu_(i)) / v;
        }
        const bool anomalous = !ready || d2_ > c.chi2;
        if (!contact_) {
            on_t_ = (possible && anomalous) ? on_t_ + dt : 0.0;
            if (on_t_ >= c.confirm_s || (possible && !ready)) {
                contact_ = true; off_t_ = 0.0; ++episodes_; onset_clr_ = clearance;
            }
        } else {
            off_t_ = (!possible || !anomalous) ? off_t_ + dt : 0.0;
            if (!possible || off_t_ >= c.exit_s) { contact_ = false; on_t_ = 0.0; }
        }
        if (!contact_ && !possible) {   // free-flight statistics of the residual
            const double a = 1.0 - std::exp(-dt / c.stat_tau);
            if (stat_time_ == 0.0) { mu_ = r; var_.setZero(); }
            const Eigen::Vector3d e = r - mu_;
            mu_ += a * e;
            var_ += a * (e.cwiseProduct(e) - var_);
            stat_time_ += dt;
        }
        return contact_;
    }
    void release() { contact_ = false; on_t_ = off_t_ = 0.0; }   // keeps the learned statistics

    bool contact() const { return contact_; }
    const Eigen::Vector3d &mean() const { return mu_; }
    const Eigen::Vector3d &variance() const { return var_; }
    double d2() const { return d2_; }
    long episodes() const { return episodes_; }
    double onsetClearance() const { return onset_clr_; }
    double statTime() const { return stat_time_; }

private:
    Eigen::Vector3d mu_ = Eigen::Vector3d::Zero(), var_ = Eigen::Vector3d::Zero();
    double stat_time_ = 0.0, on_t_ = 0.0, off_t_ = 0.0, onset_clr_ = 0.0, d2_ = 0.0;
    bool contact_ = false;
    long episodes_ = 0;
};

}  // namespace unified
