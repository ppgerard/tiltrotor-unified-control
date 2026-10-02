#ifndef PX4_OFFBOARD_UNIFIED_VELOCITY_DEBIAS_H
#define PX4_OFFBOARD_UNIFIED_VELOCITY_DEBIAS_H

// PX4's reported velocity carries a slowly varying bias that its own reported
// position does not. Measured in SITL against groundtruth (2 Oct 2026): vertical
// velocity off by +-0.09-0.15 m/s per run, the derivative of the reported
// position unbiased to 7 mm/s. The sliding surface s = e_v + Lambda e_p turns a
// velocity bias b into a steady position offset -b/Lambda: 5-7 cm of altitude in
// every hover. (The landing work met the same bias; see the project notes, item 7.)
//
// Complementary split: the reported velocity keeps its bandwidth, the position
// derivative supplies its mean.
//   b <- b + (1 - exp(-dt/tau)) * ((v_rep - dp/dt) - b),    v = v_rep - b
//
// ROS-free, header-only.

#include <algorithm>
#include <cmath>

#include <eigen3/Eigen/Eigen>

namespace unified {

class VelocityDebias {
public:
    using Vec3 = Eigen::Vector3d;

    explicit VelocityDebias(double tau = 1.0, double bias_max = 0.5) : tau_(tau), bias_max_(bias_max) {}

    // p, v: the reported position and velocity; t: their sample time [s].
    // Returns the de-biased velocity. tau <= 0 passes v through.
    Vec3 update(const Vec3 &p, const Vec3 &v, double t) {
        if (tau_ <= 0.0) { return v; }
        if (have_prev_) {
            const double dt = t - t_prev_;
            if (dt > 1e-4 && dt < 0.1) {
                const Vec3 dpdt = (p - p_prev_) / dt;
                b_ += (1.0 - std::exp(-dt / tau_)) * ((v - dpdt) - b_);
                for (int i = 0; i < 3; ++i) { b_(i) = std::clamp(b_(i), -bias_max_, bias_max_); }
            }
        }
        p_prev_ = p; t_prev_ = t; have_prev_ = true;
        return v - b_;
    }
    const Vec3 &bias() const { return b_; }
    void reset() { have_prev_ = false; b_.setZero(); }

private:
    double tau_, bias_max_;
    bool have_prev_ = false;
    double t_prev_ = 0.0;
    Vec3 p_prev_ = Vec3::Zero(), b_ = Vec3::Zero();
};

}  // namespace unified

#endif  // PX4_OFFBOARD_UNIFIED_VELOCITY_DEBIAS_H
