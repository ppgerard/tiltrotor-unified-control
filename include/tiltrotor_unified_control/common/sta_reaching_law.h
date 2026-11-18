/****************************************************************************
 * Super-twisting reaching law and sliding surface, shared by both surfaces
 * (translational and rotational) of StSmcController.
 *
 * ROS-free and Eigen-only, so it is unit-tested offline
 * (test/sta_reaching_law_test.cpp).
 *
 *   u     = -k1 * phi1(s) + w
 *   w_dot = -k2 * phi2(s) - k4 * s
 *
 *   phi1(s) = |s|^1/2 sign(s) + beta |s|^3/2 sign(s)
 *   phi2(s) = phi1'(s) phi1(s)            (normalised so beta = 0 gives sign(s))
 *
 * With k4 = 0 and beta = 0 this is the classical super-twisting algorithm.
 *
 *  - beta: uniform / fixed-time STA (Cruz-Zavala, Moreno & Fridman 2010). The
 *    classical sqrt branch makes little force at moderate |s|, so its secant
 *    stiffness FALLS with displacement. The |s|^3/2 term restores it far from
 *    the surface while adding almost nothing near it (its incremental gain
 *    relative to the sqrt branch is 3*beta*|s|), so the ~11 Hz crossover keeps
 *    its phase margin.
 *  - k4: a linear term on the INTEGRAL branch. Its gain falls as 1/omega, so it
 *    adds stiffness at the outer-loop bandwidth and little at the crossover.
 ****************************************************************************/

#ifndef TILTROTOR_UNIFIED_CONTROL_STA_REACHING_LAW_H
#define TILTROTOR_UNIFIED_CONTROL_STA_REACHING_LAW_H

#include <algorithm>
#include <cmath>

#include <eigen3/Eigen/Eigen>

namespace px4_offboard {

// Per-axis gains. k4 and beta are zero for the classical law.
struct StaGains {
    Eigen::Vector3d k1 = Eigen::Vector3d::Zero();    // sqrt branch
    Eigen::Vector3d k2 = Eigen::Vector3d::Zero();    // integral (switching) branch
    Eigen::Vector3d k4 = Eigen::Vector3d::Zero();    // linear term on the integral branch
    Eigen::Vector3d beta = Eigen::Vector3d::Zero();  // uniform-STA |s|^3/2 coefficient
};

// w += increment, with the two bounds the plain recursion leaves out: |w| is
// limited per axis, and no integration that GROWS |w| while the actuators are
// saturated. An increment that shrinks |w| is still applied, so the state can
// always unwind.
inline void integrateStaState(Eigen::Vector3d &w, const Eigen::Vector3d &increment,
                              const Eigen::Vector3d &limit, bool saturated) {
    for (int i = 0; i < 3; ++i) {
        const bool winds_up = increment(i) * w(i) > 0.0;
        if (saturated && winds_up) {
            continue;
        }
        w(i) = std::clamp(w(i) + increment(i), -limit(i), limit(i));
    }
}

// One explicit-Euler step of the reaching law. Returns u, assembled from the
// CURRENT w, and then advances w through integrateStaState().
inline Eigen::Vector3d staReachingStep(const Eigen::Vector3d &s,
                                       Eigen::Vector3d &w,
                                       const StaGains &gains,
                                       const Eigen::Vector3d &w_limit,
                                       bool saturated,
                                       double dt) {
    Eigen::Vector3d xi;
    for (int i = 0; i < 3; ++i) {
        xi(i) = (s(i) > 0.0) - (s(i) < 0.0);
    }

    // Integral branch: the switching term (with the uniform STA's matching
    // quadratic) plus the linear k4 term. phi2 = phi1' * phi1 is what keeps
    // the Lyapunov argument intact; with beta = 0 the bracket is exactly 1.
    Eigen::Vector3d xi_uniform = xi;
    for (int i = 0; i < 3; ++i) {
        if (gains.beta(i) != 0.0) {
            const double a = std::abs(s(i)), b2 = gains.beta(i);
            xi_uniform(i) = xi(i) * (1.0 + 4.0 * b2 * a + 3.0 * b2 * b2 * a * a);
        }
    }
    const Eigen::Vector3d increment =
        -(gains.k2.cwiseProduct(xi_uniform) + gains.k4.cwiseProduct(s)) * dt;

    // Proportional branch: phi1(s) = |s|^1/2 sign(s) + beta |s|^3/2 sign(s).
    Eigen::Vector3d u = Eigen::Vector3d::Zero();
    for (int i = 0; i < 3; ++i) {
        const double magnitude = std::sqrt(std::abs(s(i)));
        const double phi1 = magnitude + gains.beta(i) * magnitude * std::abs(s(i));
        u(i) = -gains.k1(i) * phi1 * xi(i) + w(i);
    }

    integrateStaState(w, increment, w_limit, saturated);
    return u;
}

// ---- Fast-terminal sliding surface (Yu & Man), XY only ----------------------
//
//     s = e_v + Lambda*e_p + gain*|e_p|^gamma*sign(e_p),     0 < gamma < 1
//
// On the surface the closing velocity is Lambda*e_p + gain*|e_p|^gamma, whose
// second term has unbounded slope at the origin, so e_p reaches zero in finite
// time
//
//     T = ln[(Lambda*e_p0^(1-gamma) + gain)/gain] / (Lambda*(1-gamma))
//
// instead of decaying exponentially. The boost grows as the error shrinks, the
// complement of beta, which repairs the far field.
//
// gamma or gain at 0 (or gamma >= 1) returns s unchanged, bit for bit.
//
// Classical terminal SMC is singular because the surface DERIVATIVE carries
// |e_p|^(gamma-1). This law never differentiates the surface, and the floor
// below bounds the term's incremental gain anyway.
inline constexpr double kStaTerminalFloor = 1e-3;

inline void addTerminalSurface(Eigen::Vector3d &s, const Eigen::Vector3d &e_p,
                               double gamma, double gain, int axes = 2) {
    if (!(gamma > 0.0) || !(gamma < 1.0) || !(gain > 0.0)) {
        return;
    }
    for (int i = 0; i < axes && i < 3; ++i) {
        const double e = e_p(i);
        const double a = std::max(std::abs(e), kStaTerminalFloor);
        s(i) += gain * std::pow(a, gamma) * (e < 0.0 ? -1.0 : 1.0);
    }
}

}  // namespace px4_offboard

#endif  // TILTROTOR_UNIFIED_CONTROL_STA_REACHING_LAW_H
