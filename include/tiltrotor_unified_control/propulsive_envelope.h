#ifndef TILTROTOR_UNIFIED_CONTROL_PROPULSIVE_ENVELOPE_H
#define TILTROTOR_UNIFIED_CONTROL_PROPULSIVE_ENVELOPE_H

// The propulsive sector an actuator set can reach with the moments balanced.
//
// The configuration layer plans the rotors' force F_p (body axes) inside a sector
// of the body x-z plane: a backward and a forward limit on its direction gamma
// (from body z toward body x) and a maximum thrust. With every actuator working,
// the limits are the geometry's (the tilt stops): the remaining actuators can
// always balance the moments. After a fault they cannot always -- a stuck nacelle
// pins the pair's direction near its own (yaw), a jammed aileron needs a thrust
// split that only rolls the aircraft with the nacelles near vertical (roll), a
// weak rotor limits both. The sector is then a property of the faulted model and
// is computed from it: at the current air velocity and planned thrust T, the
// extreme directions gamma for which some actuator state within the limits (a
// stuck actuator's collapsed onto its value) makes
//     F_p,xz = T (sin gamma, cos gamma)   with   |M_i| <= m_tol on every axis,
// m_tol a balance tolerance (not a reserve: authority left for the attitude loop is
// not asked for). An attainable anchor
// is looked for first (the plan's direction, then the direction the actuators
// make now, then a coarse grid between the stops: right after a fault the plan is
// often the direction that has become unattainable); then bisection on gamma from
// the anchor toward each stop. Each step is a box-constrained Levenberg-Marquardt
// solve over the actuators (one per step() call, so a sector is refreshed over a
// few tens of control cycles). ROS-free.

#include <algorithm>
#include <cmath>

#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/vehicle_model.h"

namespace unified {

struct PropulsiveEnvelopeConfig {
    double m_tol = 0.3;       // moment balance tolerance [N m]
    double f_tol = 0.05;      // force misfit that still counts as attained, fraction of T
    int bisect = 6;           // bisection steps per side
    int anchor_grid = 7;      // anchor candidates between the stops, after the plan's and the actuators' directions
    int iterations = 25;      // Levenberg-Marquardt iterations per solve
};

class PropulsiveEnvelope {
public:
    void configure(const PropulsiveEnvelopeConfig &c) { cfg_ = c; clear(); }
    void clear() { phase_ = kIdle; ready_ = false; back_ = fwd_ = std::nan(""); }
    // One solve. Inputs are latched at the start of each round: model, actuator limits, air velocity, thrust,
    // a direction expected to be attainable (the current plan), the stops to search toward, a warm start.
    void step(const VehicleModel &m, const Act &lo, const Act &hi, const Vec3 &v_air_b, double T,
              double gamma_anchor, double gamma_back_stop, double gamma_fwd_stop, const Act &x_warm) {
        if (phase_ == kIdle) {
            m_ = m; lo_ = lo; hi_ = hi; v_ = v_air_b; T_ = std::max(T, 1.0); u_ = x_warm;
            stop_[0] = gamma_back_stop; stop_[1] = gamma_fwd_stop;
            Vec3 Fp, M;
            forceMoment(x_warm.cwiseMax(lo).cwiseMin(hi), Fp, M);
            cand_[0] = gamma_anchor;
            cand_[1] = std::atan2(Fp.x(), std::max(Fp.z(), 1e-3));
            try_ = 0;
            phase_ = kAnchor;
        }
        switch (phase_) {
        case kAnchor: {
            const int n = 2 + cfg_.anchor_grid;
            if (try_ >= n) { phase_ = kIdle; return; }   // no attainable direction at this thrust: next round
            const double g = (try_ < 2) ? cand_[try_]
                                        : stop_[0] + (stop_[1] - stop_[0]) * (try_ - 1.5) / cfg_.anchor_grid;
            ++try_;
            if (!attainable(g)) { return; }
            anchor_ = g; u_anchor_ = u_;
            side_ = 0; startSide();
            return;
        }
        case kStop:
            if (attainable(stop_[side_])) { found_[side_] = std::nan(""); nextSide(); return; }   // stop reachable
            in_ = anchor_; out_ = stop_[side_]; k_ = 0; phase_ = kBisect;
            return;
        case kBisect: {
            const double mid = 0.5 * (in_ + out_);
            (attainable(mid) ? in_ : out_) = mid;
            if (++k_ >= cfg_.bisect) { found_[side_] = in_; nextSide(); }
            return;
        }
        default:
            return;
        }
    }
    bool ready() const { return ready_; }
    // The sector's limits [rad]; NaN where the stop itself is attainable.
    double back() const { return back_; }
    double fwd() const { return fwd_; }

private:
    enum Phase { kIdle, kAnchor, kStop, kBisect };
    void startSide() { u_ = u_anchor_; phase_ = kStop; }
    void nextSide() {
        if (side_ == 0) { side_ = 1; startSide(); return; }
        back_ = found_[0]; fwd_ = found_[1]; ready_ = true; phase_ = kIdle;
    }
    // Rotor force and total moment at actuator state u.
    void forceMoment(const Act &u, Vec3 &Fp, Vec3 &M) const {
        const RotorStates rs = rotorStates(m_, u, v_, Vec3::Zero());
        Fp.setZero();
        for (int i = 0; i < 3; ++i) { Fp += rs[i].thrust * rs[i].axis; }
        M = totalWrench(m_, u, v_, Vec3::Zero()).M;
    }
    // Scaled misfit: force (fraction of T, x and z), then moment beyond the tolerance (per m_tol).
    Eigen::Matrix<double, 5, 1> misfit(const Act &u, double gamma) const {
        Vec3 Fp, M;
        forceMoment(u, Fp, M);
        Eigen::Matrix<double, 5, 1> r;
        r(0) = (Fp.x() - T_ * std::sin(gamma)) / T_;
        r(1) = (Fp.z() - T_ * std::cos(gamma)) / T_;
        for (int i = 0; i < 3; ++i) {
            const double e = std::abs(M(i)) - cfg_.m_tol;
            r(2 + i) = (e > 0.0 ? std::copysign(e, M(i)) : 0.0) / cfg_.m_tol;
        }
        return r;
    }
    // Box-constrained Levenberg-Marquardt over the actuators (one aileron channel), warm-started from the last
    // solution; attainable when the force misfit is within f_tol and the moments within m_tol.
    bool attainable(double gamma) {
        Act scale;
        scale.setConstant(0.1);
        scale.head<3>().setConstant(100.0);
        Act u = u_.cwiseMax(lo_).cwiseMin(hi_);
        u(AIL_R) = -u(AIL_L);
        Eigen::Matrix<double, 5, 1> r = misfit(u, gamma);
        double cost = r.squaredNorm(), lambda = 1e-2;
        for (int it = 0; it < cfg_.iterations && cost > 1e-12; ++it) {
            Eigen::Matrix<double, 5, kNumAct> J;
            for (int j = 0; j < kNumAct; ++j) {
                Act up = u;
                const double h = 1e-3 * scale(j);
                up(j) += h;
                if (j == AIL_L) { up(AIL_R) = -up(AIL_L); }
                J.col(j) = (misfit(up, gamma) - r) / h * scale(j);
            }
            J.col(AIL_R).setZero();
            Eigen::Matrix<double, Eigen::Dynamic, kNumAct> A(5 + kNumAct, kNumAct);
            Eigen::VectorXd b(5 + kNumAct);
            A.topRows(5) = J;
            A.bottomRows(kNumAct) = std::sqrt(lambda) * Eigen::Matrix<double, kNumAct, kNumAct>::Identity();
            b.head(5) = -r;
            b.tail(kNumAct).setZero();
            Act dlo = (lo_ - u).cwiseQuotient(scale), dhi = (hi_ - u).cwiseQuotient(scale);
            dlo(AIL_R) = dhi(AIL_R) = 0.0;
            Act du = solveBoxLS<kNumAct>(A, b, dlo, dhi, 1e-12, 60).cwiseProduct(scale);
            du(AIL_R) = -du(AIL_L);
            const Act un = (u + du).cwiseMax(lo_).cwiseMin(hi_);
            const Eigen::Matrix<double, 5, 1> rn = misfit(un, gamma);
            if (rn.squaredNorm() < cost) {
                u = un; r = rn; cost = rn.squaredNorm();
                lambda = std::max(lambda * 0.3, 1e-8);
            } else {
                lambda *= 10.0;
                if (lambda > 1e8) { break; }
            }
        }
        const bool ok = std::hypot(r(0), r(1)) <= cfg_.f_tol && r.tail<3>().cwiseAbs().maxCoeff() <= 0.1;
        if (ok) { u_ = u; }   // the next solve starts from an attained state
        return ok;
    }

    PropulsiveEnvelopeConfig cfg_;
    VehicleModel m_;
    Act lo_ = Act::Zero(), hi_ = Act::Zero(), u_ = Act::Zero(), u_anchor_ = Act::Zero();
    Vec3 v_ = Vec3::Zero();
    double T_ = 1.0, anchor_ = 0.0, in_ = 0.0, out_ = 0.0;
    double stop_[2] = {0.0, 0.0}, found_[2] = {0.0, 0.0}, cand_[2] = {0.0, 0.0};
    double back_ = std::nan(""), fwd_ = std::nan("");
    Phase phase_ = kIdle;
    int side_ = 0, k_ = 0, try_ = 0;
    bool ready_ = false;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_PROPULSIVE_ENVELOPE_H
