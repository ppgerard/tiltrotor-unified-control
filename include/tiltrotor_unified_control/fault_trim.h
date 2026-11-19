#ifndef TILTROTOR_UNIFIED_CONTROL_FAULT_TRIM_H
#define TILTROTOR_UNIFIED_CONTROL_FAULT_TRIM_H

// Steady, level, unaccelerated trim of the T2 with whatever actuators remain:
// the configuration a controller should aim for after an actuator fault.
//
// Unknowns (11): the three rotor speeds, the two tilts, the aileron channel (one
// servo: left = +a, right = -a, as on the production T2), elevator, rudder, and
// roll, pitch and heading relative to the air velocity (sideslip). Equations (6):
// the world force balances gravity and the body moment is zero. The air velocity
// is (V, 0, 0) in the trim's world frame, so heading = sideslip.
//
// Solved by box-constrained Levenberg-Marquardt from a few starts (the previous
// solution first, when given). A trim is valid when the residual is below 0.05 N
// and 0.01 N m. ROS-free; ~1 ms per solve.

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/vehicle_model.h"

namespace unified {

struct FaultTrim {
    static constexpr int N = 11;
    using VecN = Eigen::Matrix<double, N, 1>;
    using Vec6 = Eigen::Matrix<double, 6, 1>;
    using Vec9 = Eigen::Matrix<double, 9, 1>;
    enum Var { W0V = 0, W1V, W2V, CHI0V, CHI1V, AILV, ELEVV, RUDV, ROLLV, PITCHV, SLIPV };
    static constexpr double kMarginStart = 0.80;   // rotor speed fraction above which margin is preferred

    struct Result {
        bool ok = false;
        double fres = 1e9, mres = 1e9;
        VecN z = VecN::Zero();
        Act u() const { return toAct(z); }
        double roll() const { return z(ROLLV); }
        double pitch() const { return z(PITCHV); }
        double sideslip() const { return z(SLIPV); }
    };

    static Act toAct(const VecN &z) {
        Act u = Act::Zero();
        u(W0) = z(W0V); u(W1) = z(W1V); u(W2) = z(W2V);
        u(CHI0) = z(CHI0V); u(CHI1) = z(CHI1V);
        u(AIL_L) = z(AILV); u(AIL_R) = -z(AILV);
        u(ELEV) = z(ELEVV); u(RUD) = z(RUDV);
        return u;
    }
    static Mat3 attitude(const VecN &z) {
        return (Eigen::AngleAxisd(z(SLIPV), Vec3::UnitZ()) * Eigen::AngleAxisd(z(PITCHV), Vec3::UnitY()) *
                Eigen::AngleAxisd(z(ROLLV), Vec3::UnitX())).toRotationMatrix();
    }
    // Scaled residual: forces in N, moments in units of 0.1 N m (rows 0-5, the
    // equilibrium); then a soft preference for rotor margin (rows 6-8: speed above
    // kMarginStart of the maximum), so that of the many trims the one with thrust
    // left for control is returned.
    static Vec9 residual(const VehicleModel &m, const VecN &z, double V) {
        const Mat3 R = attitude(z);
        const Vec3 v_air_b = R.transpose() * Vec3(V, 0.0, 0.0);
        const Wrench w = totalWrench(m, toAct(z), v_air_b, Vec3::Zero());
        Vec9 r;
        r.head<3>() = R * w.F - Vec3(0.0, 0.0, m.mass * m.gravity);
        r.segment<3>(3) = w.M / 0.1;
        for (int i = 0; i < 3; ++i) {
            const double wm = m.rotors[i].w_max;
            r(6 + i) = (m.rotors[i].k > 0.0) ? std::max(0.0, z(i) - kMarginStart * wm) / wm : 0.0;
        }
        return r;
    }

    // Variable bounds from the actuator limits (lo/hi per ACTUATOR, a frozen
    // actuator having lo = hi) plus attitude limits.
    static void bounds(const Act &act_lo, const Act &act_hi, VecN &lo, VecN &hi) {
        lo(W0V) = act_lo(W0); hi(W0V) = act_hi(W0);
        lo(W1V) = act_lo(W1); hi(W1V) = act_hi(W1);
        lo(W2V) = act_lo(W2); hi(W2V) = act_hi(W2);
        lo(CHI0V) = act_lo(CHI0); hi(CHI0V) = act_hi(CHI0);
        lo(CHI1V) = act_lo(CHI1); hi(CHI1V) = act_hi(CHI1);
        // One aileron channel: frozen if either side is.
        lo(AILV) = std::max(act_lo(AIL_L), -act_hi(AIL_R));
        hi(AILV) = std::min(act_hi(AIL_L), -act_lo(AIL_R));
        lo(ELEVV) = act_lo(ELEV); hi(ELEVV) = act_hi(ELEV);
        lo(RUDV) = act_lo(RUD); hi(RUDV) = act_hi(RUD);
        lo(ROLLV) = -0.6; hi(ROLLV) = 0.6;
        lo(PITCHV) = -0.5; hi(PITCHV) = 0.6;
        lo(SLIPV) = -0.6; hi(SLIPV) = 0.6;
    }

    static Result solveFrom(const VehicleModel &m, VecN z, const VecN &lo, const VecN &hi, double V,
                            int max_iter = 200) {
        VecN scale;
        scale << 1000, 1000, 1000, 1, 1, 1, 1, 1, 1, 1, 1;
        z = z.cwiseMax(lo).cwiseMin(hi);
        Vec9 r = residual(m, z, V);
        double cost = r.squaredNorm(), lambda = 1e-2;
        for (int it = 0; it < max_iter && cost > 1e-10; ++it) {
            Eigen::Matrix<double, 9, N> J;
            for (int j = 0; j < N; ++j) {
                const double h = (j <= W2V) ? 0.5 : 1e-4;
                VecN zp = z;
                zp(j) += h;
                J.col(j) = (residual(m, zp, V) - r) / h * scale(j);
            }
            Eigen::Matrix<double, Eigen::Dynamic, N> A(9 + N, N);
            Eigen::VectorXd b(9 + N);
            A.topRows(9) = J;
            A.bottomRows(N) = std::sqrt(lambda) * Eigen::Matrix<double, N, N>::Identity();
            b.head(9) = -r;
            b.tail(N).setZero();
            const VecN dlo = (lo - z).cwiseQuotient(scale), dhi = (hi - z).cwiseQuotient(scale);
            const VecN dy = solveBoxLS<N>(A, b, dlo, dhi, 1e-12, 60);
            const VecN zn = (z + dy.cwiseProduct(scale)).cwiseMax(lo).cwiseMin(hi);
            const Vec9 rn = residual(m, zn, V);
            if (rn.squaredNorm() < cost) {
                z = zn; r = rn; cost = rn.squaredNorm();
                lambda = std::max(lambda * 0.3, 1e-8);
            } else {
                lambda *= 10.0;
                if (lambda > 1e8) { break; }
            }
        }
        Result t;
        t.z = z;
        t.fres = r.head<3>().norm();
        t.mres = 0.1 * r.segment<3>(3).norm();
        t.ok = t.fres < 0.05 && t.mres < 0.01;
        return t;
    }

    // Trim at airspeed V with the given actuator limits. `warm` (if valid) is
    // tried first; then a hover-like and a conversion-like start; then `extra`
    // random starts.
    static Result solve(const VehicleModel &m, const Act &act_lo, const Act &act_hi, double V,
                        const Result *warm = nullptr, int extra = 0, unsigned seed = 7) {
        VecN lo, hi;
        bounds(act_lo, act_hi, lo, hi);
        std::vector<VecN> starts;
        if (warm != nullptr && warm->ok) { starts.push_back(warm->z); }
        const double k_max = std::max({m.rotors[0].k, m.rotors[1].k, m.rotors[2].k, 1e-9});
        const double w_h = std::sqrt(m.mass * m.gravity / 3.0 / k_max);
        VecN g = VecN::Zero();
        g.head<3>().setConstant(w_h);
        starts.push_back(g);
        g(CHI0V) = g(CHI1V) = std::min(1.4, 0.08 * V);
        g.head<3>().setConstant(std::max(400.0, w_h * (1.0 - 0.03 * V)));
        starts.push_back(g);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        for (int k = 0; k < extra; ++k) {
            VecN r;
            for (int i = 0; i < N; ++i) { r(i) = lo(i) + U(rng) * (hi(i) - lo(i)); }
            starts.push_back(r);
        }
        // Keep the valid trim with the most rotor margin; otherwise the closest miss.
        Result best;
        double best_peak = 1e9;
        for (const VecN &z0 : starts) {
            const Result t = solveFrom(m, z0, lo, hi, V);
            double peak = 0.0;
            for (int i = 0; i < 3; ++i) {
                if (m.rotors[i].k > 0.0) { peak = std::max(peak, t.z(i) / m.rotors[i].w_max); }
            }
            const bool better = t.ok ? (!best.ok || peak < best_peak - 1e-3)
                                     : (!best.ok && t.fres + 10 * t.mres < best.fres + 10 * best.mres);
            if (better) { best = t; best_peak = peak; }
            if (best.ok && best_peak < kMarginStart) { break; }
        }
        return best;
    }
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_FAULT_TRIM_H
