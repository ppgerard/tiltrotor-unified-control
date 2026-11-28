#ifndef TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_FAULT_H
#define TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_FAULT_H

// OUR FAULT MODE on the SECOND AIRFRAME: the T2's fault_trim.h and survivable_band.h, ported to the quad-plane's 13
// actuators.
//
// Trim: steady, level, unaccelerated flight with whatever actuators remain. Unknowns (16): the 13 actuators (a frozen
// one has lo = hi) and roll, pitch and heading relative to the air velocity (sideslip). Equations (6): the world force
// balances gravity, the body moment is zero. The air velocity is (V, 0, 0) in the trim's world frame. Of the many
// trims the one with rotor margin is preferred (speed above 80 % of the maximum is priced, as on the T2), then -- with
// small weights, the quad-plane having far more freedom than the T2 -- tilts and attitude near zero. Solved by
// box-constrained Levenberg-Marquardt from a few starts. Valid below 0.05 N and 0.01 N m.
//
// Band: the run of airspeeds 0, 1, ... v_max with a valid trim that contains the airspeed at the fault; floor = 1.3 x
// its lowest trimmable airspeed (0 if it starts at hover), ceiling = 0.9 x its highest airspeed with margin (every
// rotor below 85 %), as the T2's survivable_band.h.
//
// ROS-free, header-only, NED/FRD.

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/quadplane/qp_model.h"

namespace qp {

struct QpAttitudeBox {   // the trim's attitude limits: the airframe's by default (their SciTech Table 1, both controllers)
    double roll = 65.0 * M_PI / 180.0, pitch_lo = -15.0 * M_PI / 180.0, pitch_hi = 45.0 * M_PI / 180.0;
};

struct QpTrim {
    static constexpr int N = kAct + 3;   // actuators, roll, pitch, sideslip
    static constexpr int R = 6 + kRot + 4 * kRot + 3;   // equilibrium, margin, tilt preferences, attitude preferences
    using VecN = Eigen::Matrix<double, N, 1>;
    using VecR = Eigen::Matrix<double, R, 1>;
    static constexpr int ROLL = kAct, PITCH = kAct + 1, SLIP = kAct + 2;
    static constexpr double kMargin = 0.80;
    struct Result {
        bool ok = false;
        double fres = 1e9, mres = 1e9, peak = 1e9;   // peak: highest rotor speed / its maximum
        VecN z = VecN::Zero();
        Act u() const { return z.head<kAct>(); }
        double roll() const { return z(ROLL); }
        double pitch() const { return z(PITCH); }
        double sideslip() const { return z(SLIP); }
    };
    static Mat3 attitude(const VecN &z) {
        return (Eigen::AngleAxisd(z(SLIP), Vec3::UnitZ()) * Eigen::AngleAxisd(z(PITCH), Vec3::UnitY()) *
                Eigen::AngleAxisd(z(ROLL), Vec3::UnitX())).toRotationMatrix();
    }
    static VecR residual(const QpModel &m, const VecN &z, double V) {
        const Mat3 Rw = attitude(z);
        const Vec3 vb = Rw.transpose() * Vec3(V, 0.0, 0.0);
        const Wrench w = totalWrench(m, z.head<kAct>(), vb, Vec3::Zero());
        VecR r = VecR::Zero();
        r.head<3>() = Rw * w.F + Vec3(0.0, 0.0, m.mass * m.gravity);   // NED: gravity along +z
        r.segment<3>(3) = w.M / 0.1;
        int k = 6;
        for (int i = 0; i < kRot; ++i, ++k) {
            r(k) = m.eff[i] > 0.0 ? std::max(0.0, z(OM + i) - kMargin * m.hi(OM + i)) / m.hi(OM + i) : 0.0;
        }
        for (int i = 0; i < kRot; ++i) {   // small preferences: tilts near zero (elevation, azimuth), speeds low
            r(k++) = 0.02 * z(EL + i);
            r(k++) = 0.02 * z(AZ + i);
            r(k++) = 0.0;
            r(k++) = m.eff[i] > 0.0 ? 0.01 * z(OM + i) / m.hi(OM + i) : 0.0;
        }
        r(k++) = 0.02 * z(ROLL); r(k++) = 0.02 * z(PITCH); r(k++) = 0.01 * z(AIL);
        return r;
    }
    static bool valid(const VecR &r) { return r.head<3>().norm() < 0.05 && 0.1 * r.segment<3>(3).norm() < 0.01; }

    // lo/hi: actuator limits (a frozen actuator lo = hi); attitude limits as the airframe's (roll +-65 deg, pitch
    // -15..45 deg: their SciTech Table 1, the same physical limits for both controllers).
    // warm_only: only the warm start (the 5 Hz re-trim along a continuation); otherwise the warm start, a hover-like
    // start, two rolled starts and `extra` random ones.
    static Result solve(const QpModel &m, const Act &alo, const Act &ahi, double V, const Result *warm = nullptr,
                        int extra = 4, unsigned seed = 7, bool warm_only = false, const QpAttitudeBox &box = QpAttitudeBox()) {
        VecN lo, hi;
        lo.head<kAct>() = alo; hi.head<kAct>() = ahi;
        const double D = M_PI / 180.0;
        lo(ROLL) = -box.roll; hi(ROLL) = box.roll; lo(PITCH) = box.pitch_lo; hi(PITCH) = box.pitch_hi;
        lo(SLIP) = -35 * D; hi(SLIP) = 35 * D;
        std::vector<VecN> starts;
        if (warm != nullptr && warm->ok) { starts.push_back(warm->z); }
        if (warm_only && !starts.empty()) { extra = -1; }
        int n_live = 0;
        for (int i = 0; i < kRot; ++i) { n_live += m.eff[i] > 0.0 ? 1 : 0; }
        const double wh = std::sqrt(m.mass * m.gravity / std::max(1, n_live) / m.kT0);
        VecN g = VecN::Zero();
        for (int i = 0; i < kRot; ++i) { g(OM + i) = wh; g(EL + i) = -std::min(1.4, 0.08 * V); }
        if (extra >= 0) {
            starts.push_back(g);
            for (double ph : {-40.0, 40.0}) {
                VecN s = g; s(ROLL) = std::clamp(ph * D, -box.roll, box.roll);
                s(PITCH) = std::clamp(25 * D, box.pitch_lo, box.pitch_hi); starts.push_back(s);
            }
        }
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        for (int k = 0; k < extra; ++k) {
            VecN s;
            for (int i = 0; i < N; ++i) { s(i) = lo(i) + U(rng) * (hi(i) - lo(i)); }
            starts.push_back(s);
        }
        Result best;
        VecN sc;
        for (int i = 0; i < N; ++i) { sc(i) = (i < EL) ? 100.0 : 0.3; }
        for (const VecN &s0 : starts) {
            VecN z = s0.cwiseMax(lo).cwiseMin(hi);
            VecR r = residual(m, z, V);
            double cost = r.squaredNorm(), lambda = 1e-2;
            for (int it = 0; it < 150 && cost > 1e-10; ++it) {
                Eigen::Matrix<double, R, N> J;
                for (int j = 0; j < N; ++j) {
                    if (lo(j) == hi(j)) { J.col(j).setZero(); continue; }
                    VecN zp = z; const double h = (j < EL) ? 0.5 : 1e-4; zp(j) += h;
                    J.col(j) = (residual(m, zp, V) - r) / h * sc(j);
                }
                Eigen::Matrix<double, Eigen::Dynamic, N> A(R + N, N);
                Eigen::VectorXd b(R + N);
                A.topRows(R) = J;
                A.bottomRows(N) = std::sqrt(lambda) * Eigen::Matrix<double, N, N>::Identity();
                b.head(R) = -r; b.tail(N).setZero();
                const VecN dlo = (lo - z).cwiseQuotient(sc), dhi = (hi - z).cwiseQuotient(sc);
                const VecN dy = unified::solveBoxLS<N>(A, b, dlo, dhi, 1e-12, 60);
                const VecN zn = (z + dy.cwiseProduct(sc)).cwiseMax(lo).cwiseMin(hi);
                const VecR rn = residual(m, zn, V);
                if (rn.squaredNorm() < cost) { z = zn; r = rn; cost = rn.squaredNorm(); lambda = std::max(lambda * 0.3, 1e-8); }
                else { lambda *= 10.0; if (lambda > 1e8) { break; } }
            }
            Result res;
            res.z = z; res.fres = r.head<3>().norm(); res.mres = r.segment<3>(3).norm() * 0.1; res.ok = valid(r);
            res.peak = 0.0;
            for (int i = 0; i < kRot; ++i) { if (m.eff[i] > 0.0) { res.peak = std::max(res.peak, z(OM + i) / m.hi(OM + i)); } }
            const bool better = (res.ok && !best.ok) || (res.ok == best.ok && (res.ok ? res.peak < best.peak - 1e-6
                                                                                      : res.fres + res.mres < best.fres + best.mres));
            if (better) { best = res; }
        }
        return best;
    }
};

// The survivable airspeed band from the trim map (survivable_band.h's definition). Built one airspeed per call to
// step(), continuation warm starts, as the T2's map is spread over control cycles; compute() does it in one go.
struct QpBand {
    bool ready = false;
    double floor = 0.0, ceiling = 1e9;
    std::vector<char> map;   // per 1 m/s: 'x' no trim, 'o' trim, 's' trim with margin (every rotor below 85 %)
    void begin(double v_fault, double vmax = 16.0) {
        ready = false; map.clear(); prev_ = QpTrim::Result(); v_fault_ = v_fault; vmax_ = vmax;
    }
    // One airspeed of the map; true once the band is ready.
    bool step(const QpModel &m, const Act &alo, const Act &ahi) {
        if (ready) { return true; }
        const int v = static_cast<int>(map.size());
        if (v <= static_cast<int>(vmax_)) {
            const QpTrim::Result r = QpTrim::solve(m, alo, ahi, v, prev_.ok ? &prev_ : nullptr);
            map.push_back(!r.ok ? 'x' : (r.peak < 0.85 ? 's' : 'o'));
            if (r.ok) { prev_ = r; }
            if (v < static_cast<int>(vmax_)) { return false; }
        }
        finish();
        return true;
    }
    void compute(const QpModel &m, const Act &alo, const Act &ahi, double v_fault, double vmax = 16.0) {
        begin(v_fault, vmax);
        while (!step(m, alo, ahi)) {}
    }

private:
    QpTrim::Result prev_;
    double v_fault_ = 0.0, vmax_ = 16.0;
    void finish() {
        const int n = static_cast<int>(map.size());
        int k0 = std::clamp(static_cast<int>(std::lround(v_fault_)), 0, n - 1);
        if (map[k0] == 'x') {   // the nearest trimmable airspeed
            int best = -1;
            for (int d = 1; d < n && best < 0; ++d) {
                if (k0 + d < n && map[k0 + d] != 'x') { best = k0 + d; }
                else if (k0 - d >= 0 && map[k0 - d] != 'x') { best = k0 - d; }
            }
            if (best < 0) { ready = true; floor = 0.0; ceiling = 0.0; return; }
            k0 = best;
        }
        int a = k0, b = k0;
        while (a > 0 && map[a - 1] != 'x') { --a; }
        while (b < n - 1 && map[b + 1] != 'x') { ++b; }
        floor = (a == 0) ? 0.0 : 1.3 * a;
        int bs = -1;
        for (int k = a; k <= b; ++k) { if (map[k] == 's') { bs = k; } }
        ceiling = (bs >= 0) ? 0.9 * bs : 0.9 * b;
        ready = true;
    }
};

}  // namespace qp

#endif  // TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_FAULT_H
