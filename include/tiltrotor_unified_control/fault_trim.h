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
// and 0.01 N m. ROS-free; ~1 ms per solve that finds a trim, up to ~10 ms when
// none exists (every start runs its iterations out). TrimJob is the same solve,
// resumable: it advances by a budget of residual evaluations per call, so a
// controller can bound the work it does in one cycle.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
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

    // Trim at airspeed V with the given actuator limits. `warm` (if valid) is
    // tried first; then a hover-like and a conversion-like start; then `extra`
    // random starts. The TrimJob below run with an unlimited budget.
    static Result solve(const VehicleModel &m, const Act &act_lo, const Act &act_hi, double V,
                        const Result *warm = nullptr, int extra = 0, unsigned seed = 7);
};

// FaultTrim::solve, resumable. advance() spends at most `budget` residual evaluations (one Levenberg-Marquardt
// iteration costs N + 1, a start 1) and returns true when the solve is complete; the arithmetic, and therefore the
// result, is the same however the work is split.
class TrimJob {
public:
    using VecN = FaultTrim::VecN;
    using Vec9 = FaultTrim::Vec9;
    static constexpr int N = FaultTrim::N;
    static constexpr long kIterationCost = N + 1;
    static constexpr int kMaxIter = 200;

    void start(const VehicleModel &m, const Act &act_lo, const Act &act_hi, double V,
               const FaultTrim::Result *warm = nullptr, int extra = 0, unsigned seed = 7) {
        m_ = m; V_ = V;
        FaultTrim::bounds(act_lo, act_hi, lo_, hi_);
        starts_.clear();
        if (warm != nullptr && warm->ok) { starts_.push_back(warm->z); }
        const double k_max = std::max({m.rotors[0].k, m.rotors[1].k, m.rotors[2].k, 1e-9});
        const double w_h = std::sqrt(m.mass * m.gravity / 3.0 / k_max);
        VecN g = VecN::Zero();
        g.head<3>().setConstant(w_h);
        starts_.push_back(g);
        g(FaultTrim::CHI0V) = g(FaultTrim::CHI1V) = std::min(1.4, 0.08 * V);
        g.head<3>().setConstant(std::max(400.0, w_h * (1.0 - 0.03 * V)));
        starts_.push_back(g);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        for (int k = 0; k < extra; ++k) {
            VecN r;
            for (int i = 0; i < N; ++i) { r(i) = lo_(i) + U(rng) * (hi_(i) - lo_(i)); }
            starts_.push_back(r);
        }
        best_ = FaultTrim::Result(); best_peak_ = 1e9;
        si_ = 0; in_solve_ = false; running_ = true; evals_ = 0;
    }
    // Stop a start that has stagnated without a trim: its cost improved by less than `rel` over the last `window`
    // iterations (an airspeed with no trim otherwise runs every start to the iteration limit). window 0: never.
    void setStagnation(int window, double rel) { stag_w_ = std::clamp(window, 0, kMaxIter); stag_rel_ = rel; }
    // Advances the solve; returns true when it is complete (result() is then valid). `budget` is decremented by the
    // evaluations spent; with less than one iteration's worth left, the call returns and the solve resumes later.
    bool advance(long &budget) {
        while (running_) {
            if (!in_solve_) {
                if (si_ >= starts_.size()) { running_ = false; break; }
                if (budget < 1) { return false; }
                z_ = starts_[si_].cwiseMax(lo_).cwiseMin(hi_);
                r_ = FaultTrim::residual(m_, z_, V_); spend(budget, 1);
                cost_ = r_.squaredNorm(); lambda_ = 1e-2; it_ = 0; stopped_ = false; in_solve_ = true;
                costs_[0] = cost_;
            }
            if (it_ < kMaxIter && cost_ > 1e-10 && !stopped_) {
                if (budget < kIterationCost) { return false; }
                iterate(); spend(budget, kIterationCost);
                continue;
            }
            finishStart();
        }
        return true;
    }
    bool running() const { return running_; }
    const FaultTrim::Result &result() const { return best_; }
    long evaluations() const { return evals_; }

private:
    void spend(long &budget, long n) { budget -= n; evals_ += n; }
    void iterate() {
        VecN scale;
        scale << 1000, 1000, 1000, 1, 1, 1, 1, 1, 1, 1, 1;
        Eigen::Matrix<double, 9, N> J;
        for (int j = 0; j < N; ++j) {
            const double h = (j <= FaultTrim::W2V) ? 0.5 : 1e-4;
            VecN zp = z_;
            zp(j) += h;
            J.col(j) = (FaultTrim::residual(m_, zp, V_) - r_) / h * scale(j);
        }
        Eigen::Matrix<double, Eigen::Dynamic, N> A(9 + N, N);
        Eigen::VectorXd b(9 + N);
        A.topRows(9) = J;
        A.bottomRows(N) = std::sqrt(lambda_) * Eigen::Matrix<double, N, N>::Identity();
        b.head(9) = -r_;
        b.tail(N).setZero();
        const VecN dlo = (lo_ - z_).cwiseQuotient(scale), dhi = (hi_ - z_).cwiseQuotient(scale);
        const VecN dy = solveBoxLS<N>(A, b, dlo, dhi, 1e-12, 60);
        const VecN zn = (z_ + dy.cwiseProduct(scale)).cwiseMax(lo_).cwiseMin(hi_);
        const Vec9 rn = FaultTrim::residual(m_, zn, V_);
        if (rn.squaredNorm() < cost_) {
            z_ = zn; r_ = rn; cost_ = rn.squaredNorm();
            lambda_ = std::max(lambda_ * 0.3, 1e-8);
            ++it_;
        } else {
            lambda_ *= 10.0;
            if (lambda_ > 1e8) { stopped_ = true; } else { ++it_; }
        }
        if (!stopped_ && it_ <= kMaxIter) {
            costs_[it_] = cost_;
            const bool valid = r_.head<3>().norm() < 0.05 && 0.1 * r_.segment<3>(3).norm() < 0.01;
            if (stag_w_ > 0 && it_ >= stag_w_ && !valid && cost_ > (1.0 - stag_rel_) * costs_[it_ - stag_w_]) { stopped_ = true; }
        }
    }
    // One start is complete: keep the valid trim with the most rotor margin; otherwise the closest miss.
    void finishStart() {
        FaultTrim::Result t;
        t.z = z_;
        t.fres = r_.head<3>().norm();
        t.mres = 0.1 * r_.segment<3>(3).norm();
        t.ok = t.fres < 0.05 && t.mres < 0.01;
        double peak = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (m_.rotors[i].k > 0.0) { peak = std::max(peak, t.z(i) / m_.rotors[i].w_max); }
        }
        const bool better = t.ok ? (!best_.ok || peak < best_peak_ - 1e-3)
                                 : (!best_.ok && t.fres + 10 * t.mres < best_.fres + 10 * best_.mres);
        if (better) { best_ = t; best_peak_ = peak; }
        in_solve_ = false; ++si_;
        if (best_.ok && best_peak_ < FaultTrim::kMarginStart) { running_ = false; }
    }

    VehicleModel m_;
    VecN lo_ = VecN::Zero(), hi_ = VecN::Zero(), z_ = VecN::Zero();
    Vec9 r_ = Vec9::Zero();
    double V_ = 0.0, cost_ = 0.0, lambda_ = 1e-2, best_peak_ = 1e9;
    std::vector<VecN> starts_;
    std::size_t si_ = 0;
    int it_ = 0;
    bool in_solve_ = false, stopped_ = false, running_ = false;
    long evals_ = 0;
    FaultTrim::Result best_;
    int stag_w_ = 0;
    double stag_rel_ = 0.0;
    std::array<double, kMaxIter + 1> costs_{};
};

inline FaultTrim::Result FaultTrim::solve(const VehicleModel &m, const Act &act_lo, const Act &act_hi, double V,
                                          const Result *warm, int extra, unsigned seed) {
    TrimJob job;
    job.start(m, act_lo, act_hi, V, warm, extra, seed);
    long budget = std::numeric_limits<long>::max();
    job.advance(budget);
    return job.result();
}

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_FAULT_TRIM_H
