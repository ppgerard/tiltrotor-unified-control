#ifndef TILTROTOR_UNIFIED_CONTROL_BOX_LS_H
#define TILTROTOR_UNIFIED_CONTROL_BOX_LS_H

// Box-constrained least squares of any (small) size:
//
//     min ||A x - b||^2 + lambda ||x||^2     s.t.  lo <= x <= hi
//
// Primal active-set method on the convex QP  min 1/2 x'Hx - g'x:
//   from a feasible x, solve the equality-constrained problem on the free
//   variables; step toward that optimum only until the first bound is hit
//   (ratio test) and pin it; once the free optimum is feasible, release the
//   pinned variable whose multiplier has the wrong sign. Every step decreases
//   the cost, so it terminates, and the pass cap keeps it bounded-time inside
//   a control loop (the iterate is feasible at every pass, so stopping early
//   still returns a usable, improved point).

#include <algorithm>
#include <limits>
#include <vector>

#include <eigen3/Eigen/Eigen>

namespace unified {

template <int N>
Eigen::Matrix<double, N, 1> solveBoxLS(const Eigen::Matrix<double, Eigen::Dynamic, N> &A,
                                       const Eigen::VectorXd &b,
                                       const Eigen::Matrix<double, N, 1> &lo,
                                       const Eigen::Matrix<double, N, 1> &hi,
                                       double lambda = 1e-9, int max_passes = 40) {
    using VecN = Eigen::Matrix<double, N, 1>;
    using MatN = Eigen::Matrix<double, N, N>;
    const MatN H = A.transpose() * A + lambda * MatN::Identity();
    const VecN g = A.transpose() * b;
    VecN x = VecN::Zero().cwiseMax(lo).cwiseMin(hi);
    std::vector<int> state(N, 0);   // 0 free, -1 pinned at lo, +1 pinned at hi
    for (int i = 0; i < N; ++i) {
        if (x(i) <= lo(i)) { state[i] = -1; }
        else if (x(i) >= hi(i)) { state[i] = 1; }
    }
    for (int pass = 0; pass < max_passes; ++pass) {
        // Free-set optimum with the pinned variables held.
        std::vector<int> fr;
        for (int i = 0; i < N; ++i) { if (state[i] == 0) { fr.push_back(i); } }
        VecN target = x;
        if (!fr.empty()) {
            const int nf = static_cast<int>(fr.size());
            Eigen::MatrixXd Hf(nf, nf);
            Eigen::VectorXd gf(nf);
            for (int a = 0; a < nf; ++a) {
                gf(a) = g(fr[a]);
                for (int c = 0; c < N; ++c) {
                    if (state[c] != 0) { gf(a) -= H(fr[a], c) * x(c); }
                }
                for (int d = 0; d < nf; ++d) { Hf(a, d) = H(fr[a], fr[d]); }
            }
            const Eigen::VectorXd xf = Hf.ldlt().solve(gf);
            if (!xf.allFinite()) { break; }
            for (int a = 0; a < nf; ++a) { target(fr[a]) = xf(a); }
        }
        // Ratio test: go toward the target until the first bound.
        double t = 1.0;
        int block = -1;
        for (int i : fr) {
            const double d = target(i) - x(i);
            if (d > 0.0 && target(i) > hi(i)) {
                const double ti = (hi(i) - x(i)) / d;
                if (ti < t) { t = ti; block = i; }
            } else if (d < 0.0 && target(i) < lo(i)) {
                const double ti = (lo(i) - x(i)) / d;
                if (ti < t) { t = ti; block = i; }
            }
        }
        t = std::max(0.0, t);
        x += t * (target - x);
        x = x.cwiseMax(lo).cwiseMin(hi);
        if (block >= 0) {
            state[block] = (target(block) > hi(block)) ? 1 : -1;
            x(block) = (state[block] == 1) ? hi(block) : lo(block);
            continue;
        }
        // Free optimum reached and feasible: check the pinned multipliers.
        const VecN grad = H * x - g;   // gradient of 1/2 x'Hx - g'x
        int release = -1;
        double worst = 1e-12;
        for (int i = 0; i < N; ++i) {
            // at lo the cost must not decrease by going up: grad >= 0
            if (state[i] == -1 && -grad(i) > worst) { worst = -grad(i); release = i; }
            // at hi the cost must not decrease by going down: grad <= 0
            if (state[i] == 1 && grad(i) > worst) { worst = grad(i); release = i; }
        }
        if (release < 0) { break; }
        state[release] = 0;
    }
    return x;
}

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_BOX_LS_H
