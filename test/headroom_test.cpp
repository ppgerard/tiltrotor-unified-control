// Offline checks for the calibrated fast-channel headroom (unified/headroom.h).
//
//   ./headroom_test
//
// The property the design rests on: with the plan placed ON its margin and the
// deviations drawn from a heavy-tailed, time-correlated process (no Gaussian
// assumption anywhere), the long-run violation rate converges to eps (two-sided
// calibration) or stays below it (one-sided, kappa floored at the Gaussian quantile).
// Returns non-zero if any check fails, so it can be a build test.

#include "px4_offboard_lowlevel/unified/headroom.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>

using unified::Headroom;
using unified::HeadroomConfig;

namespace {

int g_failures = 0;

void check(bool condition, const std::string &name, const std::string &detail = "") {
    std::printf("%-6s %-66s %s\n", condition ? "ok" : "FAIL", name.c_str(), detail.c_str());
    if (!condition) { ++g_failures; }
}

constexpr double kDt = 0.01;
constexpr double kBack = -7.0 * M_PI / 180.0;
constexpr double kTmax = 50.0;

// Student-t(nu) via the ratio of a normal and a chi-square.
double studentT(std::mt19937 &g, double nu) {
    std::normal_distribution<double> N(0.0, 1.0);
    std::chi_squared_distribution<double> C(nu);
    return N(g) / std::sqrt(C(g) / nu);
}

// Plan placed exactly at the up-margin each cycle; deviations along body z only.
// Returns the long-run violation rate of the up constraint; kappa range out.
double runOnMargin(const HeadroomConfig &c, int steps, double rho, double nu, double scale, unsigned seed,
                   double *kmin_seen, double *kmax_seen) {
    Headroom H;
    H.configure(c);
    std::mt19937 g(seed);
    double dz = 0.0;
    Eigen::Vector2d F_plan(5.0, 2.0);
    *kmin_seen = 1e9; *kmax_seen = -1e9;
    long viol = 0, n = 0;
    for (int k = 0; k < steps; ++k) {
        const double m = H.margin(Headroom::kUp, F_plan, kBack);
        F_plan = Eigen::Vector2d(5.0, std::max(m, 1e-3));
        dz = rho * dz + std::sqrt(1.0 - rho * rho) * scale * studentT(g, nu);
        H.update(F_plan, F_plan + Eigen::Vector2d(0.0, dz), kBack, kTmax, kDt);
        if (k > steps / 10) {   // after a burn-in
            ++n;
            if (H.violated(Headroom::kUp)) { ++viol; }
            *kmin_seen = std::min(*kmin_seen, H.kappa(Headroom::kUp));
            *kmax_seen = std::max(*kmax_seen, H.kappa(Headroom::kUp));
        }
    }
    return static_cast<double>(viol) / std::max(1L, n);
}

}  // namespace

int main() {
    std::printf("\n=== calibrated headroom ===\n\n");

    // 1. Quantiles.
    check(std::abs(Headroom::gaussQuantile(0.99) - 2.3263479) < 1e-6, "Gaussian quantile z_0.99",
          std::to_string(Headroom::gaussQuantile(0.99)));
    check(std::abs(Headroom::gaussQuantile(0.5)) < 1e-9, "Gaussian quantile z_0.5 = 0");
    check(std::abs(Headroom::gaussQuantile(0.01) + Headroom::gaussQuantile(0.99)) < 1e-9, "quantile symmetry");

    // 2. Envelope geometry (body x-z, inward normals).
    {
        const Eigen::Vector2d up(0.0, 5.0), vert(0.0, 10.0), back(-2.0, 10.0), big(0.0, 40.0);
        check(std::abs(Headroom::distance(Headroom::kUp, up, kBack, kTmax) - 5.0) < 1e-12, "up distance");
        check(Headroom::distance(Headroom::kBack, vert, kBack, kTmax) > 0.0, "vertical thrust is forward of a -7 deg stop");
        check(Headroom::distance(Headroom::kBack, back, kBack, kTmax) < 0.0, "11 deg backward thrust violates the stop");
        check(std::abs(Headroom::distance(Headroom::kMax, big, kBack, kTmax) - 10.0) < 1e-12, "thrust-bound distance");
        const Eigen::Vector2d n = Headroom::normal(Headroom::kMax, big, kBack);
        check(n.y() < 0.0 && std::abs(n.norm() - 1.0) < 1e-12, "thrust-bound normal points inward");
        // A step along the inward normal increases the distance, for all three.
        for (int i = 0; i < 3; ++i) {
            const Eigen::Vector2d F(3.0, 20.0);
            const Eigen::Vector2d ni = Headroom::normal(i, F, kBack);
            const double d0 = Headroom::distance(i, F, kBack, kTmax), d1 = Headroom::distance(i, F + 0.01 * ni, kBack, kTmax);
            check(d1 > d0, "inward normal increases distance, constraint " + std::to_string(i));
        }
    }

    // 3. Mode 0 (legacy reserve) contributes no margin.
    {
        HeadroomConfig c; c.mode = 0;
        Headroom H; H.configure(c);
        H.update(Eigen::Vector2d(1, 20), Eigen::Vector2d(-3, 15), kBack, kTmax, kDt);
        check(H.margin(Headroom::kUp, Eigen::Vector2d(1, 20), kBack) == 0.0, "mode 0: zero margin");
    }

    // 4. Two-sided calibration under heavy tails and correlation: rate -> eps.
    {
        HeadroomConfig c; c.mode = 2; c.eps = 0.01; c.kappa_min = 0.0; c.kappa_max = 20.0; c.gamma = 0.05;
        c.tau_cov = 2.0; c.margin_max = 1e3;
        double klo, khi;
        const double r1 = runOnMargin(c, 400000, 0.9, 3.0, 1.0, 7, &klo, &khi);
        check(std::abs(r1 - 0.01) < 0.0015, "ACI: t(3), rho 0.9 -> violation rate eps", std::to_string(r1));
        check(khi < c.kappa_max, "ACI: kappa never reached its upper clip", std::to_string(khi));
        const double r2 = runOnMargin(c, 400000, 0.98, 2.5, 3.0, 11, &klo, &khi);
        check(std::abs(r2 - 0.01) < 0.0025, "ACI: t(2.5), rho 0.98, scale 3 -> violation rate eps", std::to_string(r2));
        HeadroomConfig c5 = c; c5.eps = 0.05;
        const double r5 = runOnMargin(c5, 400000, 0.9, 3.0, 1.0, 13, &klo, &khi);
        check(std::abs(r5 - 0.05) < 0.004, "ACI: eps 0.05 is met as well", std::to_string(r5));
    }

    // 5. Gaussian scale without calibration is NOT calibrated under heavy tails --
    //    the reason the calibration exists.
    {
        HeadroomConfig c; c.mode = 1; c.eps = 0.01; c.tau_cov = 2.0; c.margin_max = 1e3;
        c.kappa_min = 0.0; c.kappa_max = 20.0;
        double klo, khi;
        const double r = runOnMargin(c, 400000, 0.9, 2.5, 1.0, 17, &klo, &khi);
        check(std::abs(r - 0.01) > 0.002, "fixed Gaussian kappa misses eps under t(2.5)", std::to_string(r));
    }

    // 6. One-sided (kappa floored at z_{1-eps}): never below the Gaussian margin,
    //    rate at most eps in the long run.
    {
        HeadroomConfig c; c.mode = 2; c.eps = 0.01; c.kappa_min = Headroom::gaussQuantile(0.99);
        c.kappa_max = 20.0; c.gamma = 0.05; c.tau_cov = 2.0; c.margin_max = 1e3;
        double klo, khi;
        const double r = runOnMargin(c, 400000, 0.9, 3.0, 1.0, 19, &klo, &khi);
        check(r <= 0.0115, "one-sided ACI: rate <= eps under t(3)", std::to_string(r));
        check(klo >= c.kappa_min - 1e-12, "one-sided ACI: kappa never below z_0.99", std::to_string(klo));
        // Light tails (Gaussian, i.i.d.): the floor binds and the rate is BELOW eps.
        const double rg = runOnMargin(c, 400000, 0.0, 200.0, 1.0, 23, &klo, &khi);
        check(rg <= 0.0115, "one-sided ACI: rate <= eps under Gaussian noise", std::to_string(rg));
    }

    // 7. A plan already outside the envelope is not a headroom failure: no count, no kappa change.
    {
        HeadroomConfig c; c.mode = 2;
        Headroom H; H.configure(c);
        const double k0 = H.kappa(Headroom::kBack);
        for (int k = 0; k < 100; ++k) {
            H.update(Eigen::Vector2d(-5.0, 10.0), Eigen::Vector2d(-8.0, 10.0), kBack, kTmax, kDt);
        }
        check(H.planOkCount() == 0 && H.violationCount(Headroom::kBack) == 0, "infeasible plan: not counted");
        check(H.kappa(Headroom::kBack) == k0, "infeasible plan: kappa unchanged");
    }

    // 8. Margins are clamped.
    {
        HeadroomConfig c; c.mode = 2; c.margin_max = 3.0;
        Headroom H; H.configure(c);
        for (int k = 0; k < 2000; ++k) {
            H.update(Eigen::Vector2d(5.0, 20.0), Eigen::Vector2d(5.0, 20.0 + ((k % 2) ? 30.0 : -30.0)), kBack, kTmax, kDt);
        }
        check(H.margin(Headroom::kUp, Eigen::Vector2d(5.0, 20.0), kBack) <= 3.0 + 1e-12, "margin clamp");
    }

    std::printf("\n%s (%d failure%s)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
