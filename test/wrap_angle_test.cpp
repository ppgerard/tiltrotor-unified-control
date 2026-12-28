// wrapAngle (common/wrap_angle.h): the same bits as the loop it replaces on every angle met in flight, and an end on the others.
// Then the control law itself on a diverged heading: it returns, and CommandGuard never lets a non-finite command through.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

#include "tiltrotor_unified_control/common/wrap_angle.h"
#include "tiltrotor_unified_control/output_guard.h"
#include "tiltrotor_unified_control/unified_controller.h"

static int failures = 0;
static void check(bool ok, const char *what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) { ++failures; }
}
static double loop(double a) { while (a > M_PI) { a -= 2.0 * M_PI; } while (a < -M_PI) { a += 2.0 * M_PI; } return a; }
static bool same(double a) { const double x = unified::wrapAngle(a), y = loop(a); return std::memcmp(&x, &y, sizeof x) == 0; }

int main() {
    using namespace unified;
    const double inf = std::numeric_limits<double>::infinity();
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> four_pi(-4.0 * M_PI, 4.0 * M_PI), wide(-1e3, 1e3);
    long different = 0;
    for (int i = 0; i < 20000000; ++i) { different += !same(four_pi(rng)); }
    for (double a : {0.0, -0.0, M_PI, -M_PI, std::nextafter(M_PI, 4.0), std::nextafter(-M_PI, -4.0), 2.0 * M_PI, -2.0 * M_PI, 3.0 * M_PI, -3.0 * M_PI, 4.0 * M_PI, -4.0 * M_PI, 1e-300}) { different += !same(a); }
    check(different == 0, "2e7 angles up to 4 pi and the edges: the same bits as the loop");
    double worst = 0.0;
    for (int i = 0; i < 1000000; ++i) { const double a = wide(rng); worst = std::max(worst, std::abs(std::remainder(wrapAngle(a) - loop(a), 2.0 * M_PI))); }
    check(worst < 1e-11, "up to 1000 rad: the same angle to 1e-11 rad");
    check(std::abs(wrapAngle(-3e9)) <= M_PI && std::abs(wrapAngle(1e300)) <= M_PI, "diverged angles come back into [-pi, pi]");
    check(std::isnan(wrapAngle(inf)) && std::isnan(wrapAngle(-inf)) && std::isnan(wrapAngle(std::nan(""))), "infinity and NaN give NaN");

    for (double psi : {-3e9, 1e300, inf}) {
        UnifiedController c;
        c.configure(UnifiedConfig());
        CommandGuard g;
        const Vec3 hover(0.0, 0.0, 9.81), zero = Vec3::Zero();
        bool published = true;
        double slowest = 0.0;
        for (int k = 0; k < 300; ++k) {      // 1 s of hover, 1 s with the diverged heading, 1 s of hover again
            c.setState(zero, zero, Mat3::Identity(), zero);
            c.setImu(hover, zero, true);
            c.setReference(zero, zero, zero, k >= 100 && k < 200 ? psi : 0.0);
            const auto t0 = std::chrono::steady_clock::now();
            const Act &u = g.filter(c.update());
            slowest = std::max(slowest, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            published = published && u.allFinite();
            if (g.restart()) { c.reset(u); }
        }
        std::printf("      heading %g: slowest cycle %.2f ms, bad cycles at the end %d\n", psi, 1e3 * slowest, g.badCycles());
        check(slowest < 0.1, "the law returns in every cycle");
        check(published, "no non-finite command passes");
        check(g.badCycles() == 0, "finite commands again once the heading is back");
    }
    std::printf("%d failures\n", failures);
    return failures ? 1 : 0;
}
