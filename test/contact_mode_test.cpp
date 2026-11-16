// Offline checks for the observers' contact mode (unified/contact_mode.h).
//
// Geometry of the hull guard, the false-alarm rate in free flight with the guard OPEN, detection of a contact
// torque, that nothing is declared while contact is geometrically impossible, and lift-off.
// Returns non-zero if any check fails, so it can be a build test.
#include "px4_offboard_lowlevel/unified/contact_mode.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <limits>
#include <string>

using unified::ContactMode;
using unified::ContactModeConfig;

namespace {

int g_failures = 0;

void check(bool condition, const std::string &name, const std::string &detail = "") {
    std::printf("%-6s %-66s %s\n", condition ? "ok" : "FAIL", name.c_str(), detail.c_str());
    if (!condition) { ++g_failures; }
}

constexpr double kDt = 0.01;

Eigen::Matrix3d roll(double deg) {
    return Eigen::AngleAxisd(deg * M_PI / 180.0, Eigen::Vector3d::UnitX()).toRotationMatrix();
}

// Free-flight torque residual: white noise through the observer's own 3 Hz low-pass, plus a steady moment.
struct Residual {
    std::mt19937 g;
    std::normal_distribution<double> n{0.0, 1.0};
    Eigen::Vector3d lp = Eigen::Vector3d::Zero();
    Eigen::Vector3d sig, mean;
    Residual(unsigned seed, const Eigen::Vector3d &s, const Eigen::Vector3d &m) : g(seed), sig(s), mean(m) {}
    Eigen::Vector3d next() {
        const double a = 1.0 - std::exp(-kDt * 2.0 * M_PI * 3.0);
        // white input scaled so the filtered output has std sig
        const double k = std::sqrt((2.0 - a) / a);
        for (int i = 0; i < 3; ++i) { lp(i) += a * (k * sig(i) * n(g) - lp(i)); }
        return mean + lp;
    }
};

}  // namespace

int main() {
    const ContactModeConfig c;

    // ---- geometry ----
    const double h_land = 0.105;
    const double c0 = ContactMode::hullClearance(c, Eigen::Matrix3d::Identity(), h_land);
    check(std::abs(c0) < 1e-9, "level, landed height: hull clearance is zero", std::to_string(c0));
    const double c12 = ContactMode::hullClearance(c, roll(12.0), 0.326);
    check(std::abs(c12) < 0.005, "12 deg of roll: the wingtip touches at 0.326 m of body height", std::to_string(c12));
    const double c3 = ContactMode::hullClearance(c, Eigen::Matrix3d::Identity(), 3.0);
    check(std::abs(c3 - 2.895) < 1e-9, "level at 3 m: clearance 2.895 m", std::to_string(c3));

    // ---- false alarms: learn 20 s at altitude, then 10 min with the guard OPEN and a nominal residual ----
    {
        long episodes = 0, contact_cycles = 0, cycles = 0;
        for (unsigned seed = 1; seed <= 10; ++seed) {
            ContactMode M;
            Residual r(seed, Eigen::Vector3d(0.15, 0.20, 0.05), Eigen::Vector3d(0.05, -0.30, 0.02));
            for (int k = 0; k < 2000; ++k) { M.update(c, r.next(), 2.0, true, false, kDt); }
            const long e0 = M.episodes();
            for (int k = 0; k < 6000; ++k) {
                contact_cycles += M.update(c, r.next(), 0.0, true, false, kDt);
                ++cycles;
            }
            episodes += M.episodes() - e0;
        }
        check(episodes == 0, "no false contact in 10 x 60 s of nominal residual near the ground",
              std::to_string(episodes) + " episodes, " + std::to_string(contact_cycles) + "/" + std::to_string(cycles) + " cycles");
    }

    // ---- detection: a 4 N m roll contact torque near the ground ----
    {
        ContactMode M;
        Residual r(42, Eigen::Vector3d(0.15, 0.20, 0.05), Eigen::Vector3d::Zero());
        for (int k = 0; k < 2000; ++k) { M.update(c, r.next(), 2.0, true, false, kDt); }
        const Eigen::Vector3d mu = M.mean();
        int t_on = -1;
        Eigen::Vector3d step(-4.0, 0.0, 0.0), lp = Eigen::Vector3d::Zero();
        for (int k = 0; k < 100; ++k) {
            lp += (1.0 - std::exp(-kDt * 2.0 * M_PI * 3.0)) * (step - lp);   // the observer's own lag
            if (M.update(c, r.next() + lp, 0.0, true, false, kDt) && t_on < 0) { t_on = k; }
        }
        check(t_on >= 0 && t_on * kDt <= 0.10, "4 N m roll contact torque declared within 0.10 s",
              std::to_string(t_on * kDt) + " s");
        check((M.mean() - mu).norm() < 1e-12, "the free-flight mean is not updated in contact");
        int t_off = -1;
        for (int k = 0; k < 200; ++k) {
            lp += (1.0 - std::exp(-kDt * 2.0 * M_PI * 3.0)) * (Eigen::Vector3d::Zero() - lp);
            if (!M.update(c, r.next() + lp, 0.0, true, false, kDt) && t_off < 0) { t_off = k; }
        }
        check(t_off >= 0 && t_off * kDt < 0.8, "contact released once the residual is nominal again",
              std::to_string(t_off * kDt) + " s");
        ContactMode M2 = M;
        bool in = false;
        for (int k = 0; k < 10; ++k) { in = M2.update(c, Eigen::Vector3d(-4.0, 0.0, 0.0), 0.0, true, false, kDt); }
        const bool out = M2.update(c, Eigen::Vector3d(-4.0, 0.0, 0.0), 0.2, true, false, kDt);
        check(in && !out, "contact ends as soon as the hull is clear of the ground");
    }

    // ---- never while contact is geometrically impossible, whatever the residual ----
    {
        ContactMode M;
        Residual r(7, Eigen::Vector3d(0.15, 0.20, 0.05), Eigen::Vector3d::Zero());
        bool any = false;
        for (int k = 0; k < 2000; ++k) { M.update(c, r.next(), 3.0, true, false, kDt); }
        for (int k = 0; k < 500; ++k) { any |= M.update(c, Eigen::Vector3d(-8.0, 5.0, 2.0), 3.0, true, false, kDt); }
        check(!any, "a 9 N m residual at 3 m of clearance is a disturbance, never contact");
        bool stale = false;
        for (int k = 0; k < 500; ++k) { stale |= M.update(c, Eigen::Vector3d(-8.0, 5.0, 2.0), 0.0, false, false, kDt); }
        check(!stale, "no height measurement: contact mode stays out of the way");
    }

    // ---- lift-off: no free-flight statistics yet, hull on the ground ----
    {
        ContactMode M;
        const bool c_ground = M.update(c, Eigen::Vector3d(1.0, 0.0, 0.0), 0.0, true, false, kDt);
        check(c_ground, "lift-off with the hull on the ground and no statistics: contact");
        bool after = true;
        for (int k = 0; k < 10; ++k) { after = M.update(c, Eigen::Vector3d(0.1, 0.0, 0.0), 0.3, true, false, kDt); }
        check(!after && M.statTime() > 0.0, "released once the hull clears, and statistics start");
        ContactMode G;
        check(!G.update(c, Eigen::Vector3d(5.0, 0.0, 0.0), 0.0, true, true, kDt), "grounded: never contact mode");
    }

    {   // A silent beam: near the ground (inside the minimum range) or no return at all (at altitude).
        const double inf = std::numeric_limits<double>::infinity();
        unified::GroundHeight H;
        check(H.update(inf, 0.1, 12.0, 1.0, -0.145, 0.105, 0.105) == 0.0,
              "silent beam on the pad, before any return: near the ground");
        const double h2 = H.update(1.855, 0.1, 12.0, 1.0, -0.145, 2.105, 0.105);
        check(std::abs(h2 - 2.0) < 1e-9 && std::abs(H.z_ground - 0.105) < 1e-9,
              "valid return at 2 m: measured height, ground level latched", std::to_string(h2));
        check(H.update(inf, 0.1, 12.0, 1.0, -0.145, 25.0, 0.105) == 1e3,
              "silent beam at 25 m (no return): contact impossible");
        check(H.update(-inf, 0.1, 12.0, 1.0, -0.145, 25.0, 0.105) == 1e3, "the same for -inf");
        check(H.update(13.0, 0.1, 12.0, 1.0, -0.145, 14.0, 0.105) == 1e3, "reported beyond the maximum range: impossible");
        check(H.update(inf, 0.1, 12.0, 1.0, -0.145, 0.30, 0.105) == 0.0,
              "silent beam back at 0.2 m above the latched ground: near the ground");
        // The odometry height drifts by 0.3 m in the blind zone (GPS-referenced z): still near the ground.
        check(H.update(inf, 0.1, 12.0, 1.0, -0.145, 0.105 + 0.3, 0.105) == 0.0, "0.3 m of odometry drift tolerated");
        unified::GroundHeight D;   // a rangefinder that never returns anything
        check(D.update(inf, 0.1, 12.0, 1.0, -0.145, 5.0, 0.105) == 1e3,
              "dead rangefinder, 5 m above the pad level: contact impossible");
        // Terrain: the ground level follows the last valid return, not the pad.
        unified::GroundHeight T;
        T.update(3.0, 0.1, 12.0, 1.0, -0.145, 53.0, 0.0);   // 3.145 m above ground that is 49.855 m above the pad
        check(T.update(inf, 0.1, 12.0, 1.0, -0.145, 50.2, 0.0) == 0.0, "silent beam 0.35 m above raised terrain: near the ground");
    }

    std::printf("\n%s (%d failure%s)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
