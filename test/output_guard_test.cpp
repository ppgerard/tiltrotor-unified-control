// CommandGuard, TakeoverLatch, judge, EngageBlend, HoverCommands and checkServoIndices (output_guard.h).
#include <cmath>
#include <cstdio>
#include <limits>

#include "tiltrotor_unified_control/output_guard.h"

static int failures = 0;
static void check(bool ok, const char *what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) { ++failures; }
}
static bool accepted(const std::vector<unified::ServoIndex> &s) {
    try { unified::checkServoIndices(s, 8); return true; } catch (const std::invalid_argument &) { return false; }
}

int main() {
    using unified::Act;
    unified::CommandGuard g;
    const Act hover = Act::Constant(0.1);
    Act bad = hover;
    bad(2) = std::nan("");
    g.reset(hover);
    check(g.filter(bad) == hover, "a NaN right after engagement gives the engagement command, not zero");
    const Act u = Act::Constant(0.3);
    check(g.filter(u) == u && g.badCycles() == 0, "a finite command passes unchanged and clears the count");
    check(g.filter(bad) == u && !g.restart() && !g.lost(), "1st bad cycle: last command held");
    bad(2) = std::numeric_limits<double>::infinity();
    g.filter(bad); g.filter(bad);
    check(g.last() == u && g.restart() && !g.lost(), "3rd bad cycle (infinity counts): the law must restart");
    for (int i = 0; i < 6; ++i) { g.filter(bad); }
    check(!g.lost(), "9th bad cycle: still commanding");
    g.filter(bad);
    check(g.lost() && g.last() == u, "10th bad cycle: lost");
    g.filter(hover);
    check(!g.lost() && !g.restart() && g.last() == hover, "a finite command recovers");

    unified::TakeoverLatch off, l;
    check(!off.update(100.0, 0.0), "latch off by default");
    check(!l.update(0.7, 0.8), "a loss shorter than the limit does not latch");
    check(l.update(0.9, 0.8), "a longer loss latches");
    check(l.update(0.0, 0.8), "still latched when the odometry returns");
    l.onPilotMode(true);
    check(l.latched(), "still latched while the pilot's mode is offboard");
    l.onPilotMode(false);
    check(!l.latched() && !l.update(0.0, 0.8), "released once the pilot asks for another mode");

    // 16 m/s, the last reference 0.3 s old: it has moved on by 4.8 m, and by nothing when messages are on time.
    using unified::judge;
    using unified::Measurements;
    check(judge(5.0, 5.0, 0.0, 0.0) == Measurements::Use, "both limits off by default: always used");
    check(judge(0.2, 0.2, 0.0, 0.3) == Measurements::Use, "no hold: as before, used up to the loss");
    check(judge(0.31, 0.0, 0.0, 0.3) == Measurements::Lost, "no hold: lost after the limit");
    check(judge(0.05, 0.05, 0.06, 0.25) == Measurements::Use, "both recent: used");
    check(judge(0.07, 0.01, 0.06, 0.25) == Measurements::Hold, "late odometry: held");
    check(judge(0.01, 0.07, 0.06, 0.25) == Measurements::Hold, "late IMU: held");
    check(judge(0.01, 0.30, 0.06, 0.25) == Measurements::Use, "an IMU that stays silent does not hold for ever");
    check(judge(0.26, 0.26, 0.06, 0.25) == Measurements::Lost, "both gone: lost");

    {   // the pad 1 m to the side, the guidance sending its centre and 1 m/s towards it at once; engaged at 0.3 m/s
        const unified::Vec3 p0(1.0, 0.0, 5.0), v0(0.0, 0.3, 0.0);
        unified::EngageBlend b, b0;
        b.start(p0, v0, 3.0, 2.0);
        unified::Vec3 p = p0, v, a, last = p0;
        double psi = 0.0, a_max = 0.0, jump = 0.0, slip = 0.0;
        for (int i = 0; i < 230; ++i) {
            p = unified::Vec3(0, 0, 5); v.setZero(); a.setZero(); psi = -3.0;
            b.apply(p, v, a, psi, 0.01);
            if (i == 0) { check((p - p0).norm() < 1e-12 && (v - v0).norm() < 1e-12 && std::abs(psi - 3.0) < 1e-12, "blend: starts at the vehicle's own state"); }
            a_max = std::max(a_max, a.norm()); jump = std::max(jump, (p - last).norm());
            if (i > 0) { slip = std::max(slip, ((p - last) / 0.01 - v).norm()); }
            last = p;
        }
        check(a_max < 1.7 && jump < 0.011, "blend: 1 m in 2 s stays under 1.7 m/s2 (10 deg), no step");
        check(slip < 0.02, "blend: the speed is the derivative of the position");
        check(p == unified::Vec3(0, 0, 5) && v.norm() == 0.0 && psi == -3.0 && !b.running(), "blend: then the reference exactly as given");
        p = unified::Vec3(0, 0, 5); b0.apply(p, v, a, psi, 0.01);
        check(p == unified::Vec3(0, 0, 5) && !b0.running(), "blend: off by default");
    }

    {
        unified::HoverCommands h;
        const float nan = std::nanf("1"), m[3] = {0.59f, 0.60f, 0.63f}, bad[3] = {0.59f, nan, 0.63f};
        const float s[8] = {0.1f, nan, 0.0f, 0.0f, -0.86f, -0.84f, nan, nan};
        for (int i = 0; i < 49; ++i) { h.onMotors(m, 0.01 * i); h.onServos(s, 0.01 * i); }
        check(!h.fresh(0.49), "PX4 commands: not used before half a second of them");
        for (int i = 49; i < 60; ++i) { h.onMotors(m, 0.01 * i); h.onServos(s, 0.01 * i); }
        check(h.fresh(0.6) && !h.fresh(0.95), "PX4 commands: used while recent only");
        check(std::abs(h.motors[2] - 0.63) < 1e-6 && std::abs(h.servos[4] + 0.86) < 1e-6 && h.servos[1] == 0.0, "PX4 commands: the values, 0 for an absent channel");
        h.onMotors(bad, 0.61);
        check(!h.fresh(0.62), "PX4 commands: not used after a motor without a value");
    }

    {
        unified::DescentStop d;
        bool any = false;
        for (int i = 0; i < 30; ++i) { any = any || d.update(0.0, -0.56, 0.5, 0.01); }
        check(!any, "contact: refused while the body has not started down (handover close to the ground)");
        for (int i = 0; i < 100; ++i) { any = any || d.update(-0.55, -0.6, 0.5, 0.01); }
        check(!any, "contact: refused while the body follows the descent");
        check(d.update(-0.2, -0.6, 0.5, 0.01), "contact: accepted when the descent is stopped");
        for (int i = 0; i < 60; ++i) { d.update(0.0, -0.6, 0.5, 0.01); }
        check(!d.update(0.0, -0.6, 0.5, 0.01), "contact: a descent of long ago does not count");
        d.reset(); check(!d.update(0.0, -0.6, 0.5, 0.01) && d.update(0.0, -0.6, 0.0, 0.01), "contact: any one counts with ratio 0 (default)");
    }

    unified::ReferenceCoast c, c0;
    double x = 0.0, x0 = 0.0;
    for (int i = 1; i <= 30; ++i) { x += 16.0 * c.advance(0.01 * i, 0.01, 0.05); x0 += 16.0 * c0.advance(0.01 * i, 0.01, 0.0); }
    check(std::abs(x - 4.8) < 1e-6 && x0 == 0.0, "a late reference moves on by speed x age; off by default");
    check(c.advance(0.01, 0.01, 0.05) == 0.0, "a new message stops it");
    check(std::abs(c.advance(0.06, 0.01, 0.05) - 0.06) < 1e-12, "late again: the whole age once more");

    check(accepted({{"tilt0", 4, true}, {"tilt1", 5, true}, {"ail_l", 0, false}, {"ail_r", 1, false}, {"elev", 2, false},
                    {"rud", 3, false}}), "simulator mapping accepted");
    check(accepted({{"tilt0", 3, true}, {"tilt1", 4, true}, {"ail_l", 0, false}, {"ail_r", -1, false}, {"elev", 1, false},
                    {"rud", 2, false}}), "vehicle mapping accepted (one aileron channel)");
    check(accepted({{"ail_r", -1, false}, {"rud", -1, false}}), "two absent surfaces do not clash");
    check(!accepted({{"tilt0", -1, true}}), "absent tilt servo refused");
    check(!accepted({{"tilt0", 8, true}}), "index past the message refused");
    check(!accepted({{"elev", -2, false}}), "index under -1 refused");
    check(!accepted({{"tilt0", 4, true}, {"tilt1", 4, true}}), "shared servo refused");
    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
