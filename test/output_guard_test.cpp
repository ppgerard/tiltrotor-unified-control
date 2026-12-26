// CommandGuard, TakeoverLatch and checkServoIndices (output_guard.h).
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
