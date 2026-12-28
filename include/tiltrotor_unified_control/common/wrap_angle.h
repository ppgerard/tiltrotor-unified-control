#pragma once
#include <cmath>

namespace unified {
// Angle in [-pi, pi]. A diverged state (an angle of 1e9 rad, or infinite) is reduced first: on it the loops below would not end and
// the process would hang. Up to 4 pi, the loops alone, two turns at most. Not a number for an infinite angle.
inline double wrapAngle(double a) {
    if (std::abs(a) > 4.0 * M_PI) { a = std::remainder(a, 2.0 * M_PI); }
    while (a > M_PI) { a -= 2.0 * M_PI; }
    while (a < -M_PI) { a += 2.0 * M_PI; }
    return a;
}
}  // namespace unified
