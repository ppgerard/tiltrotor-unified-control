#ifndef TILTROTOR_UNIFIED_CONTROL_OUTPUT_GUARD_H
#define TILTROTOR_UNIFIED_CONTROL_OUTPUT_GUARD_H

// Last checks between the control law, the link and the actuators (ROS-free, test/output_guard_test.cpp).

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tiltrotor_unified_control/vehicle_model.h"

namespace unified {

// A non-finite command never reaches the actuators: the last finite one is held. From the 3rd cycle in a row the law
// must restart from it (a NaN stays in its states); from the 10th (0.1 s) the caller stops commanding, so that the
// autopilot's offboard-loss failsafe takes over.
class CommandGuard {
public:
    static constexpr int kRestartCycles = 3, kLostCycles = 10;
    void reset(const Act &u) { last_ = u; bad_ = 0; }
    const Act &filter(const Act &u) {
        if (u.allFinite()) { last_ = u; bad_ = 0; } else { ++bad_; }
        return last_;
    }
    int badCycles() const { return bad_; }
    bool restart() const { return bad_ >= kRestartCycles; }
    bool lost() const { return bad_ >= kLostCycles; }
    const Act &last() const { return last_; }

private:
    Act last_ = Act::Zero();
    int bad_ = 0;
};

// After a long loss of the odometry PX4 has taken over, but it keeps "offboard" as the mode the pilot asked for and goes
// back to it by itself when the commands return: a flapping link would hand the aircraft back again and again, to a
// controller whose states are seconds old. Latched from `limit` seconds without odometry, released only by a status
// message saying that the pilot asks for another mode. limit <= 0: never latches.
class TakeoverLatch {
public:
    bool update(double stale_s, double limit) {
        if (limit > 0.0 && stale_s > limit) { latched_ = true; }
        return latched_;
    }
    void onPilotMode(bool offboard) { if (!offboard) { latched_ = false; } }
    bool latched() const { return latched_; }

private:
    bool latched_ = false;
};

// What to do with measurements of this age (s). The law is incremental: run on a measurement that no longer moves, it adds
// the same increment every cycle (SITL, 26 Dec, link cut in 6 m/s: 17 to 76 deg of lean before PX4 took over). So the last
// command is held from `hold` on, and the odometry counts as lost from `lost` on. An IMU that stays silent is a case of its
// own (the law then flies without it, accel_fresh): it only holds up to `lost`. hold or lost <= 0: that step is off.
enum class Measurements { Use, Hold, Lost };
inline Measurements judge(double odom_age, double imu_age, double hold, double lost) {
    if (lost > 0.0 && odom_age > lost) { return Measurements::Lost; }
    if (hold <= 0.0) { return Measurements::Use; }
    return odom_age > hold || (imu_age > hold && imu_age <= lost) ? Measurements::Hold : Measurements::Use;
}

// A late reference moves on at its last velocity. Held still, it falls behind by speed x age: 5 m at 16 m/s before the
// loss is declared at 0.3 s, and the law brakes for an error that does not exist. Returns the time by which to move the
// stored reference in this cycle: its whole age when it becomes late, then one period. after <= 0: never.
class ReferenceCoast {
public:
    double advance(double age, double dt, double after) {
        if (after <= 0.0 || age <= after) { on_ = false; return 0.0; }
        const double s = on_ ? dt : age;
        on_ = true;
        return s;
    }

private:
    bool on_ = false;
};

// The reference of the first seconds after an engagement in the air: from the vehicle's own state to the one it is given, along a
// quintic of the given length. The landing guidance aims at the pad centre at once: 1 m to the side was a step of 1 m and 1 m/s,
// and 20 to 39 deg of lean half a second after the switch (SITL, 26 Dec). length <= 0: the reference as given.
class EngageBlend {
public:
    void start(const Vec3 &p, const Vec3 &v, double psi, double length) { p0_ = p; v0_ = v; psi0_ = psi; T_ = length; t_ = 0.0; }
    bool running() const { return t_ < T_; }
    void apply(Vec3 &p, Vec3 &v, Vec3 &a, double &psi, double dt) {
        if (!running()) { return; }
        const double x = t_ / T_, w = x * x * x * (10.0 - 15.0 * x + 6.0 * x * x);
        const double dw = 30.0 * x * x * (1.0 - x) * (1.0 - x) / T_, ddw = 60.0 * x * (1.0 - x) * (1.0 - 2.0 * x) / (T_ * T_);
        const Vec3 p0 = p0_ + v0_ * (t_ - 0.5 * t_ * x), v0 = v0_ * (1.0 - x), a0 = -v0_ / T_;   // the vehicle's own path, slowing to a stop
        const Vec3 e = p - p0, de = v - v0, dde = a - a0;
        p = p0 + w * e;
        v = v0 + w * de + dw * e;
        a = a0 + w * dde + 2.0 * dw * de + ddw * e;
        psi = psi0_ + w * std::remainder(psi - psi0_, 2.0 * M_PI);
        t_ += dt;
    }

private:
    Vec3 p0_ = Vec3::Zero(), v0_ = Vec3::Zero();
    double psi0_ = 0.0, T_ = 0.0, t_ = 0.0;
};

// A contact ends the landing only if it stops a descent that was under way: in the last half second the body went down at `ratio`
// of the reference's speed or more, and now it does not. Slower than the reference is not enough: just after a handover close to
// the ground the reference already descends and the body does not yet, and the rotors went to idle 0.29 m up (SITL, 26 Dec).
// ratio <= 0: any contact counts.
class DescentStop {
public:
    void reset() { down_ = 0.0; }
    bool update(double vz, double vz_ref, double ratio, double dt) {
        down_ = std::max(-vz, down_ * std::exp(-dt / 0.5));
        const double half = -ratio * vz_ref;
        return ratio <= 0.0 || (down_ >= half && -vz < half);
    }

private:
    double down_ = 0.0;   // [m/s] largest recent descent speed, forgotten over 0.5 s
};

// The mean of the commands the autopilot holds the hover with, over the last 0.2 s or so (100 Hz messages). A channel it does not
// drive (NaN) reads 0. Fresh: both messages received in the last 0.3 s, for at least 50 messages, and the motors finite.
class HoverCommands {
public:
    std::array<double, 3> motors{};
    std::array<double, 8> servos{};
    void onMotors(const float *c, double t) { update(motors, c, n_m_, t_m_, t); }
    void onServos(const float *c, double t) { update(servos, c, n_s_, t_s_, t); }
    bool fresh(double t) const { return n_m_ >= 50 && n_s_ >= 50 && t - t_m_ < 0.3 && t - t_s_ < 0.3; }

private:
    template <size_t N> static void update(std::array<double, N> &lp, const float *c, int &n, double &last, double t) {
        if (t - last > 0.3) { n = 0; }   // a hole: start again
        if (N == 3 && !(std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]))) { n = 0; return; }
        for (size_t i = 0; i < N; ++i) {
            const double x = std::isfinite(c[i]) ? static_cast<double>(c[i]) : 0.0;
            lp[i] = n == 0 ? x : lp[i] + 0.05 * (x - lp[i]);
        }
        ++n; last = t;
    }
    int n_m_ = 0, n_s_ = 0;
    double t_m_ = -1.0, t_s_ = -1.0;
};

// Servo indices: every one inside the message and used once. A surface may be absent (-1), a tilt servo may not.
struct ServoIndex { const char *name; int index; bool required; };
inline void checkServoIndices(const std::vector<ServoIndex> &servos, int n) {
    for (size_t i = 0; i < servos.size(); ++i) {
        const ServoIndex &s = servos[i];
        if (s.index >= n || s.index < (s.required ? 0 : -1)) {
            throw std::invalid_argument(std::string(s.name) + " = " + std::to_string(s.index) + ": must be " +
                                        (s.required ? "0" : "-1 (absent) or 0") + " to " + std::to_string(n - 1));
        }
        for (size_t j = 0; j < i; ++j) {
            if (s.index >= 0 && s.index == servos[j].index) {
                throw std::invalid_argument(std::string(servos[j].name) + " and " + s.name + " share servo " +
                                            std::to_string(s.index));
            }
        }
    }
}

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_OUTPUT_GUARD_H
