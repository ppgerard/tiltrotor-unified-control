#ifndef TILTROTOR_UNIFIED_CONTROL_OUTPUT_GUARD_H
#define TILTROTOR_UNIFIED_CONTROL_OUTPUT_GUARD_H

// Last checks between the control law, the link and the actuators (ROS-free, test/output_guard_test.cpp).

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
