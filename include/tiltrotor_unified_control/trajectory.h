#ifndef TILTROTOR_UNIFIED_CONTROL_TRAJECTORY_H
#define TILTROTOR_UNIFIED_CONTROL_TRAJECTORY_H

// Reference trajectories for the whole envelope: a chain of segments, each
// ramping the path speed, the turn rate and the climb rate smoothly (quintic
// smoothstep, so acceleration and jerk stay continuous) over its duration.
//
//   hold(T, heading)            hover in place
//   seg(T, speed, turn, climb)  ramp to `speed` [m/s] along the path, turn at
//                               `turn` [rad/s], climb at `climb` [m/s]
//
// Position, velocity and acceleration come out consistent (the acceleration is
// the analytic derivative, not a difference), and the heading follows the path
// whenever it moves faster than 1 m/s. Precomputed at 200 Hz, looked up with
// linear interpolation. ROS-free; the simulator and the ROS node share it.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <eigen3/Eigen/Eigen>

namespace unified {

struct RefPoint {
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    Eigen::Vector3d v = Eigen::Vector3d::Zero();
    Eigen::Vector3d a = Eigen::Vector3d::Zero();
    double psi = 0.0;
    double speed = 0.0;
    int segment = 0;
    double pitch = std::nan("");   // finite: the attitude is imposed, wings level at this pitch (dive recovery)
};

class EnvelopeTrajectory {
public:
    struct Segment {
        double duration;
        double speed;       // path speed at the END of the segment
        double turn;        // turn rate at the end [rad/s]
        double climb;       // vertical speed at the end [m/s]
        double heading;     // used only while hovering (NaN keeps the last)
        std::string name;
    };

    EnvelopeTrajectory() = default;
    EnvelopeTrajectory(const Eigen::Vector3d &start, double heading) : start_(start), psi0_(heading) {}

    EnvelopeTrajectory &hold(double T, double heading = NAN, const std::string &name = "hold") {
        segs_.push_back({T, 0.0, 0.0, 0.0, heading, name});
        return *this;
    }
    EnvelopeTrajectory &seg(double T, double speed, double turn = 0.0, double climb = 0.0,
                            const std::string &name = "seg") {
        segs_.push_back({T, speed, turn, climb, NAN, name});
        return *this;
    }

    void build(double dt = 0.005) {
        dt_ = dt;
        table_.clear();
        double V = 0.0, w = 0.0, vz = 0.0, chi = psi0_, hover_psi = psi0_;
        Eigen::Vector3d p = start_;
        for (size_t k = 0; k < segs_.size(); ++k) {
            const Segment &s = segs_[k];
            const double V0 = V, w0 = w, vz0 = vz;
            const int n = std::max(1, static_cast<int>(std::round(s.duration / dt)));
            if (!std::isnan(s.heading)) {
                hover_psi = s.heading;
                if (V0 < 1e-6) { chi = s.heading; }   // a hover heading also aims the next leg
            }
            for (int i = 0; i < n; ++i) {
                const double x = (i + 0.5) / n;
                const double sm = x * x * x * (10.0 - 15.0 * x + 6.0 * x * x);      // smoothstep
                const double dsm = 30.0 * x * x * (1.0 - x) * (1.0 - x) / s.duration;
                V = V0 + (s.speed - V0) * sm;
                w = w0 + (s.turn - w0) * sm;
                vz = vz0 + (s.climb - vz0) * sm;
                const double Vdot = (s.speed - V0) * dsm;
                const double vzdot = (s.climb - vz0) * dsm;
                chi += w * dt;
                const Eigen::Vector3d t(std::cos(chi), std::sin(chi), 0.0);
                const Eigen::Vector3d nrm(-std::sin(chi), std::cos(chi), 0.0);
                RefPoint r;
                r.v = V * t + vz * Eigen::Vector3d::UnitZ();
                r.a = Vdot * t + V * w * nrm + vzdot * Eigen::Vector3d::UnitZ();
                p += r.v * dt;
                r.p = p;
                r.speed = V;
                r.psi = (V > 1.0) ? chi : hover_psi;
                if (V > 1.0) { hover_psi = chi; }
                r.segment = static_cast<int>(k);
                table_.push_back(r);
            }
            V = s.speed; w = s.turn; vz = s.climb;
        }
    }

    double duration() const { return table_.size() * dt_; }
    const std::vector<Segment> &segments() const { return segs_; }

    RefPoint at(double t) const {
        if (table_.empty()) { RefPoint r; r.p = start_; r.psi = psi0_; return r; }
        const double f = t / dt_;
        if (f <= 0.0) { return table_.front(); }
        const size_t i = static_cast<size_t>(f);
        if (i + 1 >= table_.size()) { return table_.back(); }
        const double a = f - i;
        RefPoint r = table_[i];
        const RefPoint &b = table_[i + 1];
        r.p += a * (b.p - r.p);
        r.v += a * (b.v - r.v);
        r.a += a * (b.a - r.a);
        double d = b.psi - r.psi;
        while (d > M_PI) { d -= 2 * M_PI; }
        while (d < -M_PI) { d += 2 * M_PI; }
        r.psi += a * d;
        return r;
    }

    // ---- The test library -------------------------------------------------
    // Every scenario starts in a hover at `start`, heading +x.
    //
    // Duration of the takeoff prefix scenario() puts before the scenario itself [s] (0 without a takeoff).
    static double takeoffPrefix(double takeoff_alt, double climb_rate) {
        if (takeoff_alt <= 0.0) { return 0.0; }
        const double ramp = 4.0;
        return 2.0 + ramp + std::max(0.0, (takeoff_alt - climb_rate * ramp) / climb_rate) + ramp + 3.0;
    }
    // takeoff_alt > 0 (SITL): climb vertically from `start` (on the pad) to
    // start + takeoff_alt first, at climb_rate, smoothly; the scenario follows.
    static EnvelopeTrajectory scenario(const std::string &name, const Eigen::Vector3d &start,
                                       double takeoff_alt = 0.0, double climb_rate = 1.5,
                                       double heading = 0.0) {
        EnvelopeTrajectory t(start, heading);
        if (takeoff_alt > 0.0) {
            const double ramp = 4.0;   // smoothstep: each ramp covers 0.5 * rate * ramp
            const double cruise = std::max(0.0, (takeoff_alt - climb_rate * ramp) / climb_rate);
            t.hold(2.0, NAN, "pad").seg(ramp, 0.0, 0.0, climb_rate, "takeoff")
             .seg(cruise, 0.0, 0.0, climb_rate, "takeoff").seg(ramp, 0.0, 0.0, 0.0, "takeoff")
             .hold(3.0, NAN, "settle");
        }
        if (name == "hover") {
            t.hold(40.0);
        } else if (name == "slow_square") {          // low speed, low tilt
            t.hold(5.0);
            for (int k = 0; k < 4; ++k) { t.seg(4.0, 3.0).seg(4.0, 3.0).seg(4.0, 0.0).hold(2.0, M_PI / 2 * (k + 1)); }
        } else if (name == "slow_circle") {          // 3 m/s, R = 6 m: continuous lateral accel
            t.hold(5.0).seg(5.0, 3.0, 0.5).seg(25.0, 3.0, 0.5).seg(5.0, 0.0, 0.0).hold(5.0);
        } else if (name == "intermediate") {        // holds at 6 and 9 m/s: intermediate tilt
            t.hold(5.0).seg(6.0, 6.0).seg(15.0, 6.0).seg(4.0, 9.0).seg(15.0, 9.0)
             .seg(6.0, 4.0).seg(5.0, 0.0).hold(5.0);
        // CORRIDOR-FEASIBLE library (suffix _c): decelerations sized at ~80% of what the
        // configuration can plan through 6-14 m/s with 2 N of headroom (unified_corridor:
        // 1.2-1.8 m/s^2 there; the quintic ramp peaks at 1.875 dV/T at mid-speed). The
        // plain names keep the original, steeper decelerations, which cross the corridor.
        } else if (name == "intermediate_c") {
            t.hold(5.0).seg(6.0, 6.0).seg(15.0, 6.0).seg(4.0, 9.0).seg(15.0, 9.0)
             .seg(8.0, 4.0).seg(5.0, 0.0).hold(5.0);
        } else if (name == "transition_c") {
            t.hold(5.0).seg(12.0, 16.0, 0, 0, "accel").seg(15.0, 16.0, 0, 0, "cruise")
             .seg(24.0, 0.0, 0, 0, "decel").hold(8.0);
        } else if (name == "cruise_turns_c") {
            t.hold(3.0).seg(12.0, 15.0).seg(6.0, 15.0).seg(4.0, 15.0, 0.25).seg(20.0, 15.0, 0.25)
             .seg(4.0, 15.0, 0.0).seg(6.0, 15.0, 0.0, 2.0).seg(5.0, 15.0, 0.0, 0.0)
             .seg(6.0, 15.0, 0.0, -2.0).seg(5.0, 15.0).seg(24.0, 0.0).hold(5.0);
        } else if (name == "fast_c") {
            t.hold(3.0).seg(15.0, 20.0).seg(15.0, 20.0).seg(36.0, 0.0).hold(5.0);
        } else if (name == "vmax_c") {
            t.hold(3.0).seg(16.0, 22.0).seg(12.0, 22.0).seg(40.0, 0.0).hold(5.0);
        } else if (name == "transition_soft") {     // the same with a 24 s deceleration (peak 1.25 m/s^2)
            t.hold(5.0).seg(12.0, 16.0, 0, 0, "accel").seg(15.0, 16.0, 0, 0, "cruise")
             .seg(24.0, 0.0, 0, 0, "decel").hold(8.0);
        } else if (name == "transition") {          // hover -> 16 m/s -> hover, straight
            t.hold(5.0).seg(12.0, 16.0, 0, 0, "accel").seg(15.0, 16.0, 0, 0, "cruise")
             .seg(14.0, 0.0, 0, 0, "decel").hold(8.0);
        } else if (name == "cruise_turns") {        // wing-borne: circle, climb, descend
            t.hold(3.0).seg(12.0, 15.0).seg(6.0, 15.0).seg(4.0, 15.0, 0.25).seg(20.0, 15.0, 0.25)
             .seg(4.0, 15.0, 0.0).seg(6.0, 15.0, 0.0, 2.0).seg(5.0, 15.0, 0.0, 0.0)
             .seg(6.0, 15.0, 0.0, -2.0).seg(5.0, 15.0).seg(14.0, 0.0).hold(5.0);
        } else if (name == "fast") {                // 20 m/s straight
            t.hold(3.0).seg(15.0, 20.0).seg(15.0, 20.0).seg(16.0, 0.0).hold(5.0);
        } else if (name == "vmax") {                // 22 m/s: the factory ARSPD_FBW_MAX, highest tilt
            t.hold(3.0).seg(16.0, 22.0).seg(12.0, 22.0).seg(18.0, 0.0).hold(5.0);
        // HARD braking (suffix _h): the same cruises with decelerations peaking at 3.2 m/s^2, beyond what the
        // configuration plans under its angle-of-attack limit.
        } else if (name == "transition_h") {
            t.hold(5.0).seg(12.0, 16.0, 0, 0, "accel").seg(15.0, 16.0, 0, 0, "cruise")
             .seg(9.4, 0.0, 0, 0, "decel").hold(8.0);
        } else if (name == "fast_h") {
            t.hold(3.0).seg(15.0, 20.0).seg(15.0, 20.0).seg(11.7, 0.0).hold(8.0);
        } else if (name == "vmax_h") {
            t.hold(3.0).seg(16.0, 22.0).seg(12.0, 22.0).seg(12.9, 0.0).hold(8.0);
        // Stopping distance: "stop_<V>_<a>", from V [m/s] to a hover with the deceleration peaking at a [m/s^2]. The
        // quintic ramp peaks at 1.875 V / T, so it takes T = 1.875 V / a and V T / 2 metres.
        } else if (double V = 0.0, a = 0.0; std::sscanf(name.c_str(), "stop_%lf_%lf", &V, &a) == 2 && V > 0.0 && a > 0.0) {
            t.hold(5.0).seg(std::max(8.0, 0.75 * V), V, 0, 0, "accel").seg(12.0, V, 0, 0, "cruise")
             .seg(1.875 * V / a, 0.0, 0, 0, "decel").hold(8.0);
        } else {
            t.hold(10.0);
        }
        t.build();
        return t;
    }

private:
    Eigen::Vector3d start_ = Eigen::Vector3d::Zero();
    double psi0_ = 0.0;
    double dt_ = 0.005;
    std::vector<Segment> segs_;
    std::vector<RefPoint> table_;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_TRAJECTORY_H
