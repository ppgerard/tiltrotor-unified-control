#ifndef TILTROTOR_UNIFIED_CONTROL_SURVIVABLE_BAND_H
#define TILTROTOR_UNIFIED_CONTROL_SURVIVABLE_BAND_H

// Survivable airspeed band after an actuator fault, from a level-trim map
// (fault_trim.h) over 0..vmax: the map is built at most one airspeed per step, within
// a budget of model evaluations, so a controller can spread it over its cycles, each solve starting from the
// previous airspeed's trim (continuation). The band is the run of trimmable
// airspeeds that contains the airspeed at the time of the fault (else the
// nearest run):
//   floor   = speed_margin x its lowest airspeed with a trim at all (every rotor
//             below peak_hard of its maximum speed); 0 if it reaches 0 (the
//             aircraft can still hover);
//   ceiling = ceiling_margin x its highest airspeed with a trim that leaves
//             control margin (every rotor below peak); 0 if that is the top of
//             the map.
// Map levels: 0 no trim, 1 a trim, 2 a trim with control margin. ROS-free.

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "tiltrotor_unified_control/fault_trim.h"

namespace unified {

struct SurvivableBandConfig {
    double speed_margin = 1.3;     // the 1.3 of an approach speed over the stall speed
    double ceiling_margin = 0.9;
    double vmax = 24.0;            // [m/s]
    double dv = 1.0;               // [m/s]
    double peak = 0.85;            // 0.85 of the speed is ~28 % of the thrust left for control
    double peak_hard = 0.95;
};

class SurvivableBand {
public:
    void configure(const SurvivableBandConfig &c) { cfg_ = c; clear(); }
    void clear() {
        map_.clear(); k_ = 0; done_ = false; started_ = false; floor_ = ceiling_ = 0.0; prev_ = FaultTrim::Result(); job_ = TrimJob();
    }
    // Start (or restart, after a further fault) at airspeed v0 with the faulted model and actuator limits.
    void start(const VehicleModel &m, const Act &lo, const Act &hi, double v0) {
        clear();
        m_ = m; lo_ = lo; hi_ = hi; v0_ = v0;
        map_.assign(static_cast<int>(std::floor(cfg_.vmax / cfg_.dv + 1e-9)) + 1, 0);
        started_ = true;
    }
    // At most one airspeed of the map per call, spending at most `budget` model evaluations (decremented; a solve
    // that does not fit resumes at the next call); returns true when the map is complete.
    bool step(long &budget) {
        if (!started_ || done_) { return done_; }
        const double V = k_ * cfg_.dv;
        if (!job_.running()) { job_.start(m_, lo_, hi_, V, prev_.ok ? &prev_ : nullptr, 0); }
        if (!job_.advance(budget)) { return false; }
        const FaultTrim::Result &t = job_.result();
        double peak = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (m_.rotors[i].k > 0.0) { peak = std::max(peak, t.z(i) / m_.rotors[i].w_max); }
        }
        map_[k_] = !t.ok ? 0 : (peak < cfg_.peak ? 2 : (peak < cfg_.peak_hard ? 1 : 0));
        if (t.ok) { prev_ = t; }
        if (++k_ >= static_cast<int>(map_.size())) { finish(); }
        return done_;
    }
    bool step() { long b = std::numeric_limits<long>::max(); return step(b); }   // one airspeed, unbounded
    bool started() const { return started_; }
    bool ready() const { return done_; }
    double floor() const { return done_ ? floor_ : 0.0; }
    double ceiling() const { return done_ ? ceiling_ : 0.0; }
    const std::vector<char> &map() const { return map_; }

private:
    void finish() {
        done_ = true;
        const int n = static_cast<int>(map_.size());
        std::vector<std::pair<int, int>> runs;
        for (int i = 0; i < n; ++i) {
            if (!map_[i]) { continue; }
            if (runs.empty() || runs.back().second != i - 1) { runs.push_back({i, i}); } else { runs.back().second = i; }
        }
        floor_ = ceiling_ = 0.0;
        if (runs.empty()) { return; }   // nothing trims: no band to offer
        const double v0 = v0_ / cfg_.dv;
        std::pair<int, int> best = runs.front();
        double dbest = 1e9;
        for (const auto &r : runs) {
            const double d = (v0 < r.first) ? r.first - v0 : (v0 > r.second ? v0 - r.second : 0.0);
            if (d < dbest) { dbest = d; best = r; }
        }
        if (best.first > 0) { floor_ = cfg_.speed_margin * best.first * cfg_.dv; }
        int top = -1;
        for (int i = best.first; i <= best.second; ++i) { if (map_[i] == 2) { top = i; } }
        if (top < 0) { top = best.second; }
        if (top < n - 1) { ceiling_ = cfg_.ceiling_margin * top * cfg_.dv; }
    }

    SurvivableBandConfig cfg_;
    VehicleModel m_;
    Act lo_ = Act::Zero(), hi_ = Act::Zero();
    double v0_ = 0.0, floor_ = 0.0, ceiling_ = 0.0;
    std::vector<char> map_;
    int k_ = 0;
    bool done_ = false, started_ = false;
    FaultTrim::Result prev_;
    TrimJob job_;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_SURVIVABLE_BAND_H
