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
    // Search the map OUTWARD from the fault's airspeed: the band needs only the run of trimmable airspeeds around it
    // (and one failed airspeed on each side), so it is ready after those solves; the rest of the map is filled after.
    // An airspeed without a trim is the expensive solve (every start runs to its iteration limit), and the sweep
    // from 0 meets every such airspeed below the band first. false: the sweep from 0 (bit-exact).
    bool outward = false;
    int stagnation = 0;   // TrimJob::setStagnation window (0: off); relative improvement 1e-3
};

class SurvivableBand {
public:
    void configure(const SurvivableBandConfig &c) { cfg_ = c; clear(); }
    void clear() {
        map_.clear(); k_ = 0; done_ = false; started_ = false; floor_ = ceiling_ = 0.0; prev_ = FaultTrim::Result(); job_ = TrimJob();
        known_.clear(); trims_.clear(); band_ready_ = false;
    }
    // Start (or restart, after a further fault) at airspeed v0 with the faulted model and actuator limits.
    void start(const VehicleModel &m, const Act &lo, const Act &hi, double v0) {
        clear();
        m_ = m; lo_ = lo; hi_ = hi; v0_ = v0;
        map_.assign(static_cast<int>(std::floor(cfg_.vmax / cfg_.dv + 1e-9)) + 1, 0);
        started_ = true;
        if (cfg_.outward) {
            const int n = static_cast<int>(map_.size());
            known_.assign(n, 0); trims_.assign(n, FaultTrim::Result());
            k0_ = std::clamp(static_cast<int>(std::lround(v0 / cfg_.dv)), 0, n - 1);
            phase_ = kSeek; seek_ = 0; anchor_ = -1;
        }
    }
    // At most one airspeed of the map per call, spending at most `budget` model evaluations (decremented; a solve
    // that does not fit resumes at the next call); returns true when the map is complete.
    bool step(long &budget) {
        if (!started_ || done_) { return done_; }
        if (cfg_.outward) { return stepOutward(budget); }
        const double V = k_ * cfg_.dv;
        if (!job_.running()) { job_.setStagnation(cfg_.stagnation, 1e-3); job_.start(m_, lo_, hi_, V, prev_.ok ? &prev_ : nullptr, 0); }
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
    // The band is available (floor(), ceiling()); with the outward search, before the map is complete.
    bool ready() const { return cfg_.outward ? band_ready_ : done_; }
    bool complete() const { return done_; }
    double floor() const { return ready() ? floor_ : 0.0; }
    double ceiling() const { return ready() ? ceiling_ : 0.0; }
    const std::vector<char> &map() const { return map_; }

private:
    enum Phase { kSeek, kDown, kUp, kFill };
    // The next airspeed index of the outward search and its warm start; false when the map is complete.
    bool nextOutward(int &k, const FaultTrim::Result *&warm) {
        const int n = static_cast<int>(map_.size());
        warm = nullptr;
        for (;;) {
            if (phase_ == kSeek) {   // k0, k0-1, k0+1, k0-2, ... cold, until one trims
                while (seek_ <= 2 * n) {
                    const int off = (seek_ + 1) / 2, kk = (seek_ % 2) ? k0_ - off : k0_ + off;
                    ++seek_;
                    if (seek_ > 1 && off == 0) { continue; }
                    if (kk >= 0 && kk < n && !known_[kk]) { k = kk; return true; }
                }
                bandReady();   // nothing trims anywhere: no band
                phase_ = kFill;
                continue;
            }
            if (phase_ == kDown) {
                if (dir_k_ >= 0 && !known_[dir_k_] && trims_[dir_k_ + 1].ok) { k = dir_k_; warm = &trims_[dir_k_ + 1]; return true; }
                phase_ = kUp; dir_k_ = anchor_ + 1;
                continue;
            }
            if (phase_ == kUp) {
                if (dir_k_ < n && !known_[dir_k_] && trims_[dir_k_ - 1].ok) { k = dir_k_; warm = &trims_[dir_k_ - 1]; return true; }
                bandReady();
                phase_ = kFill;
                continue;
            }
            for (int i = 0; i < n; ++i) {   // kFill: the rest, ascending, warm from the airspeed below when it trims
                if (!known_[i]) { k = i; warm = (i > 0 && known_[i - 1] && trims_[i - 1].ok) ? &trims_[i - 1] : nullptr; return true; }
            }
            return false;
        }
    }
    bool stepOutward(long &budget) {
        if (!job_.running()) {
            int k; const FaultTrim::Result *warm;
            if (!nextOutward(k, warm)) { done_ = true; return done_; }
            cur_ = k;
            job_.setStagnation(cfg_.stagnation, 1e-3);
            job_.start(m_, lo_, hi_, k * cfg_.dv, warm, 0);
        }
        if (!job_.advance(budget)) { return false; }
        const FaultTrim::Result &t = job_.result();
        double peak = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (m_.rotors[i].k > 0.0) { peak = std::max(peak, t.z(i) / m_.rotors[i].w_max); }
        }
        map_[cur_] = !t.ok ? 0 : (peak < cfg_.peak ? 2 : (peak < cfg_.peak_hard ? 1 : 0));
        known_[cur_] = 1; trims_[cur_] = t;
        if (phase_ == kSeek && t.ok) { anchor_ = cur_; phase_ = kDown; dir_k_ = anchor_ - 1; }
        else if (phase_ == kDown) { dir_k_ = cur_ - 1; }
        else if (phase_ == kUp) { dir_k_ = cur_ + 1; }
        int dummy; const FaultTrim::Result *w;
        if (phase_ == kFill && !nextOutward(dummy, w)) { done_ = true; }
        return done_;
    }
    // The band from the airspeeds known so far (unknown ones count as no trim: the run around the fault's airspeed
    // is closed on both sides by a failed solve or the map's edge). Kept when the rest of the map is filled.
    void bandReady() {
        if (band_ready_) { return; }
        finish();
        done_ = false;
        band_ready_ = true;
    }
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
    // outward search
    std::vector<char> known_;
    std::vector<FaultTrim::Result> trims_;
    Phase phase_ = kSeek;
    int k0_ = 0, seek_ = 0, anchor_ = -1, dir_k_ = 0, cur_ = 0;
    bool band_ready_ = false;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_SURVIVABLE_BAND_H
