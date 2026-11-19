#ifndef TILTROTOR_UNIFIED_CONTROL_FAULT_DETECTOR_H
#define TILTROTOR_UNIFIED_CONTROL_FAULT_DETECTOR_H

// Actuator fault detection and isolation from the wrench residual, with no
// actuator feedback (the T2 has no RPM telemetry and no servo position).
//
// The controller's observers already form the residual r = measured - modelled
// body wrench (force and moment, each through its own first-order filter). An
// actuator fault adds a residual change of a KNOWN shape at the current state,
// passed through the SAME filters (a signature at the instantaneous state lags
// the filtered residual: right after a rotor loss the controller drives the dead
// rotor's modelled speed up, and an unfiltered fit read a total loss as 63 %):
//   rotor i loses a fraction th of its thrust: dr = -th * LPF(W(x) - W(x, rotor i off))  (linear in th)
//   actuator j is stuck at c:                  dr = LPF(W(x, x_j = c) - W(x))            (c on a grid)
// The stuck signature is evaluated EXACTLY on a grid of c over the actuator's
// travel, not linearised: an incremental controller drives a stuck actuator's
// modelled position far from c (a nacelle to 90 deg), where a linear signature
// is meaningless and a rotor loss explained the residual better.
//
// Each hypothesis has a generalised likelihood ratio over a sliding window of
// whitened residual changes, L_h = sum|dr|^2 - min_theta sum|dr - model_h(theta)|^2,
// computed over the samples since the onset (the statistic first exceeding
// `suspect`) so a pre-fault stretch does not dilute the estimate. A fault is
// declared when the best hypothesis exceeds the threshold, beats the runner-up
// by a ratio, and its parameter is plausible, for a confirmation time.
//
// dr is the residual minus a slow baseline (wind, model error), frozen while a
// fault is suspected and KEPT across a declaration, so whatever the corrected
// model still leaves unexplained stays visible. Whitening is per channel by a
// running variance of dr, updated only while nothing is suspected. ROS-free.

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <string>
#include <utility>

#include "tiltrotor_unified_control/vehicle_model.h"

namespace unified {

struct FaultDetectorConfig {
    double window = 0.4;          // GLR window [s]
    double baseline_tau = 3.0;    // slow baseline of the residual [s]
    double var_tau = 20.0;        // running variance of the residual change [s]
    double var_floor_f = 0.05;    // variance floors: force [N^2], moment [(N m)^2]
    double var_floor_m = 0.0004;
    double threshold = 1500.0;    // GLR statistic to declare
    double suspect = 375.0;       // GLR statistic above which the baseline and variance freeze
    double isolation = 1.5;       // best / runner-up (3 never declared a front-rotor loss at cruise: a nacelle jam explains half of it)
    double confirm = 0.1;         // the same hypothesis held this long [s]
    double min_loss = 0.25;       // smallest thrust fraction lost that counts
    double min_dev = 0.05;        // smallest |c - x| that counts for a stuck tilt/surface [rad]
    double warmup = 5.0;          // no decision before the variance has settled [s]
};

struct FaultHypothesis {
    enum Kind { kNone = 0, kLoss, kStuck } kind = kNone;
    int act = -1;
    double value = 0.0;           // loss: remaining fraction; stuck: the value [rad]
    double stat = 0.0;
};

class FaultDetector {
public:
    using Vec6 = Eigen::Matrix<double, 6, 1>;
    static constexpr int kH = 3 + 5;   // rotor losses w0..w2; stuck chi0, chi1, aileron channel, elevator, rudder
    static constexpr int kQ = 13;      // grid of stuck values over each actuator's travel

    void configure(const FaultDetectorConfig &c, const VehicleModel &m) { cfg_ = c; setModel(m); reset(); }
    void setModel(const VehicleModel &m) { m_ = m; }
    // The actuators' travel (the stuck-value grid spans it).
    void setLimits(const Act &lo, const Act &hi) { lo_ = lo; hi_ = hi; }
    void reset() {
        init_ = false; t_ = 0.0; buf_.clear(); held_ = 0.0; last_best_ = -1; onset_ = -1.0; filt_init_ = false;
        result_ = FaultHypothesis(); var_.setConstant(1.0); stats_.fill(0.0); theta_.fill(0.0);
    }
    void exclude(int h) { if (h >= 0 && h < kH) { excluded_[h] = true; } }
    static std::string name(int h) {
        static const char *n[kH] = {"w0 loss", "w1 loss", "w2 loss", "chi0 stuck", "chi1 stuck", "aileron stuck",
                                    "elevator stuck", "rudder stuck"};
        return (h >= 0 && h < kH) ? n[h] : "none";
    }
    static int actuatorOf(int h) {
        static const int a[kH] = {W0, W1, W2, CHI0, CHI1, AIL_L, ELEV, RUD};
        return a[h];
    }

    // One cycle. r: body residual [F (N); M (N m)] (measured - modelled), x: the modelled actuator state the
    // residual was formed with, v_air_b, omega: as in the model evaluation; a_f, a_m: the observers' filter
    // coefficients per cycle (force, moment). Returns true on the cycle a fault is declared (result()).
    bool update(const Vec6 &r, const Act &x, const Vec3 &v_air_b, const Vec3 &omega, double dt, bool airborne,
                double a_f, double a_m) {
        t_ += dt;
        if (!airborne) { init_ = false; filt_init_ = false; buf_.clear(); return false; }
        if (!init_) { base_ = r; init_ = true; }
        const Vec6 dr = r - base_;
        // raw signatures at the current state
        const Vec6 w0 = pack(totalWrench(m_, x, v_air_b, omega));
        std::array<Vec6, 3> loss_raw;
        for (int i = 0; i < 3; ++i) {
            VehicleModel mi = m_;
            mi.rotors[i].k = 0.0; mi.rotors[i].drag_coef = 0.0; mi.rotors[i].roll_coef = 0.0;
            loss_raw[i] = w0 - pack(totalWrench(mi, x, v_air_b, omega));
        }
        std::array<std::array<Vec6, kQ>, 5> stuck_raw;
        for (int k = 0; k < 5; ++k) {
            const int j = actuatorOf(3 + k);
            for (int q = 0; q < kQ; ++q) {
                Act xq = x;
                xq(j) = gridValue(j, q);
                if (j == AIL_L) { xq(AIL_R) = -xq(AIL_L); }   // one aileron channel
                stuck_raw[k][q] = pack(totalWrench(m_, xq, v_air_b, omega)) - w0;
            }
        }
        // ... through the observers' filters
        auto lpf = [&](Vec6 &y, const Vec6 &u) {
            y.head<3>() += a_f * (u.head<3>() - y.head<3>());
            y.tail<3>() += a_m * (u.tail<3>() - y.tail<3>());
        };
        if (!filt_init_) { loss_f_ = loss_raw; stuck_f_ = stuck_raw; filt_init_ = true; }
        for (int i = 0; i < 3; ++i) { lpf(loss_f_[i], loss_raw[i]); }
        for (int k = 0; k < 5; ++k) { for (int q = 0; q < kQ; ++q) { lpf(stuck_f_[k][q], stuck_raw[k][q]); } }
        Sample s;
        s.dr = dr;
        s.loss = loss_f_;
        s.stuck = stuck_f_;
        for (int k = 0; k < 5; ++k) { s.x[k] = x(actuatorOf(3 + k)); }
        buf_.push_back(s);
        const size_t n = static_cast<size_t>(std::max(1.0, std::round(cfg_.window / dt)));
        while (buf_.size() > n) { buf_.pop_front(); }
        // GLR per hypothesis, over the samples since the onset (at least 0.1 s) within the window
        const Vec6 wsc = var_.cwiseSqrt().cwiseInverse();
        const size_t n_on = onset_ < 0.0 ? buf_.size()
                          : std::max<size_t>(static_cast<size_t>(std::round(0.1 / dt)),
                                             static_cast<size_t>(std::round((t_ - onset_) / dt)));
        const size_t n_use = std::min(n_on, buf_.size());
        double best = 0.0, second = 0.0; int ib = -1;
        for (int h = 0; h < kH; ++h) {
            if (excluded_[h]) { stats_[h] = 0.0; continue; }
            const auto f = fit(h, n_use, wsc);
            stats_[h] = f.first;
            theta_[h] = f.second;
            if (f.first > best) { second = best; best = f.first; ib = h; } else if (f.first > second) { second = f.first; }
        }
        const bool quiet = best < cfg_.suspect;
        if (quiet) { onset_ = -1.0; } else if (onset_ < 0.0) { onset_ = t_; }
        if (quiet) {   // baseline and variance follow only while nothing is suspected
            base_ += (1.0 - std::exp(-dt / cfg_.baseline_tau)) * (r - base_);
            const double av = 1.0 - std::exp(-dt / cfg_.var_tau);
            Vec6 fl;
            fl << cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_m, cfg_.var_floor_m, cfg_.var_floor_m;
            var_ += av * (dr.cwiseProduct(dr) - var_);
            var_ = var_.cwiseMax(fl);
        }
        best_ = ib; best_stat_ = best;
        if (t_ < cfg_.warmup || ib < 0 || result_.kind != FaultHypothesis::kNone) { held_ = 0.0; return false; }
        bool plausible = false;
        if (ib < 3) { plausible = theta_[ib] >= cfg_.min_loss; }
        else { plausible = std::abs(theta_[ib] - buf_.back().x[ib - 3]) >= cfg_.min_dev; }
        const bool cand = best > cfg_.threshold && best > cfg_.isolation * std::max(second, 1e-9) && plausible;
        if (cand && ib == last_best_) { held_ += dt; } else { held_ = cand ? dt : 0.0; }
        last_best_ = cand ? ib : -1;
        if (held_ >= cfg_.confirm) {
            result_.kind = (ib < 3) ? FaultHypothesis::kLoss : FaultHypothesis::kStuck;
            result_.act = actuatorOf(ib);
            result_.value = (ib < 3) ? (1.0 - theta_[ib] > 0.15 ? 1.0 - theta_[ib] : 0.0) : theta_[ib];
            result_.stat = best;
            declared_h_ = ib;
            return true;
        }
        return false;
    }
    // After the controller has been told: look for a further fault against the updated model. The pre-fault
    // baseline is KEPT: what the corrected model still leaves unexplained must stay visible.
    void rearm() {
        if (declared_h_ >= 0) { exclude(declared_h_); }
        result_ = FaultHypothesis(); held_ = 0.0; last_best_ = -1; buf_.clear(); onset_ = -1.0; filt_init_ = false;
    }
    // Refined estimate of a rotor's remaining thrust fraction RELATIVE TO THE CURRENT MODEL, over the window.
    // NaN until the window has refilled.
    double lossRefit(int rotor, double dt) const {
        if (buf_.size() < static_cast<size_t>(std::round(cfg_.window / dt)) || rotor < 0 || rotor > 2) { return std::nan(""); }
        return 1.0 - fit(rotor, buf_.size(), var_.cwiseSqrt().cwiseInverse()).second;
    }
    const FaultHypothesis &result() const { return result_; }
    int best() const { return best_; }
    double bestStat() const { return best_stat_; }
    const std::array<double, kH> &stats() const { return stats_; }
    const std::array<double, kH> &thetas() const { return theta_; }
    size_t windowSamples() const { return buf_.size(); }
    double onset() const { return onset_; }
    const Vec6 &variance() const { return var_; }

private:
    struct Sample {
        Vec6 dr;
        std::array<Vec6, 3> loss;
        std::array<std::array<Vec6, kQ>, 5> stuck;
        std::array<double, 5> x{};
    };
    static Vec6 pack(const Wrench &w) { Vec6 v; v << w.F, w.M; return v; }
    double gridValue(int j, int q) const {
        const double lo = std::max(lo_(j), -2.0), hi = std::min(hi_(j), 2.0);
        return lo + (hi - lo) * q / (kQ - 1);
    }
    // statistic and parameter of hypothesis h over the last n samples
    std::pair<double, double> fit(int h, size_t n_last, const Vec6 &wsc) const {
        const size_t n0 = buf_.size() > n_last ? buf_.size() - n_last : 0;
        double srr = 0.0;
        for (size_t k = n0; k < buf_.size(); ++k) { srr += buf_[k].dr.cwiseProduct(wsc).squaredNorm(); }
        if (h < 3) {   // dr = -th * s: least squares in th, th in [0, 1]
            double sgg = 0.0, sgy = 0.0;
            for (size_t k = n0; k < buf_.size(); ++k) {
                const Vec6 g = buf_[k].loss[h].cwiseProduct(wsc);
                sgg += g.squaredNorm(); sgy -= g.dot(buf_[k].dr.cwiseProduct(wsc));
            }
            if (sgg <= 1e-12) { return {0.0, 0.0}; }
            const double th = std::clamp(sgy / sgg, 0.0, 1.0);
            return {2.0 * th * sgy - th * th * sgg, th};
        }
        // dr = pred(c): the best grid value, refined by a parabola through its neighbours
        const int k5 = h - 3;
        std::array<double, kQ> J{};
        for (int q = 0; q < kQ; ++q) {
            double e = 0.0;
            for (size_t k = n0; k < buf_.size(); ++k) {
                e += (buf_[k].dr - buf_[k].stuck[k5][q]).cwiseProduct(wsc).squaredNorm();
            }
            J[q] = e;
        }
        const int qb = static_cast<int>(std::min_element(J.begin(), J.end()) - J.begin());
        const int j = actuatorOf(h);
        double c = gridValue(j, qb), Jmin = J[qb];
        if (qb > 0 && qb < kQ - 1) {
            const double den = J[qb - 1] - 2.0 * J[qb] + J[qb + 1];
            if (den > 1e-12) {
                const double off = std::clamp(0.5 * (J[qb - 1] - J[qb + 1]) / den, -0.5, 0.5);
                c += off * (gridValue(j, 1) - gridValue(j, 0));
                Jmin = J[qb] - 0.25 * (J[qb - 1] - J[qb + 1]) * off;
            }
        }
        return {srr - Jmin, c};
    }

    FaultDetectorConfig cfg_;
    VehicleModel m_;
    std::deque<Sample> buf_;
    Vec6 base_ = Vec6::Zero(), var_ = Vec6::Ones();
    std::array<Vec6, 3> loss_f_;
    std::array<std::array<Vec6, kQ>, 5> stuck_f_;
    bool init_ = false, filt_init_ = false;
    double t_ = 0.0, held_ = 0.0, best_stat_ = 0.0, onset_ = -1.0;
    int last_best_ = -1, best_ = -1, declared_h_ = -1;
    std::array<double, kH> stats_{}, theta_{};
    std::array<bool, kH> excluded_{};
    Act lo_ = Act::Constant(-1.0), hi_ = Act::Constant(1.0);
    FaultHypothesis result_;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_FAULT_DETECTOR_H
