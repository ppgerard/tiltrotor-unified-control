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
// model still leaves unexplained stays visible. Whitening is by a running
// variance of dr, updated only while nothing is suspected, plus the wind treated
// as a nuisance: the controller's wind uncertainty mapped into the residual
// through the model's wind sensitivity at each sample's state (no pitot, so the
// wind is an unmeasured input whose effect grows with airspeed). ROS-free.

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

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
    double confirm = 0.1;         // the same hypothesis held this long [s] (a rotor loss)
    // ... a jam. Tried 0.6 s (jams tolerate 1-2 s of delay, and a longer post-onset window should separate a
    // jammed rudder from a weak front rotor at speed): nacelle jams that were declared in 0.6-1.6 s and held
    // then departed -- the jam's lead keeps being interrupted, so the real delay grew far beyond 0.6 s -- and
    // the rudder/rotor confusion stayed. Kept equal to `confirm`.
    double confirm_jam = 0.1;     // [s]
    double min_loss = 0.25;       // smallest thrust fraction lost that counts
    double min_dev = 0.05;        // smallest |c - x| that counts for a stuck tilt/surface [rad]
    double warmup = 5.0;          // no decision before the variance has settled [s]
    // Consistency: the parameter fitted on the first and on the second half of the post-onset window must
    // agree. A real fault's parameter is constant; a wrong hypothesis absorbing a GROWING mismatch drifts
    // (a jammed nacelle whose modelled angle the controller winds to 90 deg read as a rotor loss of 41 % rising
    // to 68 %).
    double consist_loss = 0.2;    // [fraction of thrust]
    double consist_stuck = 0.1;   // [rad]
    // Isolation is decided on the EARLY part of the post-onset window (before the controller's reaction --
    // e.g. winding a jammed nacelle's modelled angle to 90 deg -- makes a wrong hypothesis fit as well): only
    // the hypothesis that led there, by `isolation`, can be declared.
    double early = 0.3;           // [s]
    // A further fault right after a declaration needs more evidence: two simultaneous actuator faults are rare,
    // while the upset the first one caused leaves residuals a wrong second hypothesis can fit (a tail-rotor
    // loss followed 0.4 s later by a "front-rotor loss" that was not there).
    double second_factor = 10.0;   // = decisive: in Gazebo the upset after a front-rotor loss at cruise passed 3x and
                                   // declared the healthy partner rotor lost 1.1 s later
    double second_hold = 5.0;     // [s]
    // Evidence each hypothesis needs, as a factor on the threshold: a missed elevator or rudder jam costs
    // nothing (flown passively, neither ever departed), a wrong declaration does (at speed a rudder jam and a
    // weak front rotor both mainly yaw the aircraft, and each was read as the other).
    std::array<double, 8> factor{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0}};
    // Decisive evidence (statistic this many thresholds, and `decisive_ratio` times the runner-up) skips the
    // consistency test: a nacelle run to its 90 deg stop sits at the end of the grid, where the estimate
    // jumped between 1.35 and 1.57 rad and held a 280x-threshold declaration back for half a second.
    double decisive = 10.0;
    double decisive_ratio = 2.5;
    // After a declaration the observers' filters still hold the pre-reconfiguration mismatch for a few time
    // constants; it fitted a spurious aileron jam 0.1 s after a nacelle hard-over. No decision for this long.
    double blank = 0.5;           // [s]
    // Wind as a nuisance. Without a pitot the wind is an unmeasured input: turbulence, and the air-data estimate
    // re-converging after a hover, move the residual along the model's wind sensitivity J_w, by an amount that
    // grows with airspeed -- in hover almost nothing, so a variance learned there is far too tight at speed
    // (fault-free offline flights with the 25 m takeoff prefix: 14/64 false declarations with the estimated
    // wind, 0/64 when the controller was handed the true instantaneous wind). The residual covariance of each
    // sample is taken as diag(var) + k J_w Sigma_w J_w^T, Sigma_w the wind uncertainty the controller hands in
    // (setWindCovariance). A soft decoupling: residual changes the wind alone explains carry little evidence,
    // in proportion to how much the wind can move them at that airspeed. 0: off.
    // Rejected on the way, both measured on the same sets: re-anchoring the baseline after a suspicion of more
    // than 1-2 s (real faults are often suspected that long before they can be isolated: a nacelle hard-over
    // has a median 1.1 s, p90 3.1 s, and the nacelle hard-over departures rose 10 -> 12-20); requiring the best
    // hypothesis to leave only noise (real declarations leave as much unexplained as the false ones). k = 1:
    // false declarations 14/64 -> 0/64 (prefix flights), wrong first declarations 13 -> 1 and departures 91 -> 91
    // over the 756-run fault matrix, departures 55 -> 41 on the 12 perturbed plants.
    double wind_nuisance = 1.0;   // k
    double wind_fd = 0.5;         // finite-difference step for J_w [m/s]
    bool wind_airdata = true;     // Sigma_w includes the air-data mean-wind covariance (read by the controller)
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
    using Mat6 = Eigen::Matrix<double, 6, 6>;
    static constexpr int kH = 3 + 5;   // rotor losses w0..w2; stuck chi0, chi1, aileron channel, elevator, rudder
    static constexpr int kQ = 13;      // grid of stuck values over each actuator's travel

    void configure(const FaultDetectorConfig &c, const VehicleModel &m) { cfg_ = c; setModel(m); reset(); }
    void setModel(const VehicleModel &m) { m_ = m; }
    // The actuators' travel (the stuck-value grid spans it).
    void setLimits(const Act &lo, const Act &hi) { lo_ = lo; hi_ = hi; }
    void reset() {
        init_ = false; t_ = 0.0; buf_.clear(); held_ = 0.0; last_best_ = -1; onset_ = -1.0; filt_init_ = false;
        result_ = FaultHypothesis(); stats_.fill(0.0); theta_.fill(0.0);
        var_ << cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_m, cfg_.var_floor_m, cfg_.var_floor_m;
        var_n_ = 0;
    }
    // The wind uncertainty (world axes, (m/s)^2) the nuisance term maps into the residual.
    // Projected onto the positive semi-definite cone: the gust estimate is not always PSD, and an indefinite
    // term broke the Cholesky factor (statistics of 1e10 on fault-free flights).
    void setWindCovariance(const Mat3 &S) {
        const Eigen::SelfAdjointEigenSolver<Mat3> es(0.5 * (S + S.transpose()));
        if (es.info() != Eigen::Success || !es.eigenvalues().allFinite()) { wind_cov_.setZero(); return; }
        wind_cov_ = es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).asDiagonal() * es.eigenvectors().transpose();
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

    // One cycle. r: residual [F (N, WORLD axes); M (N m, body axes)] (measured - modelled) -- the frames the
    // observers filter them in, so the predictions are filtered in the same frames (filtering the force in
    // body axes and rotating afterwards is a different filter while the aircraft rotates, and mismatched a
    // jammed nacelle's residual by 15 N). R: body to world. x: the modelled actuator state the residual was
    // formed with, v_air_b, omega: as in the model evaluation; a_f, a_m: the observers' filter coefficients
    // per cycle (force, moment). Returns true on the cycle a fault is declared (result()).
    bool update(const Vec6 &r, const Act &x, const Vec3 &v_air_b, const Vec3 &omega, const Mat3 &R, double dt,
                bool airborne, double a_f, double a_m) {
        t_ += dt;
        if (!airborne) { init_ = false; filt_init_ = false; buf_.clear(); return false; }
        if (!init_) { base_ = r; init_ = true; }
        const Vec6 dr = r - base_;
        // raw signatures at the current state (force in world axes)
        auto pack = [&R](const Wrench &w) { Vec6 v; v << R * w.F, w.M; return v; };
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
        if (cfg_.wind_nuisance > 0.0) {   // J_w by central differences, the wind in world axes
            Eigen::Matrix<double, 6, 3> J;
            const double h = cfg_.wind_fd;
            for (int j = 0; j < 3; ++j) {
                const Vec3 dv = R.transpose() * Vec3::Unit(j) * h;   // a wind +h along world j lowers v_air by R^T e_j h
                J.col(j) = (pack(totalWrench(m_, x, v_air_b - dv, omega)) - pack(totalWrench(m_, x, v_air_b + dv, omega))) / (2.0 * h);
            }
            s.nuis = cfg_.wind_nuisance * J * wind_cov_ * J.transpose();
        }
        s.loss = loss_f_;
        s.stuck = stuck_f_;
        for (int k = 0; k < 5; ++k) { s.x[k] = x(actuatorOf(3 + k)); }
        buf_.push_back(s);
        const size_t n = static_cast<size_t>(std::max(1.0, std::round(cfg_.window / dt)));
        while (buf_.size() > n) { buf_.pop_front(); }
        // GLR per hypothesis, over the samples since the onset (at least 0.1 s) within the window
        const Vec6 wsc = var_.cwiseSqrt().cwiseInverse();
        prepareWhitening();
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
            // a plain running mean until it has seen var_tau worth of samples (an exponential filter started
            // from an arbitrary value takes several var_tau to forget it: from 1.0 it still read 0.67 N m at
            // 15 s, which down-weighted the moment channels ~30x), then exponential
            ++var_n_;
            const double av = std::max(1.0 / var_n_, 1.0 - std::exp(-dt / cfg_.var_tau));
            Vec6 fl;
            fl << cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_m, cfg_.var_floor_m, cfg_.var_floor_m;
            var_ += av * (dr.cwiseProduct(dr) - var_);
            var_ = var_.cwiseMax(fl);
        }
        best_ = ib; best_stat_ = best;
        if (t_ < cfg_.warmup || ib < 0 || result_.kind != FaultHypothesis::kNone) { held_ = 0.0; return false; }
        if (t_ - t_declared_ < cfg_.blank) {   // just reconfigured: let the filters forget the old mismatch
            buf_.clear(); onset_ = -1.0; held_ = 0.0; filt_init_ = false;
            return false;
        }
        bool plausible = false;
        if (ib < 3) { plausible = theta_[ib] >= cfg_.min_loss; }
        else { plausible = std::abs(theta_[ib] - buf_.back().x[ib - 3]) >= cfg_.min_dev; }
        const bool decisive = best > cfg_.decisive * cfg_.threshold && best > cfg_.decisive_ratio * std::max(second, 1e-9);
        if (plausible && n_use >= 10 && !decisive) {   // the two halves of the post-onset window must agree
            const double p_late = fit(ib, n_use / 2, wsc).second;
            const double p_early = fitRange(ib, n_use, n_use / 2, wsc).second;
            consistent_ = std::abs(p_late - p_early) <= (ib < 3 ? cfg_.consist_loss : cfg_.consist_stuck);
            plausible = consistent_;
        }
        // the early leader (over the first `early` seconds after the onset)
        bool early_ok = true;
        if (onset_ >= 0.0) {
            const size_t n_early = static_cast<size_t>(std::round(cfg_.early / dt));
            const size_t n_since = std::min(buf_.size(), static_cast<size_t>(std::round((t_ - onset_) / dt)) + 1);
            if (n_since >= 10) {
                const size_t n_end = n_since > n_early ? n_since - n_early : 0;
                double eb = 0.0, es = 0.0; int ie = -1;
                for (int h = 0; h < kH; ++h) {
                    if (excluded_[h]) { continue; }
                    const double L = fitRange(h, n_since, n_end, wsc).first;
                    if (L > eb) { es = eb; eb = L; ie = h; } else if (L > es) { es = L; }
                }
                early_ok = (ie == ib) && eb > cfg_.isolation * std::max(es, 1e-9);
                early_leader_ = ie;
            }
        }
        const double thr = cfg_.factor[ib] * cfg_.threshold *
                           ((t_ - t_declared_ < cfg_.second_hold) ? cfg_.second_factor : 1.0);
        const bool cand = best > thr && early_ok && plausible;
        if (cand && ib == last_best_) { held_ += dt; } else { held_ = cand ? dt : 0.0; }
        last_best_ = cand ? ib : -1;
        if (held_ >= (ib < 3 ? cfg_.confirm : cfg_.confirm_jam)) {
            result_.kind = (ib < 3) ? FaultHypothesis::kLoss : FaultHypothesis::kStuck;
            result_.act = actuatorOf(ib);
            result_.value = (ib < 3) ? (1.0 - theta_[ib] > 0.15 ? 1.0 - theta_[ib] : 0.0) : theta_[ib];
            result_.stat = best;
            decl_lag_ = onset_ >= 0.0 ? t_ - onset_ : 0.0;
            declared_h_ = ib;
            t_declared_ = t_;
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
    // Refined estimate of a rotor's remaining thrust fraction RELATIVE TO THE CURRENT MODEL, over the window,
    // allowed up to max_rel (> 1: the rotor gives MORE than the model now says -- a declaration to revise).
    // NaN until the window has refilled.
    double lossRefit(int rotor, double dt, double max_rel = 1.0) const {
        if (buf_.size() < static_cast<size_t>(std::round(cfg_.window / dt)) || rotor < 0 || rotor > 2) { return std::nan(""); }
        prepareWhitening();
        return 1.0 - fit(rotor, buf_.size(), var_.cwiseSqrt().cwiseInverse(), 1.0 - max_rel).second;
    }
    const FaultHypothesis &result() const { return result_; }
    // Time from the suspicion onset to the last declaration [s].
    double declarationLag() const { return decl_lag_; }
    int best() const { return best_; }
    double bestStat() const { return best_stat_; }
    const std::array<double, kH> &stats() const { return stats_; }
    const std::array<double, kH> &thetas() const { return theta_; }
    size_t windowSamples() const { return buf_.size(); }
    double onset() const { return onset_; }
    const Vec6 &variance() const { return var_; }
    // Debug: the newest residual change, the loss signature of rotor i, and the stuck prediction of
    // hypothesis h at the grid point nearest c.
    Vec6 lastResidual() const { return buf_.empty() ? Vec6::Zero() : buf_.back().dr; }
    Vec6 lastLossSig(int i) const { return buf_.empty() ? Vec6::Zero() : buf_.back().loss[i]; }
    Vec6 lastStuckPred(int h, double c) const {
        if (buf_.empty() || h < 3) { return Vec6::Zero(); }
        const int j = actuatorOf(h);
        int qb = 0; double db = 1e9;
        for (int q = 0; q < kQ; ++q) { const double d = std::abs(gridValue(j, q) - c); if (d < db) { db = d; qb = q; } }
        return buf_.back().stuck[h - 3][qb];
    }

private:
    struct Sample {
        Vec6 dr;
        Mat6 nuis = Mat6::Zero();   // the wind's covariance in the residual (wind_nuisance)
        std::array<Vec6, 3> loss;
        std::array<std::array<Vec6, kQ>, 5> stuck;
        std::array<double, 5> x{};
    };
    // Per-sample whitening when the wind nuisance is on: W_k = L_k^-1, L_k L_k^T = diag(var) + nuis_k.
    void prepareWhitening() const {
        if (cfg_.wind_nuisance <= 0.0) { return; }
        wk_.resize(buf_.size());
        for (size_t k = 0; k < buf_.size(); ++k) {
            Mat6 S = buf_[k].nuis;
            S.diagonal() += var_;
            const Eigen::LLT<Mat6> llt(S);
            wk_[k] = llt.matrixL().solve(Mat6::Identity());
        }
    }
    Vec6 wh(size_t k, const Vec6 &v, const Vec6 &wsc) const {
        return cfg_.wind_nuisance > 0.0 ? Vec6(wk_[k] * v) : Vec6(v.cwiseProduct(wsc));
    }
    double gridValue(int j, int q) const {
        const double lo = std::max(lo_(j), -2.0), hi = std::min(hi_(j), 2.0);
        return lo + (hi - lo) * q / (kQ - 1);
    }
    // statistic and parameter of hypothesis h over the last n samples
    std::pair<double, double> fit(int h, size_t n_last, const Vec6 &wsc, double th_min = 0.0) const {
        return fitRange(h, n_last, 0, wsc, th_min);
    }
    // ... over the samples from n_last back to n_end back (excluded) from the newest
    std::pair<double, double> fitRange(int h, size_t n_last, size_t n_end, const Vec6 &wsc, double th_min = 0.0) const {
        const size_t n0 = buf_.size() > n_last ? buf_.size() - n_last : 0;
        const size_t n1 = buf_.size() > n_end ? buf_.size() - n_end : 0;
        double srr = 0.0;
        for (size_t k = n0; k < n1; ++k) { srr += wh(k, buf_[k].dr, wsc).squaredNorm(); }
        if (h < 3) {   // dr = -th * s: least squares in th, th in [0, 1]
            double sgg = 0.0, sgy = 0.0;
            for (size_t k = n0; k < n1; ++k) {
                const Vec6 g = wh(k, buf_[k].loss[h], wsc);
                sgg += g.squaredNorm(); sgy -= g.dot(wh(k, buf_[k].dr, wsc));
            }
            if (sgg <= 1e-12) { return {0.0, 0.0}; }
            const double th = std::clamp(sgy / sgg, th_min, 1.0);
            return {2.0 * th * sgy - th * th * sgg, th};
        }
        // dr = pred(c): the best grid value, refined by a parabola through its neighbours
        const int k5 = h - 3;
        std::array<double, kQ> J{};
        for (int q = 0; q < kQ; ++q) {
            double e = 0.0;
            for (size_t k = n0; k < n1; ++k) {
                e += wh(k, buf_[k].dr - buf_[k].stuck[k5][q], wsc).squaredNorm();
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
    mutable std::vector<Mat6> wk_;   // per-sample whitening (recomputed before every use)
    Mat3 wind_cov_ = Mat3::Zero();
    Vec6 base_ = Vec6::Zero(), var_ = Vec6::Ones();
    std::array<Vec6, 3> loss_f_;
    std::array<std::array<Vec6, kQ>, 5> stuck_f_;
    bool init_ = false, filt_init_ = false;
    double t_ = 0.0, held_ = 0.0, best_stat_ = 0.0, onset_ = -1.0;
    long var_n_ = 0;
    double t_declared_ = -1e9, decl_lag_ = 0.0;
    bool consistent_ = false;
    int early_leader_ = -1;
    int last_best_ = -1, best_ = -1, declared_h_ = -1;
    std::array<double, kH> stats_{}, theta_{};
    std::array<bool, kH> excluded_{};
    Act lo_ = Act::Constant(-1.0), hi_ = Act::Constant(1.0);
    FaultHypothesis result_;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_FAULT_DETECTOR_H
