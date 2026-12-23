#ifndef TILTROTOR_UNIFIED_CONTROL_HEADROOM_H
#define TILTROTOR_UNIFIED_CONTROL_HEADROOM_H

// CALIBRATED HEADROOM for the fast force channel.
//
// The configuration layer (slow: attitude, ~0.3 s) plans a propulsive force
// F_plan (body x-z: the tiltrotor's tilt and thrust cannot make side force).
// The fast channel (tilt servos ~30 ms, rotors ~36 ms) is then asked, every
// cycle, for F_dem = F_plan + delta: gusts, model error, attitude lag. It can
// deliver F_dem only inside its attainable set
//
//     C = { F : n_up . F >= 0,  n_back . F >= 0,  |F| <= T_max }
//
// (lift upward, forward of the nacelles' backward stop, under the thrust
// bound). The configuration keeps F_plan inside C TIGHTENED by a margin m_i
// on each constraint, and this class sizes the margins so that
//
//     P( F_dem violates constraint i | F_plan inside C ) ~= eps_i.
//
// Shape: the second moment of delta, measured online (no aerodynamic
// admittance model in the way), projected on each constraint's unit normal:
//
//     m_i = kappa_i * sqrt( n_i' M n_i ),    M = E[delta delta'] (EWMA).
//
// Scale: with kappa_i = z_{1-eps} this is the Gaussian chance constraint
// (mode 1). It is not calibrated on the vehicle -- delta is heavy-tailed and
// correlated (measured 3-8 % against a designed 0.6 %) -- so in mode 2 kappa_i
// is CALIBRATED online by adaptive conformal inference (Gibbs & Candes 2021):
//
//     kappa_i <- clip( kappa_i + gamma * (err_i - eps_i), kappa_min, kappa_max )
//
// on the violation indicator err_i, counted only while the plan is inside C
// (a plan already outside C is not a headroom failure, and no margin fixes
// it). Summing the update gives, for any sequence of disturbances,
//
//     | (1/T) sum_t err_i(t) - eps_i |  <=  (kappa_max - kappa_min + gamma) / (gamma * T)
//
// as long as the clip is not binding (the tightened set stays feasible): the
// long-run violation rate converges to eps_i whatever the distribution.
//
// ROS-free, header-only.

#include <algorithm>
#include <array>
#include <cmath>

#include <eigen3/Eigen/Eigen>

namespace unified {

struct HeadroomConfig {
    int mode = 0;               // 0: legacy per-axis reserve (config_solver.h); 1: Gaussian on the measured deviation;
                                // 2: measured deviation, ACI-calibrated; 3: MODEL-shaped (predicted gust-force
                                // covariance, setShape), ACI-calibrated
    double eps = 0.01;          // target violation probability per constraint per control cycle
    double kappa_min = 0.0;
    double kappa_max = 6.0;
    double gamma = 0.05;        // ACI step [kappa per cycle]
    double tau_cov = 4.0;       // second-moment averaging [s]
    double margin_max = 10.0;   // [N]
    double min_var = 0.01;      // floor on the projected variance [N^2]
    // Centred: m_i = kappa_i sigma_i - n_i . mu with the deviation's mean mu and
    // centred covariance (exact for the linear constraints: the distance after the
    // deviation is d + n . delta). Uncentred: m_i = kappa_i sqrt(n' E[dd'] n), which
    // turns a persistent bias into a SYMMETRIC margin (it protects both sides of a
    // constraint even when the bias points inward).
    bool centered = false;   // measured (11 Oct): centred lost 23/53 nominal cells -- the mean is the plan's own, a loop
    // What kappa is calibrated ON (mode 2).
    //  0: the CONSTRAINT violation, counted while the plan is inside C (the original form). Its guarantee is on
    //     the violation rate, but the indicator depends on where the plan sits: a plan stuck short of its
    //     margin keeps violating whatever kappa is, and kappa ratchets to its clip (mc8 d35).
    //  1: the margin as a QUANTILE PREDICTOR of the projected deviation: exceed_i = (-n_i . delta > kappa_i
    //     sigma_i), sigma_i from the second moment BEFORE this cycle's deviation is seen. Independent of the
    //     plan, so it cannot be driven by a plan that does not achieve its margin; a constraint violation then
    //     needs an exceedance OR a cycle whose plan fell short of its margin (counted: shortfall).
    int score = 0;
    // The configuration prices margins softly, so it may sit a little short of one: a plan within tol of its
    // margin (tol = max(shortfall_tol, 10 % of it)) still counts as achieving it, and the calibrated threshold
    // is the margin minus the same tol, so that, cycle by cycle, VIOLATION => EXCEEDANCE OR SHORTFALL
    // (Proposition 2). A margin clipped at margin_max is not the calibrated one and counts as a shortfall.
    double shortfall_tol = 0.1;   // [N]
    // Margin GROWTH limited to the configuration layer's bandwidth [N/s] (0 = off): the margin is an input of
    // the slow layer, which cannot act on content faster than its ~0.3 s attitude response; a latency transient
    // inflates the measured moment within a second (mc8 d35: 2.6 -> 10 N in 0.6 s). Decreases are immediate.
    // Proposition 1 holds for ANY margin sequence, so this changes efficiency, not the guarantee; a margin
    // held below its calibrated value by the limit counts as a shortfall (it is not the calibrated one).
    double margin_rate_max = 0.0;
    // Per-limit scale of the applied margin (lift, backward stop, thrust); 1 = the calibrated margin.
    std::array<double, 3> scale{{1.0, 1.0, 1.0}};
    // PRICED risk (score 1; 0 = off, every limit at eps). The calibration step is the subgradient step on
    //     c m + max(0, s - m),   m = kappa sigma, s the deviation toward the limit,
    // with c = eps: eps is the price of one newton of margin counted in newtons of missing force. With
    // price_lambda > 0 the price is the configuration problem's own marginal rotor power [W/N]
    // (ConfigDiagnostics::margin_price) over price_lambda, the power accepted to avoid one missing newton.
    double price_lambda = 0.0;     // [W/N]
    double price_eps_min = 0.01, price_eps_max = 0.3;
};

class Headroom {
public:
    static constexpr int kUp = 0, kBack = 1, kMax = 2;

    void configure(const HeadroomConfig &c) {
        cfg_ = c;
        reset();
    }
    void reset() {
        M_.setZero(); C_.setZero(); mu_.setZero();
        init_ = false;
        const double z = gaussQuantile(1.0 - cfg_.eps);
        kappa_.fill(std::clamp(z, cfg_.kappa_min, cfg_.kappa_max));
        n_plan_ok_ = 0;
        viol_count_.fill(0);
        viol_.fill(false);
        plan_ok_ = false;
        exceed_.fill(false); short_.fill(false);
        exceed_count_.fill(0); short_count_.fill(0);
        n_cycles_ = 0;
        m_slew_.fill(0.0);
        eps_.fill(cfg_.eps);
    }
    // Priced risk: the marginal power [W/N] of each limit's margin this cycle.
    void setPrices(const Eigen::Vector3d &p) {
        if (cfg_.price_lambda <= 0.0 || !p.allFinite()) { return; }
        for (int i = 0; i < 3; ++i) {
            eps_[i] = std::clamp(p(i) / cfg_.price_lambda, cfg_.price_eps_min, cfg_.price_eps_max);
        }
    }
    double risk(int i) const { return eps_[i]; }
    const HeadroomConfig &config() const { return cfg_; }

    // INWARD unit normals (body x-z coordinates) at backward-stop angle b [rad]
    // (b < 0: the stop lies behind vertical). F_xz = (Fx, Fz). For the thrust bound
    // the inward normal points at the origin.
    static Eigen::Vector2d normal(int i, const Eigen::Vector2d &F, double b) {
        if (i == kUp) { return Eigen::Vector2d(0.0, 1.0); }
        if (i == kBack) { return Eigen::Vector2d(std::cos(b), -std::sin(b)); }
        const double n = F.norm();
        return (n > 1e-6) ? Eigen::Vector2d(-F / n) : Eigen::Vector2d(0.0, -1.0);
    }
    // Signed distance to constraint i (>= 0 inside).
    static double distance(int i, const Eigen::Vector2d &F, double b, double t_max) {
        if (i == kUp) { return F.y(); }
        if (i == kBack) { return std::cos(b) * F.x() - std::sin(b) * F.y(); }
        return t_max - F.norm();
    }

    // One cycle: the planned and the demanded propulsive force (body x-z),
    // the stop angle and thrust bound in force this cycle. Updates the second
    // moment and (mode 2) the calibration.
    void update(const Eigen::Vector2d &F_plan, const Eigen::Vector2d &F_dem, double b, double t_max, double dt) {
        const Eigen::Vector2d d = F_dem - F_plan;
        if (!d.allFinite()) { return; }
        if (cfg_.score == 1) { updateDeviationScore(F_plan, F_dem, d, b, t_max, dt); return; }
        const double a = 1.0 - std::exp(-dt / std::max(cfg_.tau_cov, dt));
        if (!init_) { M_ = d * d.transpose(); mu_ = d; C_.setZero(); init_ = true; }
        else {
            M_ += a * (d * d.transpose() - M_);
            mu_ += a * (d - mu_);
            C_ += a * ((d - mu_) * (d - mu_).transpose() - C_);
        }
        plan_ok_ = true;
        for (int i = 0; i < 3; ++i) { if (distance(i, F_plan, b, t_max) < 0.0) { plan_ok_ = false; } }
        viol_.fill(false);
        if (!plan_ok_) { return; }
        ++n_plan_ok_;
        for (int i = 0; i < 3; ++i) {
            viol_[i] = distance(i, F_dem, b, t_max) < 0.0;
            if (viol_[i]) { ++viol_count_[i]; }
            if (cfg_.mode >= 2) {
                kappa_[i] = std::clamp(kappa_[i] + cfg_.gamma * ((viol_[i] ? 1.0 : 0.0) - cfg_.eps),
                                       cfg_.kappa_min, cfg_.kappa_max);
            }
        }
    }

    // Score 1: the predictor is made from the moment BEFORE this cycle (predict, then observe), the
    // calibration runs every cycle, and violations and shortfalls are counted for reporting.
    void updateDeviationScore(const Eigen::Vector2d &F_plan, const Eigen::Vector2d &F_dem, const Eigen::Vector2d &d,
                              double b, double t_max, double dt) {
        std::array<double, 3> pred{{0.0, 0.0, 0.0}};
        std::array<double, 3> applied{{0.0, 0.0, 0.0}};
        for (int i = 0; i < 3; ++i) {
            const Eigen::Vector2d n = normal(i, F_plan, b);
            const double var = std::max(init_ ? n.dot(M_ * n) : cfg_.min_var, cfg_.min_var);
            pred[i] = kappa_[i] * std::sqrt(var);
            applied[i] = (cfg_.margin_rate_max > 0.0) ? m_slew_[i] : std::clamp(pred[i], 0.0, cfg_.margin_max);
        }
        const double a = 1.0 - std::exp(-dt / std::max(cfg_.tau_cov, dt));
        if (!init_) { M_ = d * d.transpose(); mu_ = d; C_.setZero(); init_ = true; }
        else {
            M_ += a * (d * d.transpose() - M_);
            mu_ += a * (d - mu_);
            C_ += a * ((d - mu_) * (d - mu_).transpose() - C_);
        }
        ++n_cycles_;
        plan_ok_ = true;
        for (int i = 0; i < 3; ++i) { if (distance(i, F_plan, b, t_max) < 0.0) { plan_ok_ = false; } }
        if (plan_ok_) { ++n_plan_ok_; }
        for (int i = 0; i < 3; ++i) {
            const Eigen::Vector2d n = normal(i, F_plan, b);
            const double tol = std::max(cfg_.shortfall_tol, 0.1 * pred[i]);
            // Score: the deviation toward the constraint. Linear for lift and the stop; for the circular
            // thrust bound the exact radial excess (its tangent would miss violations made by curvature).
            const double score = (i == kMax) ? (F_plan + d).norm() - F_plan.norm() : -n.dot(d);
            exceed_[i] = score > pred[i] - tol;
            if (exceed_[i]) { ++exceed_count_[i]; }
            const double dist = distance(i, F_plan, b, t_max);
            short_[i] = applied[i] < std::min(pred[i], cfg_.margin_max) - tol || pred[i] > cfg_.margin_max ||
                        dist < applied[i] - tol;
            if (short_[i]) { ++short_count_[i]; }
            viol_[i] = plan_ok_ && distance(i, F_dem, b, t_max) < 0.0;
            if (viol_[i]) { ++viol_count_[i]; }
            if (cfg_.mode >= 2) {
                kappa_[i] = std::clamp(kappa_[i] + cfg_.gamma * ((exceed_[i] ? 1.0 : 0.0) - eps_[i]),
                                       cfg_.kappa_min, cfg_.kappa_max);
            }
        }
        if (cfg_.margin_rate_max > 0.0) {
            for (int i = 0; i < 3; ++i) {
                const Eigen::Vector2d n = normal(i, F_plan, b);
                const double target = std::clamp(kappa_[i] * std::sqrt(std::max(n.dot(M_ * n), cfg_.min_var)),
                                                 0.0, cfg_.margin_max);
                m_slew_[i] = std::min(target, m_slew_[i] + cfg_.margin_rate_max * dt);
            }
        }
    }
    bool exceeded(int i) const { return exceed_[i]; }
    bool shortfall(int i) const { return short_[i]; }
    long cycleCount() const { return n_cycles_; }
    long exceedCount(int i) const { return exceed_count_[i]; }
    long shortfallCount(int i) const { return short_count_[i]; }

    // Margin on constraint i, evaluated along its normal at force F (the
    // radial constraint's normal depends on where F is).
    double margin(int i, const Eigen::Vector2d &F, double b) const {
        if (cfg_.mode == 0) { return 0.0; }
        const Eigen::Vector2d n = normal(i, F, b);
        if (cfg_.mode == 3) {
            const double var = std::max(n.dot(shape_ * n), cfg_.min_var);
            return std::clamp(kappa_[i] * std::sqrt(var), 0.0, cfg_.margin_max);
        }
        if (cfg_.centered) {
            const double var = std::max(n.dot(C_ * n), cfg_.min_var);
            return std::clamp(kappa_[i] * std::sqrt(var) - n.dot(mu_), 0.0, cfg_.margin_max);
        }
        if (cfg_.margin_rate_max > 0.0 && cfg_.score == 1) { return m_slew_[i]; }
        const double var = std::max(n.dot(M_ * n), cfg_.min_var);
        return std::clamp(kappa_[i] * std::sqrt(var), 0.0, cfg_.margin_max);
    }

    // Mode 3: the predicted covariance of the gust force on the propulsion (body x-z).
    void setShape(const Eigen::Matrix2d &S) { if (S.allFinite()) { shape_ = S; } }
    double kappa(int i) const { return kappa_[i]; }
    const Eigen::Matrix2d &secondMoment() const { return M_; }
    bool planOk() const { return plan_ok_; }
    bool violated(int i) const { return viol_[i]; }
    long planOkCount() const { return n_plan_ok_; }
    long violationCount(int i) const { return viol_count_[i]; }

    // Inverse standard normal CDF (Acklam's rational approximation, |err| < 1.2e-9).
    static double gaussQuantile(double p) {
        p = std::clamp(p, 1e-12, 1.0 - 1e-12);
        static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                   1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
        static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                   6.680131188771972e+01, -1.328068155288572e+01};
        static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                   -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
        static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                   3.754408661907416e+00};
        const double pl = 0.02425;
        if (p < pl) {
            const double q = std::sqrt(-2 * std::log(p));
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                   ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        }
        if (p > 1 - pl) {
            const double q = std::sqrt(-2 * std::log(1 - p));
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                   ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        }
        const double q = p - 0.5, r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }

private:
    HeadroomConfig cfg_;
    Eigen::Matrix2d M_ = Eigen::Matrix2d::Zero();
    Eigen::Matrix2d C_ = Eigen::Matrix2d::Zero();
    Eigen::Vector2d mu_ = Eigen::Vector2d::Zero();
    Eigen::Matrix2d shape_ = Eigen::Matrix2d::Zero();
    bool init_ = false;
    std::array<double, 3> kappa_{{2.33, 2.33, 2.33}};
    std::array<bool, 3> viol_{{false, false, false}};
    std::array<long, 3> viol_count_{{0, 0, 0}};
    long n_plan_ok_ = 0;
    bool plan_ok_ = false;
    std::array<bool, 3> exceed_{{false, false, false}}, short_{{false, false, false}};
    std::array<long, 3> exceed_count_{{0, 0, 0}}, short_count_{{0, 0, 0}};
    long n_cycles_ = 0;
    std::array<double, 3> m_slew_{{0.0, 0.0, 0.0}};
    std::array<double, 3> eps_{{0.01, 0.01, 0.01}};
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_HEADROOM_H
