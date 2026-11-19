#ifndef TILTROTOR_UNIFIED_CONTROL_AIR_DATA_H
#define TILTROTOR_UNIFIED_CONTROL_AIR_DATA_H

// Air data without a pitot tube: the wind is estimated from the force the
// airframe FEELS, through the same aerodynamic model the controller flies on.
//
//   measured:  y = m * R * a_spf                     (accelerometer, world frame)
//   model:     h(w, b) = R * ( F_total(u, R^T (v - w), omega) + b )
//
// STATES: the wind w (world, random walk; vertical weakly pulled to zero) AND a
// force bias b (body frame, slow random walk). The bias is what makes this
// robust. A force residual has two possible causes -- wind, or model error
// (thrust coefficient, mass, ...) -- and with the wind alone every model error
// was explained AS wind: a 4.7% thrust error put a 1.5 m/s "wind" into a hover,
// and during an acceleration the estimate then followed the ground speed to
// 14.5 m/s (the controller believed it was flying at 1 m/s at 15 m/s), because
// at low estimated airspeed the force barely depends on the wind and the
// allocator's rotor speeds -- chosen at that airspeed -- make the wrong branch
// self-consistent. A body-fixed bias absorbs a constant model error; the wind
// is world-fixed, so any turn tells the two apart.
//
// THRUST SCALE k: h += R * k * sum(T_i * axis_i). A thrust-coefficient or mass
// error is PROPORTIONAL to the thrust, so it turns with the nacelles; an
// additive body bias does not. With the bias alone a 13% thrust deficit was
// absorbed as b_z in hover and then, the moment the nacelles tilted, its new
// body-x part (0.13 T sin(chi) ~ 0.5 N) was read as a 3 m/s tailwind: at
// hover the only wind sensitivity is the rotor in-plane drag, ~0.17 N per m/s.
//
// Gust statistics: the high-pass of the wind estimate (w - w_slow), LESS the
// estimator's own covariance, gives the gust covariance Sigma_w. The
// configuration solver turns it into the direct-force reserve.
//
// ROS-free, header-only.

#include <algorithm>
#include <cmath>

#include <eigen3/Eigen/Eigen>

#include "tiltrotor_unified_control/vehicle_model.h"

namespace unified {

struct AirDataConfig {
    double q_wind_xy = 0.3;    // wind random-walk density [m/s / sqrt(s)]
    double q_wind_z = 0.2;
    double q_bias = 0.05;      // force-bias random walk [N / sqrt(s)]
    double r_force_xy = 1.2;   // measurement std (vibration + model error) [N]
    double r_force_z = 3.0;    // thrust-model error lands on body z in hover
    double tau_wz = 5.0;       // vertical wind decays to zero with this time [s]
    double wind_max = 15.0;    // bound on |w| [m/s]
    double bias_max = 6.0;     // bound on |b| [N]
    double nis_gate = 25.0;    // reject a measurement with NIS above this
    // The gate must not be a one-way door. In SITL turbulence (2 Oct) the wind estimate
    // drifted 3 m/s at hover (unobservable there), and as speed built the innovation grew
    // until EVERY measurement was rejected: the estimate froze at +4.9 m/s against a true
    // -0.7 while the model's vertical residual reached -35 N, and the aircraft sank 7 m.
    // (Replayed with the TRUE wind the model's residual stayed within +-2 N: the model was
    // right, the gate locked the estimator out.) After reject_recovery_s of continuous
    // rejection, the wind covariance is reopened and the measurement accepted.
    double reject_recovery_s = 0.3;   // [s] (0: never recover, the old behaviour)
    double tau_mean = 10.0;    // slow mean of the wind [s]
    double tau_cov = 8.0;      // gust-covariance averaging [s]
    double converged_var = 2.0;   // horizontal wind variance below which the gust statistics run [m^2/s^2]
    double p0_xy = 6.0;           // initial horizontal wind std [m/s]
    double p0_bias = 5.0;         // initial force-bias std [N]: ~20% of weight, the plausible thrust/mass
                                  // model error. At 2 N a 13% thrust deficit was explained as a 4.5 m/s
                                  // "headwind" in hover (cheaper under the priors), and the estimate then
                                  // followed the ground speed through the acceleration.
    bool estimate_bias = true;
    bool estimate_thrust_scale = true;
    double p0_kt = 0.15;          // initial thrust-scale std (ct +-15%, mass +-8%)
    double q_kt = 0.005;          // thrust-scale random walk [1/sqrt(s)] (battery sag)
    double kt_max = 0.35;
    // The MEAN wind cannot change faster than this [m/s^2] (0: unbounded). A
    // wind estimate that keeps pace with an accelerating aircraft is exactly
    // the trap: at an estimated airspeed near zero, lift and drag have zero
    // slope with respect to the wind, so no residual -- not even 20 N of
    // unexplained lift -- can pull the estimate back.
    double wind_rate_max = 0.0;   // superseded by the trend constraint below (it starved gust tracking)
    double tau_wxy = 0.0;      // horizontal wind pulled toward zero with this time [s] (0: off)
    // LOW-AIRSPEED PULL: below v_obs the horizontal wind is barely observable (only the
    // rotor in-plane drag, ~0.17 N per m/s) and turbulence walks the estimate by metres
    // per second -- measured offline AND in SITL. Carried into an acceleration, a wrong
    // estimate is what engages the trap (SITL: 3 m/s off at hover -> 6.3 m/s off at
    // 11 m/s -> nacelles vertical, nose down, 13 m of sink). Pull the mean toward zero
    // there, weighted by (1 - V_air/v_obs). A real steady wind keeps V_air above v_obs.
    double tau_wlow = 5.0;     // [s] (0: off). SITL turbulence: 306 -> 14 cm on the trap case
    double v_obs = 4.0;        // [m/s]
    // ALONG-TRACK FREEZE: the trap is the wind estimate moving ALONG the direction of
    // travel while the aircraft changes speed (SITL turbulence, 20 m/s: +2.6 -> +4.9 m/s
    // against a true -0.7, rising at 1.5 m/s^2 while the aircraft accelerated at 2.4;
    // the controller then saw 5-8 m/s of airspeed at 11-14 and sank 7 m). Real wind
    // has no reason to accelerate with the aircraft, and the REFERENCE says when the
    // speed is changing: while its tangential acceleration exceeds a_freeze, the
    // along-track component of the mean-wind update is dropped. Cross-track and
    // vertical keep updating; at constant speed (turns included) along-track resumes.
    double a_freeze = 0.0;     // [m/s^2] (0: off). REJECTED (2 Oct): offline, a steady 5 m/s head/tailwind
                               // then diverges (173-283 cm vs 2-5): a real wind must be allowed to correct.
    // GUST state: zero-mean, first-order Gauss-Markov. It lets the airspeed
    // follow gusts (the models need it) while the rate-limited MEAN cannot
    // follow the aircraft's own acceleration -- a gust that tried to would
    // be pulled back to zero by its own dynamics within tau.
    bool gust_state = false;   // measured: helps some cases, breaks others; off
    // TREND CONSTRAINT (the trap guard): the estimate may deviate from a slow,
    // rate-limited trend by at most gust_dev_max per axis. Turbulence moves
    // the wind by gust-sized amounts around a slowly changing mean; a "wind"
    // that follows the aircraft to 15 m/s in 8 s does not. 0 disables.
    double trend_tau = 5.0;        // [s]
    double trend_rate_max = 0.3;   // [m/s^2]
    double gust_dev_max = 3.0;     // [m/s] per axis (~3 sigma of turbulence)
    // RELEASE AT DEPARTURE. In hover the wind is barely observable, and the guards above
    // (low-airspeed pull, trend constraint) hold whatever the estimate settled on -- right
    // or wrong. Settled wrong (SITL unified_mc4 d34: (+1.5, +3) against a true (-6, +3.5),
    // pinned by the pull because the ESTIMATED airspeed sat below v_obs), the acceleration
    // starts 8 m/s off, the trend cannot follow, and the controller flies on a wrong
    // airspeed (8.5 m lost). When the reference leaves hover the estimator is told
    // (release()): the wind covariance reopens and both guards stand down for
    // release_hold_s, so the estimate re-converges while the airspeed -- and with it
    // the wind's observability -- builds. 0 disables.
    double release_hold_s = 0.0;   // [s]. Offline (4 Oct, SITL takeoff prefix, 6 m/s + sigma 1): large
                                   // departures 5 -> 4 of 32 (shipped), not significant; kept off.
    double tau_gust_xy = 2.0, tau_gust_z = 1.0;     // [s]
    double sigma_gust_xy = 1.5, sigma_gust_z = 1.0; // stationary std [m/s]
};

class AirDataEstimator {
public:
    static constexpr int N = 10;  // mean wind (0-2), gust (3-5), force bias (6-8), thrust scale (9)
    using VecN = Eigen::Matrix<double, N, 1>;
    using MatN = Eigen::Matrix<double, N, N>;

    // Fault reconfiguration: a new model, states kept.
    void setModel(const VehicleModel &m) { model_ = m; }
    void configure(const VehicleModel &m, const AirDataConfig &c) {
        model_ = m;
        cfg_ = c;
        reset();
    }
    void reset() {
        wm_.setZero(); wg_.setZero(); b_.setZero(); kt_ = 0.0;
        trend_.setZero(); trend_init_ = false;
        w_slow_.setZero();
        P_.setZero();
        P_.diagonal() << cfg_.p0_xy * cfg_.p0_xy, cfg_.p0_xy * cfg_.p0_xy, 1.0,
            cfg_.sigma_gust_xy * cfg_.sigma_gust_xy, cfg_.sigma_gust_xy * cfg_.sigma_gust_xy,
            cfg_.sigma_gust_z * cfg_.sigma_gust_z,
            cfg_.p0_bias * cfg_.p0_bias, cfg_.p0_bias * cfg_.p0_bias, cfg_.p0_bias * cfg_.p0_bias,
            cfg_.p0_kt * cfg_.p0_kt;
        if (!cfg_.estimate_thrust_scale) { P_(9, 9) = 0.0; }
        if (!cfg_.gust_state) { P_.block<3, 3>(3, 3).setZero(); P_.block<3, 3>(3, 0).setZero(); P_.block<3, 3>(0, 3).setZero(); }
        if (!cfg_.estimate_bias) { P_.block<3, 3>(6, 6).setZero(); }
        sigma_ = Mat3::Identity() * 0.01;
        sigma_raw_ = sigma_;
        initialised_ = false;
        rejected_ = 0;
        recoveries_ = 0;
        release_left_ = 0.0;
        releases_ = 0;
        reject_time_ = 0.0;
    }

    // a_spf_b: measured specific force, body FLU [m/s^2]. v_W: ground velocity.
    // u: the modelled actuator state (the allocator's).
    // The reference is leaving hover: reopen the mean-wind covariance and stand the
    // guards down for release_hold_s (see AirDataConfig::release_hold_s).
    void release() {
        if (cfg_.release_hold_s <= 0.0) { return; }
        const Vec3 p0(cfg_.p0_xy * cfg_.p0_xy, cfg_.p0_xy * cfg_.p0_xy, 1.0);
        for (int i = 0; i < 2; ++i) {
            const double d = std::max(P_(i, i), p0(i));
            P_.row(i).setZero(); P_.col(i).setZero(); P_(i, i) = d;
        }
        release_left_ = cfg_.release_hold_s;
        ++releases_;
    }
    int releases() const { return releases_; }

    void update(const Vec3 &a_spf_b, const Vec3 &v_W, const Mat3 &R, const Vec3 &omega_b,
                const Act &u, double dt, const Vec3 &a_ref_W = Vec3::Zero()) {
        // ---- Predict ----
        MatN F = MatN::Identity();
        const double dz = std::exp(-dt / cfg_.tau_wz);
        F(2, 2) = dz;
        if (cfg_.tau_wxy > 0.0) { F(0, 0) = F(1, 1) = std::exp(-dt / cfg_.tau_wxy); }
        const Vec3 tg(cfg_.tau_gust_xy, cfg_.tau_gust_xy, cfg_.tau_gust_z);
        const Vec3 sg(cfg_.sigma_gust_xy, cfg_.sigma_gust_xy, cfg_.sigma_gust_z);
        Vec3 ag = Vec3::Ones();
        if (cfg_.gust_state) { for (int i = 0; i < 3; ++i) { ag(i) = std::exp(-dt / tg(i)); F(3 + i, 3 + i) = ag(i); } }
        wm_.z() *= dz;
        if (cfg_.tau_wxy > 0.0) { wm_.head<2>() *= F(0, 0); }
        if (release_left_ > 0.0) { release_left_ = std::max(0.0, release_left_ - dt); }
        if (cfg_.tau_wlow > 0.0 && cfg_.v_obs > 0.0 && release_left_ <= 0.0) {
            const double va = (v_W - (wm_ + wg_)).norm();
            const double wgt = std::clamp(1.0 - va / cfg_.v_obs, 0.0, 1.0);
            wm_.head<2>() *= std::exp(-dt * wgt / cfg_.tau_wlow);
        }
        if (cfg_.gust_state) { wg_ = wg_.cwiseProduct(ag); } else { wg_.setZero(); }
        P_ = F * P_ * F.transpose();
        P_(0, 0) += cfg_.q_wind_xy * cfg_.q_wind_xy * dt;
        P_(1, 1) += cfg_.q_wind_xy * cfg_.q_wind_xy * dt;
        P_(2, 2) += cfg_.q_wind_z * cfg_.q_wind_z * dt;
        if (cfg_.gust_state) {
            for (int i = 0; i < 3; ++i) { P_(3 + i, 3 + i) += sg(i) * sg(i) * (1.0 - ag(i) * ag(i)); }
        }
        if (cfg_.estimate_bias) {
            for (int i = 6; i < 9; ++i) { P_(i, i) += cfg_.q_bias * cfg_.q_bias * dt; }
        }
        if (cfg_.estimate_thrust_scale) { P_(9, 9) += cfg_.q_kt * cfg_.q_kt * dt; }

        // ---- Update ----
        const Vec3 y = model_.mass * (R * a_spf_b);
        Vec3 thrust_b = Vec3::Zero();
        auto h = [&](const Vec3 &w) {
            const Vec3 v_air_b = R.transpose() * (v_W - w);
            const RotorStates rs = rotorStates(model_, u, v_air_b, omega_b);
            Vec3 ft = Vec3::Zero();
            for (const auto &r : rs) { ft += r.thrust * r.axis; }
            thrust_b = ft;
            Wrench wr = propulsionWrench(model_, rs);
            wr += aeroWrench(model_, u, v_air_b, omega_b, rs);
            return Vec3(R * (wr.F + kt_ * ft + b_));
        };
        const Vec3 w = wm_ + wg_;
        Mat3 Hw;
        for (int j = 0; j < 3; ++j) {
            Vec3 d = Vec3::Zero();
            d(j) = 0.05;
            Hw.col(j) = (h(w + d) - h(w - d)) / 0.1;
        }
        const Vec3 h0 = h(w);   // last, so thrust_b is at the estimate
        Eigen::Matrix<double, 3, N> H = Eigen::Matrix<double, 3, N>::Zero();
        H.leftCols<3>() = Hw;
        if (cfg_.gust_state) { H.block<3, 3>(0, 3) = Hw; }
        if (cfg_.estimate_bias) { H.block<3, 3>(0, 6) = R; }
        if (cfg_.estimate_thrust_scale) { H.col(9) = R * thrust_b; }
        const Vec3 rb(cfg_.r_force_xy, cfg_.r_force_xy, cfg_.r_force_z);
        const Mat3 Rm = R * Eigen::Matrix3d(rb.cwiseProduct(rb).asDiagonal()) * R.transpose();
        const Vec3 nu = y - h0;
        const Mat3 S = H * P_ * H.transpose() + Rm;
        const Mat3 S_inv = S.inverse();
        nis_ = nu.dot(S_inv * nu);
        bool accept = nis_ < cfg_.nis_gate || !initialised_;
        Mat3 S_use_inv = S_inv;
        if (accept) {
            reject_time_ = 0.0;
        } else {
            reject_time_ += dt;
            if (cfg_.reject_recovery_s > 0.0 && reject_time_ >= cfg_.reject_recovery_s) {
                // Recovery: decorrelate the mean wind and reopen its covariance.
                const Vec3 p0(cfg_.p0_xy * cfg_.p0_xy, cfg_.p0_xy * cfg_.p0_xy, 1.0);
                for (int i = 0; i < 3; ++i) {
                    const double d = std::max(P_(i, i), p0(i));
                    P_.row(i).setZero(); P_.col(i).setZero(); P_(i, i) = d;
                }
                S_use_inv = (H * P_ * H.transpose() + Rm).inverse();
                trend_init_ = false;   // the trend held the wrong estimate too
                reject_time_ = 0.0;
                ++recoveries_;
                accept = true;
            }
        }
        if (accept) {
            const Eigen::Matrix<double, N, 3> K = P_ * H.transpose() * S_use_inv;
            const VecN dx = K * nu;
            Vec3 dwm = dx.head<3>();
            const double vh = v_W.head<2>().norm();
            if (cfg_.a_freeze > 0.0 && vh > 1.0) {
                const Eigen::Vector2d uh = v_W.head<2>() / vh;
                if (std::abs(a_ref_W.head<2>().dot(uh)) > cfg_.a_freeze) {
                    dwm.head<2>() -= dwm.head<2>().dot(uh) * uh;
                    frozen_ = true;
                } else { frozen_ = false; }
            } else { frozen_ = false; }
            if (cfg_.wind_rate_max > 0.0 && dwm.norm() > cfg_.wind_rate_max * dt) {
                dwm *= cfg_.wind_rate_max * dt / dwm.norm();
            }
            wm_ += dwm;
            if (cfg_.gust_state) { wg_ += dx.segment<3>(3); }
            if (cfg_.estimate_bias) { b_ += dx.segment<3>(6); }
            if (cfg_.estimate_thrust_scale) { kt_ += dx(9); }
            P_ = (MatN::Identity() - K * H) * P_;
            P_ = 0.5 * (P_ + P_.transpose());
        } else {
            ++rejected_;
        }
        if (wm_.norm() > cfg_.wind_max) { wm_ *= cfg_.wind_max / wm_.norm(); }
        for (int i = 0; i < 3; ++i) { wg_(i) = std::clamp(wg_(i), -3.0 * sg(i), 3.0 * sg(i)); }
        // Trend constraint.
        if (cfg_.gust_dev_max > 0.0 && release_left_ > 0.0) {
            trend_init_ = false;   // re-anchored on the re-converged estimate when the hold ends
        } else if (cfg_.gust_dev_max > 0.0) {
            if (!trend_init_) { trend_ = wm_ + wg_; trend_init_ = true; }
            Vec3 dtr = (1.0 - std::exp(-dt / cfg_.trend_tau)) * ((wm_ + wg_) - trend_);
            if (dtr.norm() > cfg_.trend_rate_max * dt) { dtr *= cfg_.trend_rate_max * dt / dtr.norm(); }
            trend_ += dtr;
            const Vec3 dev = (wm_ + wg_) - trend_;
            const Vec3 dev_c = dev.cwiseMax(-cfg_.gust_dev_max).cwiseMin(cfg_.gust_dev_max);
            wm_ += dev_c - dev;
        }
        if (b_.norm() > cfg_.bias_max) { b_ *= cfg_.bias_max / b_.norm(); }
        kt_ = std::clamp(kt_, -cfg_.kt_max, cfg_.kt_max);
        if (!wm_.allFinite() || !wg_.allFinite() || !b_.allFinite() || !std::isfinite(kt_)) { reset(); }

        // ---- Gust statistics (the wind estimate's high-pass, less its own
        // uncertainty). The controller can take them from its force observer
        // instead (UnifiedGains::gust_from_dob).
        if (!initialised_) { w_slow_ = wm_ + wg_; initialised_ = true; }
        const Vec3 wt = wm_ + wg_;
        const bool converged = (P_(0, 0) + P_(1, 1)) < cfg_.converged_var;
        if (!converged) {
            w_slow_ = wt;
        } else {
            w_slow_ += (1.0 - std::exp(-dt / cfg_.tau_mean)) * (wt - w_slow_);
            const Vec3 g = wt - w_slow_;
            sigma_raw_ += (1.0 - std::exp(-dt / cfg_.tau_cov)) * (g * g.transpose() - sigma_raw_);
        }
        const Mat3 Pw = P_.topLeftCorner<3, 3>() + P_.block<3, 3>(3, 3) + P_.block<3, 3>(0, 3) + P_.block<3, 3>(3, 0);
        sigma_ = sigma_raw_;
        for (int i = 0; i < 3; ++i) { sigma_(i, i) = std::max(0.0, sigma_raw_(i, i) - Pw(i, i)); }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (i != j) {
                    const double lim = std::sqrt(sigma_(i, i) * sigma_(j, j));
                    sigma_(i, j) = std::clamp(sigma_raw_(i, j), -lim, lim);
                }
            }
        }
    }

    Vec3 wind() const { return wm_ + wg_; }
    const Vec3 &windMean() const { return wm_; }
    const Vec3 &gust() const { return wg_; }
    const Vec3 &bias() const { return b_; }
    double thrustScale() const { return kt_; }
    bool alongTrackFrozen() const { return frozen_; }
    const Mat3 &gustCovariance() const { return sigma_; }
    Mat3 covariance() const { return P_.topLeftCorner<3, 3>(); }
    double nis() const { return nis_; }
    int rejected() const { return rejected_; }
    int recoveries() const { return recoveries_; }
    // Overrides the gust covariance (a test, or a known turbulence level).
    void setGustCovariance(const Mat3 &s) { sigma_ = s; sigma_raw_ = s; }

private:
    VehicleModel model_;
    AirDataConfig cfg_;
    Vec3 wm_ = Vec3::Zero(), wg_ = Vec3::Zero(), b_ = Vec3::Zero();
    double kt_ = 0.0;
    bool frozen_ = false;
    Vec3 trend_ = Vec3::Zero();
    bool trend_init_ = false;
    Vec3 w_slow_ = Vec3::Zero();
    MatN P_ = MatN::Identity();
    Mat3 sigma_ = Mat3::Identity() * 0.01;
    Mat3 sigma_raw_ = Mat3::Identity() * 0.01;
    double nis_ = 0.0;
    int rejected_ = 0;
    int recoveries_ = 0;
    double release_left_ = 0.0;
    int releases_ = 0;
    double reject_time_ = 0.0;
    bool initialised_ = false;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_AIR_DATA_H
