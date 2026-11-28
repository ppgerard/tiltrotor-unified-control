#ifndef TILTROTOR_UNIFIED_CONTROL_FAULT_DETECTOR_H
#define TILTROTOR_UNIFIED_CONTROL_FAULT_DETECTOR_H

// Actuator fault detection and isolation from the wrench residual, with no
// actuator feedback (the T2 has no RPM telemetry and no servo position).
//
// Residual. The controller's observers form r = measured - modelled wrench
// (force in world axes, moment in body axes, each through its observer filter);
// the detector passes the modelled wrench through the sensor's filters as well
// (synchronisation), so a fast manoeuvre leaves no lag error in it.
// dr = r - b, b a slow baseline of r (steady wind and model error), frozen from
// the onset of a suspected fault.
//
// Hypotheses. An actuator fault that starts at tau changes dr by the response
// of the SAME filters as the residual's to a wrench that appears at tau:
//   rotor i keeps 1 - th of its thrust:  dr = -th * LPF_tau(W(x) - W(x, rotor i off))   (linear in th)
//   actuator j's command is stuck at c: dr = LPF_tau(W(x, x_j = p_c) - W(x)),  p_c following the servo from
//                                         x_j(tau) to c (a seized servo: c = x_j(tau)); c on a grid
// LPF_tau is the measured path's dynamics started from zero at tau -- the
// sensor's own filters (the angular acceleration is a filtered derivative of the
// gyro), then the observer's filter: a step response, not the filters' steady
// output, since a test that decides within a few filter time constants of the
// onset would otherwise fit a half-developed residual to a fully developed shape
// and mis-size the fault. x is the modelled actuator state, so the
// shapes include what the controller does after the fault (it drives a stuck
// nacelle's modelled angle away from c). The stuck shape is evaluated exactly on
// a grid over the travel.
//
// Noise. Each sample is whitened by its covariance: a running variance of dr
// learned while nothing is suspected, plus the wind as a nuisance -- without a
// pitot the wind is an unmeasured input, and its effect on the residual grows
// with airspeed, so the controller's wind uncertainty is mapped through the
// model's wind sensitivity at that sample's state; the timing uncertainty
// between measurement and model the same way, along the model wrench's rate;
// and optionally the model's aerodynamic uncertainty (lift slope, stall angle).
//
// Test. A sequential generalised likelihood ratio test with an estimated change
// time. Every sample within the last `window` is a candidate change time tau,
// each keeping its own step-response shapes and its evidence against the
// baseline as it was at tau, with ONE parameter per hypothesis fitted to all of it:
//             L_h(tau) = sum |dr|^2 - min_theta sum |dr - shape_h(tau, theta)|^2 (whitened).
//   test:     when the best candidate's evidence exceeds `suspect` it becomes the
//             test, which keeps accumulating (beyond the window) while the baseline
//             and the variance are frozen; a fresher candidate whose evidence
//             overtakes the test's replaces it (a fault striking during an open
//             suspicion gets its own change time). Short candidates are what make
//             the change time sharp and keep a slow drift of the model error from
//             building evidence over long spans.
//   decision: the test's best hypothesis is declared when its evidence exceeds its
//             threshold and exceeds every other hypothesis' by `isolation` times
//             the threshold;
//   release / truncation: a test whose evidence falls below `suspect` is released;
//             one that has not led to a declaration within `horizon` of its change
//             time is not one of the modelled faults, and the baseline absorbs it.
// Thresholds per hypothesis scale with the cost of a wrong declaration and
// with the prior of a second fault right after a first.
//
// After a declaration the controller updates its model; correction() is the
// declared fault's step response through the MODEL path (the observer's filter
// only) since tau -- what the observers' filtered model would hold had the model
// included the fault from tau -- which the controller adds to its observers'
// filtered model so the residual (and its disturbance estimates) agree with the
// new model at once, instead of after the filters' time constants. ROS-free.

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <string>
#include <utility>

#include <Eigen/Dense>

#include "tiltrotor_unified_control/vehicle_model.h"

namespace unified {

struct FaultDetectorConfig {
    double window = 0.4;          // candidate change times over the last `window` (also the refits' span) [s]
    double horizon = 3.0;         // a test's longest life before truncation [s]
    double baseline_tau = 3.0;    // baseline of the residual [s]
    // The baseline as a local linear trend (level and slope, critically damped at 1 / baseline_tau) instead of a
    // constant: a residual that DRIFTS (model mismatch changing with the flight condition, as through a conversion in
    // Gazebo) is followed without lag and, while a test is open, extrapolated -- a drift is not a step. false: the
    // constant baseline (bit-exact).
    bool baseline_trend = false;
    // The baseline as c + K phi: c the constant (baseline_tau), phi the model's own AERODYNAMIC and ROTOR wrenches
    // through the measured path, K a scale per axis on each (two per axis), fitted over scale_tau on the high-passed
    // residual against the high-passed phi, with a prior at zero. A model error that scales with the model's own wrench
    // (an aerodynamic error growing with dynamic pressure through a conversion) is then followed as the flight condition
    // changes, and attributed to no actuator. false: the constant baseline (bit-exact).
    bool scale_baseline = false;
    double scale_tau = 30.0;      // [s]
    double scale_sigma_aero = 0.2, scale_sigma_rotor = 0.1;
    double var_tau = 20.0;        // running variance of the residual change [s]
    double var_floor_f = 0.05;    // variance floors: force [N^2], moment [(N m)^2]
    double var_floor_m = 0.0004;
    // The sensor's filters on the measured path, before the observer's: two first-order stages each on the force
    // rows (the specific force) and the moment rows (the angular acceleration); <= 0 = none. The offline simulator
    // differentiates the gyro through two 30 Hz first-order stages. PX4 low-passes the gyro at IMU_GYRO_CUTOFF
    // (40 Hz, second order) and its derivative at IMU_DGYRO_CUTOFF (20 Hz, first order): about 3 ms more delay, so
    // on PX4 set this to match its chain. The specific force is not low-passed.
    double meas_f_hz = 0.0;
    double meas_m_hz = 30.0;
    double threshold = 2900.0;    // evidence against no fault, to declare (1.5 x the largest fault-free statistic offline)
    double suspect = 375.0;       // evidence that opens a test (baseline and variance frozen while one is open)
    // Evidence margin over every other hypothesis, to declare, as a fraction of the threshold: both are in the same
    // evidence units, which a calibration on another plant rescales (the fault-free statistic, hence the threshold,
    // grows with the model's mismatch), so the margin must scale with it.
    double isolation = 1.0 / 3.0;
    double min_loss = 0.25;       // smallest thrust fraction lost that is a fault
    double min_dev = 0.05;        // smallest |c - x| that is a stuck actuator [rad]
    double warmup = 5.0;          // no decision before the variance has settled [s]
    // Threshold factor per hypothesis (decision cost): a missed elevator or rudder jam costs nothing (flown
    // passively neither ever departed), a wrong one does (at speed both mainly yaw, as a weak front rotor does).
    std::array<double, 8> factor{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0}};
    // The factor scales the isolation margin instead of the threshold: the cost of a wrong elevator or rudder
    // declaration is its CONFUSION with a weak front rotor at speed, which is what isolation measures; on the
    // threshold it left a well-isolated rudder jam undeclared, absorbed into the baseline, and misattributed later.
    bool factor_on_isolation = true;
    // A declaration needs its PARAMETER isolated as well as its hypothesis: the fitted value must beat every value more
    // than the resolution away by the isolation margin. A rate-limited runaway fits every jam value beyond the angle it
    // has reached equally well until it stops, so its value is not identified before then; a seized servo is at once.
    bool param_isolation = true;
    double param_res_loss = 0.0;    // [1] (0: losses exempt -- a loss size is identified with the loss and refined after)
    double param_res_jam = 0.15;    // [rad]
    // Threshold factor for a further fault within `second_hold` of a declaration (prior: two independent
    // actuator faults seconds apart are rare).
    double second_factor = 10.0;
    double second_hold = 5.0;     // [s]
    // Wind nuisance: covariance diag(var) + k J_w Sigma_w J_w^T per sample (0: per-channel variance only).
    double wind_nuisance = 1.0;   // k
    double wind_fd = 0.5;         // finite-difference step for J_w [m/s]
    bool wind_airdata = true;     // Sigma_w includes the air-data mean-wind covariance (read by the controller)
    // Aerodynamic model uncertainty as a nuisance, the same way (0: off): the lift slope (relative) and the stall angle
    // of every lifting surface, mapped through the model's sensitivity at the sample's state. Away from stall the
    // stall-angle sensitivity vanishes, so the term acts where the model switches regimes.
    // Timing uncertainty as a nuisance: the measurement and the modelled actuator state are synchronised only to within
    // the delay model's accuracy, so a fast-changing wrench leaves an error of its rate times that offset; rank one
    // along the rate of the synchronised model path (0: off) [s].
    double latency_sigma = 0.005;
    double aero_nuisance = 1.0;   // k
    double sigma_cla = 0.10;      // [1]
    double sigma_stall = 2.0 * M_PI / 180.0;   // [rad]
    // The model's error as a PERSISTENT nuisance: a GLR with nuisance parameters. Every hypothesis, and the no-fault
    // one, also fits an error of each uncertain model parameter below, with a Gaussian prior of that sigma. The baseline
    // has absorbed the model error up to a test's change time, so a parameter error explains only the residual's
    // CHANGE since then -- through the change of that parameter's sensitivity as the flight condition moves -- while a
    // fault is a step at the change time: the two stay separable even for the same rotor. The per-sample nuisances
    // above treat an error as white; a model error is not, and accumulates in the test's sum regardless. Control-
    // surface effectiveness is deliberately NOT a nuisance: a surface seized where it is IS its effectiveness going to
    // zero after the change time, so it would cap that hypothesis' evidence. false: bit-exact without.
    bool model_nuisance = false;
    // The wind estimate's error as a PERSISTENT nuisance, through the same evidence path (0: off, bit-exact; ignored
    // when model_nuisance is on). The per-sample wind term above treats the error as white, but a gust lasts seconds
    // and a test sums them. Every hypothesis also fits the error's LEVEL at the change time, which reaches the residual
    // through the change of the wind sensitivity since then, and its CHANGE since the change time, through the
    // sensitivity itself; both constant over a test, Gaussian priors of these sigmas per world axis.
    double wind_persist_level = 0.0;    // [m/s]
    double wind_persist_change = 0.0;   // [m/s]
    double sn_k = 0.10;                    // the rotors' thrust constant [relative]
    // ... as ONE parameter for the three rotors (aircraft-level). Per rotor, it is collinear with that rotor's loss:
    // after a loss the controller spins the rotor up, and "it gives less than modelled" times its thrust change since
    // the change time explains the loss at a prior cost far below any threshold (measured: a tail-rotor loss in the
    // conversion no longer declared, a cruise front-rotor loss declared 1.8 s late). A single-rotor fault cannot mimic
    // the common parameter: the controller holds the total thrust.
    bool sn_k_per_rotor = false;
    double sn_km = 0.30;                    // the rotors' drag-torque constant [relative]
    double sn_cla = 0.10;                   // the surfaces' lift slope [relative]
    double sn_stall = 2.0 * M_PI / 180.0;   // the surfaces' stall angle [rad]
    double sn_cda = 0.15;                   // the non-lifting drag areas [relative]
    double sn_j0 = 0.15;                    // the rotors' advance ratio of zero thrust (inflow law) [relative]
    double sn_slip = 0.30;                  // the slipstream's wake gain [relative]
    double sn_cmq = 1.5e-3;                 // a pitching moment proportional to the dynamic pressure [N m/Pa]
};

struct FaultHypothesis {
    enum Kind { kNone = 0, kLoss, kStuck } kind = kNone;
    int act = -1;
    double value = 0.0;           // loss: remaining fraction; stuck: the value [rad]
    double position = 0.0;        // stuck: where the actuator is now, on its way to the value [rad]
    double stat = 0.0;
};

class FaultDetector {
public:
    using Vec6 = Eigen::Matrix<double, 6, 1>;
    using Mat6 = Eigen::Matrix<double, 6, 6>;
    static constexpr int kH = 3 + 5;   // rotor losses w0..w2; stuck chi0, chi1, aileron channel, elevator, rudder
    static constexpr int kQ = 13;      // grid of stuck values over each actuator's travel
    static constexpr int kP = 10;      // model-nuisance parameters (model_nuisance)
    using MatP = Eigen::Matrix<double, 6, kP>;
    using MatPP = Eigen::Matrix<double, kP, kP>;
    using VecP = Eigen::Matrix<double, kP, 1>;

    void configure(const FaultDetectorConfig &c, const VehicleModel &m) { cfg_ = c; setModel(m); reset(); }
    void setModel(const VehicleModel &m) { m_ = m; }
    // The actuators' travel (the stuck-value grid spans it).
    void setLimits(const Act &lo, const Act &hi) { lo_ = lo; hi_ = hi; }
    // The actuators' dynamics: a jam is a stuck COMMAND, the position following the servo from where it was.
    void setActuatorDynamics(const Act &tau, const Act &rate) { act_tau_ = tau; act_rate_ = rate; }
    void reset() {
        init_ = false; t_ = 0.0; filt_init_ = false; clearEvidence();
        result_ = FaultHypothesis(); stats_.fill(0.0); theta_.fill(0.0);
        var_ << cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_m, cfg_.var_floor_m, cfg_.var_floor_m;
        var_n_ = 0;
    }
    // The wind uncertainty (world axes, (m/s)^2), projected onto the positive semi-definite cone (the gust
    // estimate is not always PSD).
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

    // One cycle. r_obs: the observers' residual [F (N, world axes); M (N m, body axes)]; R: body to world; x: the
    // modelled actuator state the residual was formed with; v_air_b, omega: as in the model evaluation; a_f, a_m: the
    // observers' filter coefficients per cycle (force, moment). Returns true on the cycle a fault is declared.
    bool update(const Vec6 &r_obs, const Act &x, const Vec3 &v_air_b, const Vec3 &omega, const Mat3 &R, double dt,
                bool airborne, double a_f, double a_m) {
        t_ += dt;
        if (!airborne) { init_ = false; filt_init_ = false; sync_init_ = false; sb_init_ = false; nf_init_ = false; clearEvidence(); return false; }
        auto pack = [&R](const Wrench &w) { Vec6 v; v << R * w.F, w.M; return v; };
        const Vec6 w0 = pack(totalWrench(m_, x, v_air_b, omega));
        // The measured path's sensor stages per cycle, and the residual with its model path synchronised: the
        // observers filter the model through their own filter only, while the measurement has also passed the
        // sensor's; the difference is a lag error in every fast manoeuvre, which would read as evidence.
        const double sf = cfg_.meas_f_hz > 0.0 ? 1.0 - std::exp(-dt * 2.0 * M_PI * cfg_.meas_f_hz) : 1.0;
        const double sm = cfg_.meas_m_hz > 0.0 ? 1.0 - std::exp(-dt * 2.0 * M_PI * cfg_.meas_m_hz) : 1.0;
        // The rotors' gyroscopic torque for the MODELLED actuator motion: the observers' model leaves it out, the
        // measurement contains it (a nacelle slewing at the servo's 600 deg/s makes ~1 N m), so the detector takes
        // it out of its residual through the measured path.
        if (!sync_init_ || xprev_reset_) { x_prev_ = x; xprev_reset_ = false; }   // a reconfigured model state jumps: no rate
        const Eigen::Vector2d tr_model = (x.segment<2>(CHI0) - x_prev_.segment<2>(CHI0)) / dt;
        const Vec3 g_model = gyroscopicTorque(m_, x, tr_model, omega);
        Vec6 g6; g6 << Vec3::Zero(), g_model;
        if (!sync_init_) { ms1_ = ms2_ = mso_ = mo_ = w0; g1_ = g2_ = gso_ = g6; sync_init_ = true; }
        const Vec6 mso_prev = mso_;
        lpf(ms1_, w0, sf, sm); lpf(ms2_, ms1_, sf, sm); lpf(mso_, ms2_, a_f, a_m); lpf(mo_, w0, a_f, a_m);
        lpf(g1_, g6, sf, sm); lpf(g2_, g1_, sf, sm); lpf(gso_, g2_, a_f, a_m);
        const Vec6 w_rate = (mso_ - mso_prev) / dt;   // the residual's model path's rate (timing nuisance)
        const Vec6 r = r_obs + mo_ - mso_ - gso_;
        // the model-nuisance sensitivities through the measured path (a model error reaches the residual there)
        if (nuisanceOn()) {
            const MatP Jn = nuisanceSensitivity(x, v_air_b, omega, R, pack);
            if (!nf_init_) { nf1_ = nf2_ = nf_ = Jn; nb_ = Jn; nf_init_ = true; }
            lpfP(nf1_, Jn, sf, sm); lpfP(nf2_, nf1_, sf, sm); lpfP(nf_, nf2_, a_f, a_m);
        }
        // the model's aerodynamic and rotor wrenches through the measured path (the scale baseline's basis)
        Vec6 phiA = Vec6::Zero(), phiR = Vec6::Zero();
        if (cfg_.scale_baseline) {
            const RotorStates rs0 = rotorStates(m_, x, v_air_b, omega);
            const Vec6 wa = pack(aeroWrench(m_, x, v_air_b, omega, rs0)), wr = pack(propulsionWrench(m_, rs0));
            if (!sb_init_) {
                sa1_ = sa2_ = saf_ = saLP_ = wa; sr1_ = sr2_ = srf_ = srLP_ = wr; rLP_ = r; sb_init_ = true;
                if (!sb_fit_) { for (int ch = 0; ch < 6; ++ch) { sbL_[ch].setZero(); sbE_[ch].setZero(); } sb_fit_ = true; }
            }
            lpf(sa1_, wa, sf, sm); lpf(sa2_, sa1_, sf, sm); lpf(saf_, sa2_, a_f, a_m);
            lpf(sr1_, wr, sf, sm); lpf(sr2_, sr1_, sf, sm); lpf(srf_, sr2_, a_f, a_m);
            phiA = saf_; phiR = srf_;
        }
        if (!init_) { base_ = r; nb_ = nf_; init_ = true; }
        Sample smp;
        Shapes3 lraw;
        ShapesQ sraw;
        if (cfg_.baseline_trend) { base_ += base_rate_ * dt; }   // the trend's prediction (also while a test is open)
        const Vec6 sbp = cfg_.scale_baseline ? Vec6(ka_.cwiseProduct(phiA) + kr_.cwiseProduct(phiR)) : Vec6::Zero();
        const Vec6 dr = r - base_ - sbp;
        last_dr_ = dr;
        smp.r = r - sbp;   // the residual without the scaled part (the truncation absorbs the rest into the constant)
        smp.nf = nf_;
        // raw shapes at the current state
        for (int i = 0; i < 3; ++i) {
            VehicleModel mi = m_;
            mi.rotors[i].k = 0.0; mi.rotors[i].drag_coef = 0.0; mi.rotors[i].roll_coef = 0.0;
            lraw[i] = w0 - pack(totalWrench(mi, x, v_air_b, omega));
        }
        for (int k = 0; k < 5; ++k) {
            const int j = actuatorOf(3 + k);
            for (int q = 0; q < kQ; ++q) {
                Act xq = x;
                xq(j) = gridValue(j, q);
                if (j == AIL_L) { xq(AIL_R) = -xq(AIL_L); }   // one aileron channel
                sraw[k][q] = pack(totalWrench(m_, xq, v_air_b, omega)) - w0;
            }
        }
        // the filters' steady shapes (the onset trigger, the refits after a declaration)
        if (!filt_init_) { loss_f_ = lraw; stuck_f_ = sraw; filt_init_ = true; }
        for (int i = 0; i < 3; ++i) { lpf(loss_f_[i], lraw[i], a_f, a_m); }
        for (int k = 0; k < 5; ++k) { for (int q = 0; q < kQ; ++q) { lpf(stuck_f_[k][q], sraw[k][q], a_f, a_m); } }
        // whitening of this sample
        Mat6 S = Mat6::Zero();
        S.diagonal() = var_;
        if (cfg_.wind_nuisance > 0.0) {   // J_w by central differences, the wind in world axes
            Eigen::Matrix<double, 6, 3> J;
            const double h = cfg_.wind_fd;
            for (int j = 0; j < 3; ++j) {
                const Vec3 dv = R.transpose() * Vec3::Unit(j) * h;   // a wind +h along world j lowers v_air by R^T e_j h
                J.col(j) = (pack(totalWrench(m_, x, v_air_b - dv, omega)) - pack(totalWrench(m_, x, v_air_b + dv, omega))) / (2.0 * h);
            }
            S += cfg_.wind_nuisance * J * wind_cov_ * J.transpose();
        }
        if (cfg_.latency_sigma > 0.0) { S += (cfg_.latency_sigma * cfg_.latency_sigma) * w_rate * w_rate.transpose(); }
        if (cfg_.aero_nuisance > 0.0) {   // the model's own aerodynamic uncertainty, by central differences
            Eigen::Matrix<double, 6, 2> Jp;
            const double hp[2] = {0.05, 1.0 * M_PI / 180.0};
            for (int p = 0; p < 2; ++p) {
                VehicleModel mp = m_, mn = m_;
                for (size_t i = 0; i < m_.surfaces.size(); ++i) {
                    if (p == 0) { mp.surfaces[i].cla *= 1.0 + hp[0]; mn.surfaces[i].cla *= 1.0 - hp[0]; }
                    else { mp.surfaces[i].alpha_stall += hp[1]; mn.surfaces[i].alpha_stall -= hp[1]; }
                }
                Jp.col(p) = (pack(totalWrench(mp, x, v_air_b, omega)) - pack(totalWrench(mn, x, v_air_b, omega))) / (2.0 * hp[p]);
            }
            const Eigen::Vector2d sp(cfg_.sigma_cla * cfg_.sigma_cla, cfg_.sigma_stall * cfg_.sigma_stall);
            S += cfg_.aero_nuisance * Jp * sp.asDiagonal() * Jp.transpose();
        }
        const Mat6 W = Eigen::LLT<Mat6>(S).matrixL().solve(Mat6::Identity());
        smp.e = evidence(W * dr, W, loss_f_, stuck_f_);   // with the steady shapes (refits)
        for (int k = 0; k < 5; ++k) { x_[k] = x(actuatorOf(3 + k)); }
        // candidate change times: this sample, and every sample over the last `window`
        const size_t n_win = static_cast<size_t>(std::max(1.0, std::round(cfg_.window / dt)));
        {
            Candidate c;
            c.tau = t_; c.base = base_; c.rate = base_rate_; c.ka = ka_; c.kr = kr_; c.nbase = nb_;
            for (Path *pp : {&c.l, &c.l1, &c.l2, &c.lm}) { for (auto &v : *pp) { v.setZero(); } }
            for (PathQ *pp : {&c.sq, &c.sq1, &c.sq2, &c.sqm}) { for (auto &a : *pp) { for (auto &v : a) { v.setZero(); } } }
            cand_.push_back(std::move(c));
        }
        while (cand_.size() > n_win) { cand_.pop_front(); }
        auto advance = [&](Candidate &c) {   // its step-response shapes advance, its evidence accumulates
            auto step = [&](Vec6 &p1, Vec6 &p2, Vec6 &y, Vec6 &ym, const Vec6 &u) {
                lpf(p1, u, sf, sm); lpf(p2, p1, sf, sm);   // sensor stages
                lpf(y, p2, a_f, a_m);                      // observer: the measured path
                lpf(ym, u, a_f, a_m);                      // observer alone: the model path
            };
            for (int i = 0; i < 3; ++i) { step(c.l1[i], c.l2[i], c.l[i], c.lm[i], lraw[i]); }
            for (int k = 0; k < 5; ++k) {
                const int j = actuatorOf(3 + k);
                const double a = 1.0 - std::exp(-dt / std::max(act_tau_(j), 1e-3)), rmax = act_rate_(j) * dt;
                for (int q = 0; q < kQ; ++q) {
                    // the actuator's position under a command stuck at this grid value, from where it was at tau
                    double &pq = c.pos[k][q];
                    if (c.n_adv == 0) { pq = x(j); }
                    const double p_old = pq;
                    pq += std::clamp(a * (gridValue(j, q) - pq), -rmax, rmax);
                    Vec6 raw = interpolate(sraw[k], k, pq);
                    if (j == CHI0 || j == CHI1) {   // the stuck nacelle's own gyroscopic torque replaces the model's
                        Act xg = x; xg(j) = pq;
                        Eigen::Vector2d trg = tr_model; trg(j - CHI0) = (pq - p_old) / dt;
                        raw.tail<3>() += gyroscopicTorque(m_, xg, trg, omega) - g_model;
                    }
                    step(c.sq1[k][q], c.sq2[k][q], c.sq[k][q], c.sqm[k][q], raw);
                }
            }
            ++c.n_adv;
            const Vec6 cb = c.base + c.rate * (t_ - c.tau) + c.ka.cwiseProduct(phiA) + c.kr.cwiseProduct(phiR);
            if (nuisanceOn()) {
                MatP D = nf_ - c.nbase;
                if (windPersist()) { D.middleCols<3>(3) = nf_.middleCols<3>(3); }   // the wind's change: the sensitivity itself
                const MatP G = W * D;   // the parameters in units of their sigma: an identity prior
                c.e.add(evidence(W * (r - cb), W, c.l, c.sq, &G));
            } else {
                c.e.add(evidence(W * (r - cb), W, c.l, c.sq));
            }
            evaluate(c.e);
            c.stat = best_stat_;
        };
        int bw = -1;
        for (size_t ci = 0; ci < cand_.size(); ++ci) {
            advance(cand_[ci]);
            if (bw < 0 || cand_[ci].stat > cand_[bw].stat) { bw = static_cast<int>(ci); }
        }
        if (testing_) { advance(test_); }
        if (cand_[bw].stat >= cfg_.suspect && (!testing_ || cand_[bw].stat > test_.stat)) {   // a test opens or is replaced
            test_ = cand_[bw];
            testing_ = true;
        }
        if (testing_) {
            evaluate(test_.e);
            if (test_.stat < cfg_.suspect) {
                testing_ = false;   // released
            } else if (t_ - test_.tau > cfg_.horizon) {   // truncated: not a modelled fault; the baseline absorbs it
                Vec6 mean = Vec6::Zero();
                for (const Sample &q : recent_) { mean += q.r; }
                base_ = recent_.empty() ? r : Vec6(mean / static_cast<double>(recent_.size()));
                if (nuisanceOn()) {
                    MatP nm = MatP::Zero();
                    for (const Sample &q : recent_) { nm += q.nf; }
                    nb_ = recent_.empty() ? nf_ : MatP(nm / static_cast<double>(recent_.size()));
                }
                testing_ = false;
                cand_.clear();
                ++truncations_;
            }
        }
        if (!testing_) { evaluate(cand_.empty() ? Evidence() : cand_[bw < static_cast<int>(cand_.size()) ? bw : 0].e); }
        x_prev_ = x;
        recent_.push_back(std::move(smp));
        while (recent_.size() > n_win) { recent_.pop_front(); }
        if (!testing_) {   // baseline and variance follow only while no test is open
            if (cfg_.scale_baseline) {   // scales from the fast fluctuations, the constant from the rest
                const double a3 = 1.0 - std::exp(-dt / cfg_.baseline_tau);
                saLP_ += a3 * (phiA - saLP_); srLP_ += a3 * (phiR - srLP_); rLP_ += a3 * (r - rLP_);
                const Vec6 rh = r - rLP_, ah = phiA - saLP_, rhh = phiR - srLP_;
                const double lam = std::exp(-dt / cfg_.scale_tau);
                for (int ch = 0; ch < 6; ++ch) {
                    const Eigen::Vector2d ph(ah(ch), rhh(ch));
                    const double w = 1.0 / std::max(var_(ch), 1e-9);
                    sbL_[ch] = lam * sbL_[ch] + w * ph * ph.transpose();
                    sbE_[ch] = lam * sbE_[ch] + w * ph * rh(ch);
                    Eigen::Matrix2d L = sbL_[ch];
                    L(0, 0) += 1.0 / (cfg_.scale_sigma_aero * cfg_.scale_sigma_aero);
                    L(1, 1) += 1.0 / (cfg_.scale_sigma_rotor * cfg_.scale_sigma_rotor);
                    const Eigen::Vector2d k = L.ldlt().solve(sbE_[ch]);
                    ka_(ch) = std::clamp(k(0), -3.0 * cfg_.scale_sigma_aero, 3.0 * cfg_.scale_sigma_aero);
                    kr_(ch) = std::clamp(k(1), -3.0 * cfg_.scale_sigma_rotor, 3.0 * cfg_.scale_sigma_rotor);
                }
                base_ += a3 * (r - ka_.cwiseProduct(phiA) - kr_.cwiseProduct(phiR) - base_);
            } else if (cfg_.baseline_trend) {   // level and slope, critically damped
                const double wn = 1.0 / cfg_.baseline_tau;
                const Vec6 e = r - base_;
                base_ += (2.0 * wn * dt) * e;
                base_rate_ += (wn * wn * dt) * e;
            } else {
                base_ += (1.0 - std::exp(-dt / cfg_.baseline_tau)) * (r - base_);
            }
            if (nuisanceOn()) { nb_ += (1.0 - std::exp(-dt / cfg_.baseline_tau)) * (nf_ - nb_); }
            // a plain running mean until it has seen var_tau worth of samples, then exponential
            ++var_n_;
            const double av = std::max(1.0 / var_n_, 1.0 - std::exp(-dt / cfg_.var_tau));
            Vec6 fl;
            fl << cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_f, cfg_.var_floor_m, cfg_.var_floor_m, cfg_.var_floor_m;
            var_ += av * (dr.cwiseProduct(dr) - var_);
            var_ = var_.cwiseMax(fl);
        }
        // decision
        if (t_ < cfg_.warmup || !testing_ || best_ < 0 || result_.kind != FaultHypothesis::kNone) { return false; }
        const int ib = best_;
        const bool plausible = (ib < 3) ? theta_[ib] >= cfg_.min_loss : std::abs(theta_[ib] - x_[ib - 3]) >= cfg_.min_dev;
        const double fh = cfg_.factor[ib];
        const double thr = (cfg_.factor_on_isolation ? 1.0 : fh) * cfg_.threshold *
                           ((t_ - t_declared_ < cfg_.second_hold) ? cfg_.second_factor : 1.0);
        const double iso = (cfg_.factor_on_isolation ? fh : 1.0) * cfg_.isolation * cfg_.threshold;
        if (!plausible || best_stat_ < thr || best_stat_ - second_stat_ < iso) { return false; }
        if (cfg_.param_isolation && pmargin_[ib] < iso) { return false; }   // the size is not identified yet
        result_.kind = (ib < 3) ? FaultHypothesis::kLoss : FaultHypothesis::kStuck;
        result_.act = actuatorOf(ib);
        result_.value = (ib < 3) ? (1.0 - theta_[ib] > 0.15 ? 1.0 - theta_[ib] : 0.0) : theta_[ib];
        result_.stat = best_stat_;
        result_.position = result_.value;
        if (ib >= 3) {   // the position at the fitted value, between the grid values' positions
            const int j = actuatorOf(ib);
            const double u = std::clamp((theta_[ib] - gridValue(j, 0)) / (gridValue(j, 1) - gridValue(j, 0)), 0.0, kQ - 1.0);
            const int q0 = std::min(static_cast<int>(u), kQ - 2);
            result_.position = (1.0 - (u - q0)) * test_.pos[ib - 3][q0] + (u - q0) * test_.pos[ib - 3][q0 + 1];
        }
        const Candidate &cb = test_;
        // the declared fault through each path since its change time: the observers' model path gets the model
        // path's (correction()), this detector's synchronised copies get theirs
        auto shape = [&](const Path &l, const PathQ &sq) -> Vec6 {
            return (ib < 3) ? Vec6(-(1.0 - result_.value) * l[ib]) : interpolate(sq[ib - 3], ib - 3, theta_[ib]);
        };
        correction_ = shape(cb.lm, cb.sqm);
        mo_ += correction_; ms1_ += shape(cb.l1, cb.sq1); ms2_ += shape(cb.l2, cb.sq2); mso_ += shape(cb.l, cb.sq);
        decl_lag_ = t_ - cb.tau;
        declared_h_ = ib;
        t_declared_ = t_;
        return true;
    }
    // After the controller has been told: look for a further fault against the updated model. The baseline is
    // KEPT: what the corrected model still leaves unexplained must stay visible.
    void rearm() {
        xprev_reset_ = true;   // the controller has just reset the modelled actuator state
        if (declared_h_ >= 0) { exclude(declared_h_); }
        result_ = FaultHypothesis(); filt_init_ = false; clearEvidence();
    }
    // The declared fault's step-response shape [F world; M body]: what the observers' filtered model must change by.
    const Vec6 &correction() const { return correction_; }
    // A rotor's thrust revised to `rel` times what the current model says: the observers' correction (the residual
    // has long reached the filters' steady shape by then).
    Vec6 lossCorrection(int rotor, double rel) const { return -(1.0 - rel) * loss_f_[rotor]; }
    // Refined estimate of a rotor's remaining thrust fraction RELATIVE TO THE CURRENT MODEL, over the recent
    // window, allowed up to max_rel (> 1: the rotor gives MORE than the model says). NaN until the window refilled.
    double lossRefit(int rotor, double dt, double max_rel = 1.0) const {
        if (recent_.size() < static_cast<size_t>(std::round(cfg_.window / dt)) || rotor < 0 || rotor > 2) { return std::nan(""); }
        Evidence s;
        for (const Sample &q : recent_) { s.add(q.e); }
        if (s.gg[rotor] <= 1e-12) { return std::nan(""); }
        return 1.0 - std::clamp(s.gy[rotor] / s.gg[rotor], 1.0 - max_rel, 1.0);
    }
    const FaultHypothesis &result() const { return result_; }
    int best() const { return best_; }
    double bestStat() const { return best_stat_; }
    const std::array<double, kH> &stats() const { return stats_; }
    const std::array<double, kH> &thetas() const { return theta_; }
    size_t windowSamples() const { return testing_ ? static_cast<size_t>(test_.e.n) : 0; }
    // The open test's change time, else -1.
    double onset() const { return testing_ ? test_.tau : -1.0; }
    const Vec6 &variance() const { return var_; }
    double declarationLag() const { return decl_lag_; }   // onset to declaration [s]
    int truncations() const { return truncations_; }
    Vec6 lastResidual() const { return last_dr_; }
    Vec6 lastLossSig(int i) const { return filt_init_ ? loss_f_[i] : Vec6::Zero(); }
    Vec6 lastStuckPred(int h, double c) const { return (filt_init_ && h >= 3) ? interpolate(stuck_f_[h - 3], h - 3, c) : Vec6::Zero(); }

private:
    using Shapes3 = std::array<Vec6, 3>;
    using ShapesQ = std::array<std::array<Vec6, kQ>, 5>;
    // Sufficient statistics of the evidence: whitened |dr|^2, per rotor the loss shape's g.g and -g.dr, per
    // stuck hypothesis and grid value the misfit |dr - shape|^2.
    struct Evidence {
        double n = 0.0, yy = 0.0;
        std::array<double, 3> gg{}, gy{};
        std::array<std::array<double, kQ>, 5> ee{};
        // model nuisance (model_nuisance): G'G, G'y, per loss G'g, per stuck value G's
        bool hn = false;
        MatPP A = MatPP::Zero();
        VecP b = VecP::Zero();
        std::array<VecP, 3> c{};
        std::array<std::array<VecP, kQ>, 5> d{};
        void add(const Evidence &o) {
            n += o.n; yy += o.yy;
            for (int i = 0; i < 3; ++i) { gg[i] += o.gg[i]; gy[i] += o.gy[i]; }
            for (int k = 0; k < 5; ++k) { for (int q = 0; q < kQ; ++q) { ee[k][q] += o.ee[k][q]; } }
            if (o.hn) {
                if (!hn) { hn = true; A.setZero(); b.setZero(); for (auto &v : c) { v.setZero(); } for (auto &a : d) { for (auto &v : a) { v.setZero(); } } }
                A += o.A; b += o.b;
                for (int i = 0; i < 3; ++i) { c[i] += o.c[i]; }
                for (int k = 0; k < 5; ++k) { for (int q = 0; q < kQ; ++q) { d[k][q] += o.d[k][q]; } }
            }
        }
    };
    // The scalar sufficient statistics, with the model nuisance profiled out when present: minimised over the
    // nuisance parameters Delta with an identity prior, M = (G'G + I)^-1,
    //   no fault  yy - b'Mb;   loss  gy + c'Mb, gg - c'Mc;   stuck at c_q  ee - (b - d)'M(b - d).
    struct Scalars {
        double yy = 0.0;
        std::array<double, 3> gg{}, gy{};
        std::array<std::array<double, kQ>, 5> ee{};
    };
    static Scalars scalars(const Evidence &s) {
        Scalars o;
        o.yy = s.yy; o.gg = s.gg; o.gy = s.gy; o.ee = s.ee;
        if (!s.hn) { return o; }
        const MatPP M = (s.A + MatPP::Identity()).ldlt().solve(MatPP::Identity());
        const VecP Mb = M * s.b;
        o.yy -= s.b.dot(Mb);
        for (int i = 0; i < 3; ++i) {
            o.gy[i] += s.c[i].dot(Mb);
            o.gg[i] -= s.c[i].dot(M * s.c[i]);
        }
        for (int k = 0; k < 5; ++k) {
            for (int q = 0; q < kQ; ++q) {
                const VecP u = s.b - s.d[k][q];
                o.ee[k][q] -= u.dot(M * u);
            }
        }
        return o;
    }
    // One sample, kept over the last `window`: the residual (truncation) and its steady-shape evidence (refits).
    struct Sample {
        Vec6 r = Vec6::Zero();
        MatP nf = MatP::Zero();   // the nuisance sensitivities (truncation)
        Evidence e;
    };
    // A candidate change time: the baseline as it was then, the step-response shapes since then through the
    // measured path (sensor stages 1, 2, then the observer) and through the model path (observer only), the evidence.
    using Path = Shapes3;
    using PathQ = ShapesQ;
    struct Candidate {
        double tau = 0.0, stat = 0.0;
        Vec6 ka = Vec6::Zero(), kr = Vec6::Zero();   // the scale baseline's scales at tau
        Vec6 rate = Vec6::Zero();   // the baseline's slope at tau
        int n_adv = 0;
        std::array<std::array<double, kQ>, 5> pos{};   // the jammed actuator's position per hypothesis and grid value
        Vec6 base = Vec6::Zero();
        MatP nbase = MatP::Zero();   // the nuisance sensitivities' baseline at tau
        Path l, l1, l2, lm;
        PathQ sq, sq1, sq2, sqm;
        Evidence e;
    };
    static void lpfP(MatP &y, const MatP &u, double a_f, double a_m) {
        y.topRows<3>() += a_f * (u.topRows<3>() - y.topRows<3>());
        y.bottomRows<3>() += a_m * (u.bottomRows<3>() - y.bottomRows<3>());
    }
    // The model's sensitivity to each nuisance parameter at this state [F world; M body], per unit of its sigma.
    template <class Pack>
    MatP nuisanceSensitivity(const Act &x, const Vec3 &v_air_b, const Vec3 &omega, const Mat3 &R, Pack &pack) const {
        MatP J = MatP::Zero();
        if (windPersist()) {   // the wind error: level (columns 0-2) and change (3-5), world axes
            const double h = cfg_.wind_fd;
            for (int j = 0; j < 3; ++j) {
                const Vec3 dv = R.transpose() * Vec3::Unit(j) * h;
                const Vec6 jw = (pack(totalWrench(m_, x, v_air_b - dv, omega)) - pack(totalWrench(m_, x, v_air_b + dv, omega))) / (2.0 * h);
                J.col(j) = jw * cfg_.wind_persist_level;
                J.col(3 + j) = jw * cfg_.wind_persist_change;
            }
            return J;
        }
        auto col = [&](int p, double h, double sigma, auto &&perturb) {
            VehicleModel mp = m_, mn = m_;
            perturb(mp, +h); perturb(mn, -h);
            J.col(p) = (pack(totalWrench(mp, x, v_air_b, omega)) - pack(totalWrench(mn, x, v_air_b, omega))) / (2.0 * h) * sigma;
        };
        if (cfg_.sn_k_per_rotor) {
            for (int i = 0; i < 3; ++i) {
                col(i, 0.05, cfg_.sn_k, [i](VehicleModel &m, double h) { m.rotors[i].k *= 1.0 + h; });
            }
        } else {   // columns 1, 2 stay zero (no information, no cost)
            col(0, 0.05, cfg_.sn_k, [](VehicleModel &m, double h) { for (auto &r : m.rotors) { r.k *= 1.0 + h; } });
        }
        col(3, 0.05, cfg_.sn_km, [](VehicleModel &m, double h) { for (auto &r : m.rotors) { r.km *= 1.0 + h; } });
        col(4, 0.05, cfg_.sn_cla, [](VehicleModel &m, double h) { for (auto &sf : m.surfaces) { sf.cla *= 1.0 + h; } });
        col(5, 1.0 * M_PI / 180.0, cfg_.sn_stall, [](VehicleModel &m, double h) { for (auto &sf : m.surfaces) { sf.alpha_stall += h; } });
        col(6, 0.05, cfg_.sn_cda, [](VehicleModel &m, double h) { m.cdA *= 1.0 + h; });
        col(7, 0.05, cfg_.sn_j0, [](VehicleModel &m, double h) { for (auto &r : m.rotors) { r.j0 *= 1.0 + h; } });
        col(8, 0.05, cfg_.sn_slip, [](VehicleModel &m, double h) { for (auto &sf : m.surfaces) { sf.slip_gain *= 1.0 + h; } });
        const double qdyn = 0.5 * m_.rho * v_air_b.squaredNorm();   // a pitching moment proportional to it
        J(4, 9) = qdyn * cfg_.sn_cmq;
        (void)R;
        return J;
    }
    static void lpf(Vec6 &y, const Vec6 &u, double a_f, double a_m) {
        y.head<3>() += a_f * (u.head<3>() - y.head<3>());
        y.tail<3>() += a_m * (u.tail<3>() - y.tail<3>());
    }
    // One sample's contribution to every hypothesis' evidence, with the given shapes.
    static Evidence evidence(const Vec6 &y, const Mat6 &W, const Shapes3 &l, const ShapesQ &sq,
                             const MatP *G = nullptr) {
        Evidence e;
        e.n = 1; e.yy = y.squaredNorm();
        if (G != nullptr) { e.hn = true; e.A = G->transpose() * (*G); e.b = G->transpose() * y; }
        for (int i = 0; i < 3; ++i) {
            const Vec6 g = W * l[i];
            e.gg[i] = g.squaredNorm(); e.gy[i] = -g.dot(y);
            if (G != nullptr) { e.c[i] = G->transpose() * g; }
        }
        for (int k = 0; k < 5; ++k) {
            for (int q = 0; q < kQ; ++q) {
                const Vec6 sw = W * sq[k][q];
                e.ee[k][q] = (y - sw).squaredNorm();
                if (G != nullptr) { e.d[k][q] = G->transpose() * sw; }
            }
        }
        return e;
    }
    bool windPersist() const { return !cfg_.model_nuisance && (cfg_.wind_persist_level > 0.0 || cfg_.wind_persist_change > 0.0); }
    bool nuisanceOn() const { return cfg_.model_nuisance || windPersist(); }
    void clearEvidence() {
        recent_.clear(); cand_.clear(); testing_ = false;
        best_ = -1; best_stat_ = second_stat_ = 0.0;
    }
    // Statistic and parameter of every hypothesis from the sufficient statistics.
    void evaluate(const Evidence &ev) {
        const Scalars s = scalars(ev);
        best_ = -1; best_stat_ = 0.0; second_stat_ = 0.0;
        for (int h = 0; h < kH; ++h) {
            double L = 0.0, th = 0.0;
            if (excluded_[h]) {
            } else if (h < 3) {   // dr = -th * shape, th in [0, 1]
                if (s.gg[h] > 1e-12) {
                    th = std::clamp(s.gy[h] / s.gg[h], 0.0, 1.0);
                    L = 2.0 * th * s.gy[h] - th * th * s.gg[h];
                }
            } else {   // dr = shape(c): best grid value, refined by a parabola through its neighbours
                const auto &J = s.ee[h - 3];
                const int qb = static_cast<int>(std::min_element(J.begin(), J.end()) - J.begin());
                const int j = actuatorOf(h);
                double Jmin = J[qb];
                th = gridValue(j, qb);
                if (qb > 0 && qb < kQ - 1) {
                    const double den = J[qb - 1] - 2.0 * J[qb] + J[qb + 1];
                    if (den > 1e-12) {
                        const double off = std::clamp(0.5 * (J[qb - 1] - J[qb + 1]) / den, -0.5, 0.5);
                        th += off * (gridValue(j, 1) - gridValue(j, 0));
                        Jmin = J[qb] - 0.25 * (J[qb - 1] - J[qb + 1]) * off;
                    }
                }
                L = s.yy - Jmin;
            }
            // the parameter's margin: the evidence lost by moving it a resolution away
            double pm = 0.0;
            if (excluded_[h]) {
            } else if (h < 3) {   // (res 0: a loss's size is identified with the loss, and refined after it is declared)
                pm = cfg_.param_res_loss > 0.0 ? s.gg[h] * cfg_.param_res_loss * cfg_.param_res_loss
                                               : std::numeric_limits<double>::infinity();
            } else {
                const auto &J = s.ee[h - 3];
                const double Jmin = s.yy - L;
                pm = std::numeric_limits<double>::infinity();
                for (int q = 0; q < kQ; ++q) {
                    if (std::abs(gridValue(actuatorOf(h), q) - th) >= cfg_.param_res_jam) { pm = std::min(pm, J[q] - Jmin); }
                }
            }
            pmargin_[h] = pm;
            stats_[h] = L; theta_[h] = th;
            if (L > best_stat_) { second_stat_ = best_stat_; best_stat_ = L; best_ = h; }
            else if (L > second_stat_) { second_stat_ = L; }
        }
    }
    // A stuck hypothesis' shape at value c, interpolated between grid values.
    Vec6 interpolate(const std::array<Vec6, kQ> &g, int k, double c) const {
        const int j = actuatorOf(3 + k);
        const double u = std::clamp((c - gridValue(j, 0)) / (gridValue(j, 1) - gridValue(j, 0)), 0.0, kQ - 1.0);
        const int q0 = std::min(static_cast<int>(u), kQ - 2);
        const double f = u - q0;
        return (1.0 - f) * g[q0] + f * g[q0 + 1];
    }
    double gridValue(int j, int q) const {
        const double lo = std::max(lo_(j), -2.0), hi = std::min(hi_(j), 2.0);
        return lo + (hi - lo) * q / (kQ - 1);
    }

    FaultDetectorConfig cfg_;
    VehicleModel m_;
    std::deque<Sample> recent_;
    std::deque<Candidate> cand_;   // change times over the last window
    Candidate test_;               // the open test
    bool testing_ = false;
    Vec6 base_ = Vec6::Zero(), var_ = Vec6::Ones(), last_dr_ = Vec6::Zero(), correction_ = Vec6::Zero();
    Vec6 base_rate_ = Vec6::Zero();
    bool sb_init_ = false, sb_fit_ = false;
    Vec6 sa1_ = Vec6::Zero(), sa2_ = Vec6::Zero(), saf_ = Vec6::Zero(), sr1_ = Vec6::Zero(), sr2_ = Vec6::Zero(), srf_ = Vec6::Zero();
    Vec6 saLP_ = Vec6::Zero(), srLP_ = Vec6::Zero(), rLP_ = Vec6::Zero(), ka_ = Vec6::Zero(), kr_ = Vec6::Zero();
    std::array<Eigen::Matrix2d, 6> sbL_{};
    std::array<Eigen::Vector2d, 6> sbE_{};
    Mat3 wind_cov_ = Mat3::Zero();
    Shapes3 loss_f_;
    ShapesQ stuck_f_;
    std::array<double, 5> x_{};
    bool init_ = false, filt_init_ = false, sync_init_ = false;
    Vec6 ms1_ = Vec6::Zero(), ms2_ = Vec6::Zero(), mso_ = Vec6::Zero(), mo_ = Vec6::Zero();   // synchronised model paths
    Vec6 g1_ = Vec6::Zero(), g2_ = Vec6::Zero(), gso_ = Vec6::Zero();   // the modelled gyroscopic torque, measured path
    Act x_prev_ = Act::Zero();
    bool xprev_reset_ = false;
    MatP nf1_ = MatP::Zero(), nf2_ = MatP::Zero(), nf_ = MatP::Zero(), nb_ = MatP::Zero();   // model-nuisance paths, baseline
    bool nf_init_ = false;
    double t_ = 0.0, best_stat_ = 0.0, second_stat_ = 0.0;
    double t_declared_ = -1e9, decl_lag_ = 0.0;
    long var_n_ = 0;
    int best_ = -1, declared_h_ = -1, truncations_ = 0;
    std::array<double, kH> stats_{}, theta_{}, pmargin_{};
    std::array<bool, kH> excluded_{};
    Act lo_ = Act::Constant(-1.0), hi_ = Act::Constant(1.0);
    Act act_tau_ = Act::Constant(0.03), act_rate_ = Act::Constant(1e9);
    FaultHypothesis result_;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_FAULT_DETECTOR_H
