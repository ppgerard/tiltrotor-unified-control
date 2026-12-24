#ifndef TILTROTOR_UNIFIED_CONTROL_CONFIG_SOLVER_H
#define TILTROTOR_UNIFIED_CONTROL_CONFIG_SOLVER_H

// The configuration layer of the unified controller: given the total force the
// position loop needs, choose the ATTITUDE (roll, pitch and, when free, yaw)
// at which the propulsion is asked to supply the rest.
//
// At attitude R the propulsion must supply, in body axes,
//
//     F_p(R) = R^T ( F_req - F_aero(R, v_air) )
//
// and on the T2 it can do so only in the body x-z plane (both nacelles tilt
// about body y), forward of the tilt's backward stop, upward. Inside those
// limits many attitudes work -- pitch and tilt trade fore-aft force in hover,
// angle of attack and nacelle angle trade lift in transition -- and existing
// unified controllers spend that freedom on minimum power or minimum effort.
//
// GUST-ADAPTIVE DIRECT-FORCE RESERVE (the contribution). Tilt and thrust are
// the vehicle's FAST force actuators (~50 ms); the attitude is slow (~0.3 s).
// The fast channel can only reject a gust force if F_p sits away from the
// edges of what tilt and thrust can make, in both directions. So the solver
// keeps F_p at least R_x, R_z inside those edges, with R sized online from the
// measured gust covariance projected through the airframe's own gust
// admittance at the candidate attitude:
//
//     C_b = R^T S(R) Sigma_w S(R)^T R,    S = dF_aero/dw,    R_i = k sigma_i
//
// In calm air the reserve vanishes and the solution is the efficient one; in
// gusty air the rotors keep part of the lift (nacelles below 90 deg) so the
// tilt can push both ways. The trade is measured, not scheduled.
//
// Also enforced here (one-sided penalties): wing angle of attack below stall
// with a margin that GROWS with the vertical gust intensity, and propulsive
// side force near zero (which is what rolls the airframe in a turn). Heading
// follows the reference with a weight; at speed the sideslip term takes over,
// so coordinated flight is the outcome rather than a rule.
//
// Solved by damped Gauss-Newton on (roll, pitch, yaw), warm-started from the
// previous cycle, a few iterations per cycle, with numerical Jacobians of the
// vehicle model. ROS-free, header-only.

#include <algorithm>
#include <cmath>

#include <eigen3/Eigen/Eigen>

#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/vehicle_model.h"

namespace unified {

struct ConfigSolverConfig {
    // Residual weights (each residual is weight * quantity).
    double w_side = 2.0;          // propulsive side force [1/N]
    double w_feasible = 4.0;      // violation of the tilt/thrust envelope [1/N]
    // HEADROOM AS A BOUNDED SECONDARY OBJECTIVE. Margins on the envelope (calibrated headroom or the legacy
    // reserve) may move the attitude at most this far [rad] from the configuration solved WITHOUT them (a
    // shadow solve each cycle); beyond it the margin is not bought, and the shortfall is the headroom
    // layer's to report. Without it a 10 N backward-stop margin in hover was bought with 30 deg of nose-up
    // pitch, whose own deviations kept the margin pinned (mc8 d35). 0 = off (the previous law, bit-exact).
    double margin_attitude_budget = 0.0;
    bool margin_prices = false;   // compute ConfigDiagnostics::margin_price each cycle
    double w_trust = 40.0;        // unused since the budget became a hard box (kept so the parameter still parses)
    double w_power = 0.05;        // |F_p| [1/N]: prefers wing lift when it is free
    double w_alpha = 40.0;        // angle-of-attack excess [1/rad]. 200 (near-hard) was tried after the solver
                                  // pitched into stall braking a turbulent deceleration: it made turbulent
                                  // transitions diverge (3.6 -> 106 cm), so the limit stays soft.
    double w_heading = 2.0;       // heading error at hover [1/rad]
    double heading_speed = 6.0;   // heading weight halves by this airspeed [m/s]
    double w_beta = 6.0;          // sideslip at full weight [1/rad]. Raising it (20, 50) was tried against
                                  // flat turns; pricing attitudes at zero sideslip (coordinated_pricing)
                                  // removes the cause instead, and 6 is then as good or better.
    double beta_speed = 8.0;      // sideslip weight reaches full at this airspeed
    double w_yaw_feasible = 0.0;  // aerodynamic yaw moment beyond the yaw authority [1/(N m)]; 0: the yaw governor handles it
    double yaw_authority_use = 0.7;   // fraction of the authority the steady moment may take
    double reseed_rad = 0.6;      // re-anchor on the measured attitude beyond this error
    double w_level = 0.3;         // pull of roll/pitch toward level at speed [1/rad]
    double w_level_hover = 3.0;   // ... at hover (a pitched airframe in hover only
                                  // exposes its wing; the tilt does the work)
    double level_speed = 8.0;     // the level weight fades out by this airspeed
    double w_smooth = 2.0;        // pull toward last cycle's solution [1/rad]
    // Direct-force reserve.
    bool reserve_enable = true;
    double reserve_k = 2.5;       // reserve = k * gust-force std
    double reserve_min = 0.0;     // [N]
    double reserve_max = 10.0;    // [N]
    // The along-body-x reserve keeps the rotor force R_x forward of the backward-tilt
    // stop. A commanded deceleration needs exactly that force for braking: with a 5 N
    // reserve and ~20 N of rotor lift the rotors could not brake at all (Fp_x >= +2.6 N),
    // so braking came from pitching the wing up into stall (SITL and offline, 20 m/s ->
    // 0). The known demand outranks the gust margin: R_x is released in proportion to
    // the reference's along-track deceleration, fully at reserve_decel_release.
    double reserve_decel_release = 0.0;   // [m/s^2] (0: never release). REJECTED (2 Oct): offline the
                                          // 20 m/s deceleration got WORSE (rms 24 -> 27 cm, worst 88 -> 106).
    double yaw_tilt_margin = 4.0 * M_PI / 180.0;   // differential tilt kept for yaw, minimum
    double yaw_tilt_margin_max = 25.0 * M_PI / 180.0;
    double yaw_margin_gain = 1.3;   // margin = gain * asin(|Mz| / (T_front * arm)), see setYawDemand
    double yaw_margin_fade_q = 60.0;   // the margin fades out by this dynamic pressure [Pa] (10 m/s)
    bool coordinated_pricing = true;   // price candidate attitudes at zero sideslip in forward flight
    // Level pull scheduled on the PLANNED speed, as the sideslip and heading weights and the wing-borne
    // split already are. On the airspeed, a hover over a pad in a 9 m/s wind counts as forward flight:
    // the level weight falls 3 -> 0.3/rad and the solver pitches up to use the wing whenever the wind has
    // a headwind component, which tilts a down-looking camera off the tag (thesis MC, 9 m/s at 135 deg:
    // lean 35 deg median against the STSMC's 17 for the same wind force; tag lost at 1.2 m, 6 cm off
    // centre). The roll/pitch BOUND stays on the airspeed: holding station in that wind needs it.
    // false: the previous law, bit-exact.
    bool level_on_plan = false;
    // Yaw out of the force trade. Every residual is soft, so a force the airframe
    // cannot make leaks into the cheapest variable, and that was yaw: braking past
    // the backward-tilt stop, the feasibility residual (w_feasible 4/N) outweighed
    // side force (2/N) and sideslip (6/rad), the solve yawed the braking force out of
    // body x, and past 60 deg of sideslip the alpha penalty (gated on flow from ahead
    // of the CANDIDATE) switched off and it braked by rolling: Gazebo (2 Oct, draw 34)
    // 60 deg of sideslip, 57 deg of roll, 11 m lost; offline 40-70 deg in most seeds.
    // With yaw decoupled, yaw is solved FIRST from the heading terms alone (reference,
    // sideslip, smoothness) and held while roll and pitch take the force. Decoupling
    // EVERYWHERE cost roll control accelerating into a 6 m/s headwind near hover
    // (roll -50 deg against a -15 deg demand), so it is scoped: while the reference
    // decelerates by more than yaw_decouple_decel [m/s^2] and yaw_decouple_hold [s]
    // after, and whenever the reference speed is at least yaw_decouple_speed [m/s].
    // Tried instead and dropped (2 Oct): a sideslip envelope term (redundant), keeping
    // coordinated pricing in a headwind (inert), gating alpha on the reference heading
    // (worse: 60-80 deg).
    // Gazebo A/B (unified_mc3, 4 Oct, 40 paired decelerating draws): failures 5 -> 2
    // (3 recovered, 0 lost), sideslip at > 10 m/s in the deceleration 17.6 -> 0.4 deg
    // median (lower on 36/40), strong-wind p90 tracking 384 -> 88 cm.
    bool yaw_decouple = false;          // always
    double yaw_decouple_decel = 0.2;    // 0: off
    double yaw_decouple_hold = 3.0;
    double yaw_decouple_speed = 10.0;   // 0: off
    double ahead_deg = 30.0;            // sideslip counts fully with the air within this of the reference
                                        // heading, not at all beyond twice it (decoupled yaw only)
    // Envelope.
    double alpha_max = 0.26;      // wing alpha limit, before the gust margin [rad]
    double alpha_gust_k = 2.0;    // margin = k * sigma_w_vertical / V
    double alpha_min_speed = 4.0; // the alpha limit fades in from this airspeed ...
    double alpha_full_speed = 8.0;// ... to full weight here, and only for forward flow
    double tilt_back = -7.0 * M_PI / 180.0;   // backward stop
    double thrust_max = 50.0;     // propulsive force bound [N]
    double max_tilt_rad = 0.9;    // roll/pitch bound at speed
    double max_tilt_hover = 0.45; // ... and in hover (bound ramps with airspeed)
    double rate_max = 2.5;        // roll/pitch reference slew [rad/s]
    double yaw_rate_max = 0.6;    // yaw reference slew [rad/s]: hover yaw authority is small
    int iterations = 2;
    // JOINT variant (exploration, off): attitude AND a steady actuator state
    // solved together with the full wrench model (attitude as a virtual
    // actuator, Mancinelli et al. T-RO 2024), instead of pricing attitudes
    // against an envelope of what tilt + thrust can make. The force and the
    // steady moment must both balance; the reserves act on the actuators'
    // own propulsive force. The actuator part becomes L3's preferred state.
    bool joint = false;
    double w_joint_force = 4.0;    // [1/N]
    double w_joint_moment = 40.0;  // steady moment [1/(N m)]
    double w_joint_move = 0.3;     // actuator move from last solution (scaled units)
    double w_joint_surf = 0.05;    // surfaces toward centre (scaled units)
    int joint_iterations = 3;
    bool joint_moment_bias = false;   // balance the observed moment residual too
};

struct ConfigDiagnostics {
    Vec3 F_p = Vec3::Zero();          // propulsive force at the solution, body [N]
    // The part of F_p outside the (tightened) envelope of what tilt and thrust can
    // make, body [N]: what the plan asks for and the airframe cannot deliver. The
    // reference governor turns its along-track component into path-rate.
    Vec3 F_infeasible = Vec3::Zero();
    Vec3 gust_force_std = Vec3::Zero();   // body [N]
    Mat3 gust_force_cov = Mat3::Zero();   // body [N^2], at the current solution
    double reserve_x = 0.0, reserve_z = 0.0;
    double alpha = 0.0, alpha_limit = 0.0, beta = 0.0;
    double airspeed = 0.0;
    bool yaw_decoupled = false;       // yaw solved from the heading terms alone this cycle
    Eigen::Matrix<double, 14, 1> terms = Eigen::Matrix<double, 14, 1>::Zero();   // residual terms at the solution
    double cost = 0.0;
    Vec3 shadow_euler = Vec3::Zero();   // attitude of the margin-free shadow solve (trust-region centre)
    bool trust_active = false;          // the margined solution sits on the attitude budget
    Eigen::Vector3d margin_price = Eigen::Vector3d::Zero();   // d(rotor power)/d(margin) [W/N]: lift, stop, thrust
};

class ConfigSolver {
public:
    void configure(const VehicleModel &m, const ConfigSolverConfig &c) {
        model_ = m;
        cfg_ = c;
        // The main wing's inboard panel stands for the wing's angle of attack.
        wing_ = 0;
        for (size_t i = 0; i < m.surfaces.size(); ++i) {
            if (m.surfaces[i].control < 0 && m.surfaces[i].up.z() > 0.9 && m.surfaces[i].area > 0.05) {
                wing_ = static_cast<int>(i);
                break;
            }
        }
    }
    // Fault reconfiguration: a new model, states kept.
    void setModel(const VehicleModel &m) { model_ = m; }
    // After a fault the trim may need sideslip (asymmetric thrust balanced by the
    // fin): price sideslip against this target, and the actual sideslip rather
    // than zero (no coordinated pricing).
    void setSideslipTarget(double beta) { beta_target_ = beta; }
    // Actuator limits narrower than the model's (a frozen actuator has lo = hi);
    // used by the joint solve.
    void setActuatorLimits(const Act &lo, const Act &hi) { lim_lo_ = lo; lim_hi_ = hi; lim_set_ = true; }
    // Band of propulsive directions (angle from body z toward body x) the actuators can make, replacing the
    // backward stop (and its yaw margin) and adding a forward bound. NaN leaves either as nominal. Set after
    // a nacelle is stuck: yaw balance then pins the front pair's mean tilt near the stuck angle.
    void setTiltBand(double back, double fwd) { band_back_ = back; band_fwd_ = fwd; }
    const ConfigSolverConfig &config() const { return cfg_; }
    ConfigSolverConfig &mutableConfig() { return cfg_; }

    // Euler (ZYX, body FLU, world ENU) <-> rotation.
    static Mat3 rot(const Vec3 &z) {
        return (Eigen::AngleAxisd(z(2), Vec3::UnitZ()) * Eigen::AngleAxisd(z(1), Vec3::UnitY()) *
                Eigen::AngleAxisd(z(0), Vec3::UnitX())).toRotationMatrix();
    }
    static Vec3 euler(const Mat3 &R) {
        const double pitch = std::asin(std::clamp(-R(2, 0), -1.0, 1.0));
        return Vec3(std::atan2(R(2, 1), R(2, 2)), pitch, std::atan2(R(1, 0), R(0, 0)));
    }

    void reset(const Mat3 &R) { z_ = euler(R); initialised_ = true; }

    // Speed the trajectory asks for (ground frame). Sideslip coordination is
    // scheduled on it, not on the airspeed: a vehicle HOVERING in wind has
    // airspeed but is not flying forward, and pointing its wing into the wind
    // there exposes the wing's lift slope to the vertical gusts (6 N per m/s
    // at 8 m/s, against 1.7 N per m/s of side drag broadside). In hover the
    // commanded heading holds; in forward flight coordination takes over.
    void setReferenceSpeed(double v_ref) { v_ref_ = std::max(0.0, v_ref); }
    // Along-track deceleration the reference commands [m/s^2] (>= 0).
    void setReferenceDecel(double d) { decel_ref_ = std::max(0.0, d); }

    // The yaw moment the attitude loop needs [N m] and the front pair's total
    // thrust [N]. In hover yaw IS differential tilt, and the backward stop
    // (-7 deg) caps it when the nacelles sit near 0; the common tilt is
    // therefore kept forward of the stop by the differential the yaw needs
    // (the airframe pitches up to match), the same "keep the fast actuator off
    // its stop" rule as the force reserve.
    // `q` is the dynamic pressure [Pa]: at speed the rudder and differential
    // thrust carry yaw, and keeping a differential-TILT margin there (it grew
    // to its 25 deg cap from the turbulent aerodynamic yaw moment) forbade any
    // backward propulsive force -- with a 10 N lift reserve, Fp_x >= +4.5 N --
    // so a deceleration could only brake by pitching the wing up into stall.
    void setYawDemand(double mz_abs, double front_thrust, double arm = 0.215, double q = 0.0) {
        double m = cfg_.yaw_tilt_margin;
        if (front_thrust > 1.0) {
            const double x = std::min(1.0, mz_abs / (front_thrust * arm));
            m = std::max(m, cfg_.yaw_margin_gain * std::asin(x));
        }
        m *= std::clamp(1.0 - q / cfg_.yaw_margin_fade_q, 0.0, 1.0);
        yaw_margin_ = std::min(m, cfg_.yaw_tilt_margin_max);
    }
    double yawMargin() const { return yaw_margin_; }
    // Calibrated headroom (headroom.h): per-constraint margins on the true
    // constraint normals replace the per-axis reserves when `on`.
    void setMargins(bool on, double m_up, double m_back, double m_max) {
        use_margins_ = on; m_up_ = m_up; m_back_ = m_back; m_max_ = m_max;
    }
    // Share of the LEGACY lift reserve still held (wing-borne vertical split, unified_controller.h); the
    // calibrated margins arrive already scaled through setMargins. 1 = unchanged.
    void setLiftReserveScale(double f) { lift_scale_ = std::clamp(f, 0.0, 1.0); }
    // The backward-stop angle in force this cycle (stop + yaw differential) [rad].
    double backAngle() const { return std::isnan(band_back_) ? cfg_.tilt_back + yaw_margin_ : band_back_; }
    // Forward bound on the propulsive direction (NaN: none -- the nominal aircraft can point its thrust
    // fully forward).
    double fwdAngle() const { return band_fwd_; }
    double thrustMax() const { return cfg_.thrust_max; }

    // F_req_W: total force the position loop needs (world, including weight).
    // v_air_W: air velocity of the body (v - wind). Sigma_w: gust covariance
    // (world). u: modelled actuator state (for the rotor wakes). psi_ref: the
    // reference heading; heading_weight < 0 uses the speed-scheduled default,
    // >= 0 overrides it (e.g. large to pin the heading for a landing).
    Mat3 solve(const Vec3 &F_req_W, const Vec3 &v_air_W, const Mat3 &Sigma_w, const Act &u,
               double psi_ref, double heading_weight, double dt,
               const Mat3 *R_measured = nullptr) {
        if (!initialised_) { reset(Mat3::Identity()); }
        // The solution is a configuration the airframe is asked to fly; when
        // the airframe is far from it (a saturated yaw let it weathervane),
        // re-anchor there rather than drag it back the long way round.
        if (R_measured) {
            const Vec3 zm = euler(*R_measured);
            for (int j = 0; j < 3; ++j) {
                const double d = (j == 2) ? wrap(z_(j) - zm(j)) : z_(j) - zm(j);
                if (std::abs(d) > cfg_.reseed_rad) { z_(j) = zm(j) + ((d > 0) ? cfg_.reseed_rad : -cfg_.reseed_rad); }
            }
            z_(2) = wrap(z_(2));
        }
        const double V = v_air_W.norm();
        diag_.airspeed = V;
        // Free-stream aerodynamics only: surfaces centred, and NO rotor wake.
        // Pricing a candidate attitude with the wake of the CURRENT nacelle
        // tilt is circular (the tilt follows the attitude): tilting forward
        // blows the inboard wing, the blown wing looks like cheap lift, the
        // solution pitches up further -- measured as a walk to 52 deg nose-up
        // in a steady crosswind hover. The wake stays in the allocator's model
        // and in the plant; the observers absorb what is left.
        Act u_aero = u;
        for (int i = AIL_L; i <= RUD; ++i) { u_aero(i) = 0.0; }
        for (int i = W0; i <= W2; ++i) { u_aero(i) = 0.0; }
        // ... except a JAMMED surface (fault mode: its limits collapsed), which stays where it is: its moment is
        // no longer in the disturbance estimate (the model has it), so this is the only place the
        // configuration can see it -- a rudder jammed at 10 deg otherwise left the whole yaw moment to the
        // front-rotor thrust split, which saturated.
        if (lim_set_) {
            for (int i = AIL_L; i <= RUD; ++i) { if (lim_lo_(i) >= lim_hi_(i)) { u_aero(i) = lim_lo_(i); } }
        }

        // Weights scheduled on airspeed.
        w_heading_ = (heading_weight >= 0.0)
                         ? heading_weight
                         : cfg_.w_heading / (1.0 + (v_ref_ / cfg_.heading_speed) * (v_ref_ / cfg_.heading_speed));
        const double vb = std::min(V, v_ref_);
        const double b = std::min(1.0, (vb / cfg_.beta_speed) * (vb / cfg_.beta_speed));
        w_beta_ = cfg_.w_beta * b;
        coord_ = cfg_.coordinated_pricing ? b : 0.0;
        const double lv = std::clamp(V / cfg_.level_speed, 0.0, 1.0);
        const double lw = cfg_.level_on_plan ? std::clamp(vb / cfg_.level_speed, 0.0, 1.0) : lv;
        w_level_ = cfg_.w_level_hover + (cfg_.w_level - cfg_.w_level_hover) * lw;
        max_tilt_ = cfg_.max_tilt_hover + (cfg_.max_tilt_rad - cfg_.max_tilt_hover) * lv;
        w_alpha_ = cfg_.w_alpha * std::clamp((V - cfg_.alpha_min_speed) /
                                             std::max(cfg_.alpha_full_speed - cfg_.alpha_min_speed, 0.1), 0.0, 1.0);

        // Gust force covariance at the current solution -> reserves.
        const Mat3 R0 = rot(z_);
        const Mat3 S = gustAdmittance(R0, v_air_W, u_aero);
        const Mat3 Cb = R0.transpose() * S * Sigma_w * S.transpose() * R0;
        diag_.gust_force_std = Cb.diagonal().cwiseMax(0.0).cwiseSqrt();
        diag_.gust_force_cov = Cb;
        reserve_x_ = reserve_z_ = 0.0;
        if (cfg_.reserve_enable) {
            reserve_x_ = std::clamp(cfg_.reserve_k * diag_.gust_force_std.x(), cfg_.reserve_min, cfg_.reserve_max);
            if (cfg_.reserve_decel_release > 0.0) {
                reserve_x_ *= std::clamp(1.0 - decel_ref_ / cfg_.reserve_decel_release, 0.0, 1.0);
            }
            reserve_z_ = std::clamp(cfg_.reserve_k * diag_.gust_force_std.z(), cfg_.reserve_min, cfg_.reserve_max);
            if (lift_scale_ < 1.0) { reserve_z_ *= lift_scale_; }
        }
        if (use_margins_) { reserve_x_ = m_back_; reserve_z_ = m_up_; }
        diag_.reserve_x = reserve_x_;
        diag_.reserve_z = reserve_z_;
        // Vertical gust intensity -> angle-of-attack margin.
        const double sigma_wz = std::sqrt(std::max(0.0, Sigma_w(2, 2)));
        alpha_limit_ = cfg_.alpha_max - cfg_.alpha_gust_k * sigma_wz / std::max(V, 1.0);
        diag_.alpha_limit = alpha_limit_;

        z_prev_ = z_;
        psi_ref_ = psi_ref;
        // Bounded step this cycle.
        const double step_max = cfg_.rate_max * dt;
        // Damped Gauss-Newton with a step scaled (not clipped per axis, which
        // would change its direction) to the slew limits, and a backtracking
        // line search on the true cost: every accepted step descends.
        if (cfg_.yaw_decouple_decel > 0.0) {
            decouple_left_ = (decel_ref_ > cfg_.yaw_decouple_decel) ? cfg_.yaw_decouple_hold
                                                                     : std::max(0.0, decouple_left_ - dt);
        }
        const bool decouple = cfg_.yaw_decouple || decouple_left_ > 0.0 ||
                              (cfg_.yaw_decouple_speed > 0.0 && v_ref_ >= cfg_.yaw_decouple_speed);
        diag_.yaw_decoupled = decouple;
        if (decouple) { z_(2) = solveYaw(v_air_W, dt); }
        if (cfg_.joint) {
            solveJoint(F_req_W, v_air_W, u, dt, decouple);
            return rot(z_);
        }
        // Shadow solve: the same problem WITHOUT margins or reserves, warm-started from its own last
        // solution. Its attitude is the centre of the trust region the margined solve may not leave by more
        // than the attitude budget (headroom is secondary to the configuration it protects).
        const bool margins_on = use_margins_ ? (m_up_ > 0.0 || m_back_ > 0.0 || m_max_ > 0.0)
                                             : (reserve_x_ > 0.0 || reserve_z_ > 0.0);
        trust_on_ = cfg_.margin_attitude_budget > 0.0 && margins_on;
        diag_.trust_active = false;
        if (trust_on_) {
            if (!shadow_init_) { z0_ = z_prev_; shadow_init_ = true; }
            if (R_measured) {   // the same re-anchoring as the main solution
                const Vec3 zm = euler(*R_measured);
                for (int j = 0; j < 2; ++j) {
                    const double d = z0_(j) - zm(j);
                    if (std::abs(d) > cfg_.reseed_rad) { z0_(j) = zm(j) + ((d > 0) ? cfg_.reseed_rad : -cfg_.reseed_rad); }
                }
            }
            z0_(2) = z_(2);
            res_prev_ = z0_;
            margins_off_ = true;
            res_trust_ = false;
            gaussNewton(z0_, F_req_W, v_air_W, u_aero, step_max, dt, true);   // shadow yaw held at the main yaw
            margins_off_ = false;
            res_trust_ = true;
        } else {
            shadow_init_ = false;
            res_trust_ = false;
        }
        res_prev_ = z_prev_;
        gaussNewton(z_, F_req_W, v_air_W, u_aero, step_max, dt, decouple);
        if (trust_on_) {
            diag_.shadow_euler = z0_;
            diag_.trust_active = std::max(std::abs(z_(0) - z0_(0)), std::abs(z_(1) - z0_(1))) >
                                 cfg_.margin_attitude_budget - 1e-3;
        }
        const Eigen::VectorXd rf = residual(z_, F_req_W, v_air_W, u_aero, true);
        diag_.cost = rf.squaredNorm();
        diag_.F_infeasible = infeasiblePart(diag_.F_p);
        if (cfg_.margin_prices && use_margins_) { marginPrices(F_req_W, v_air_W, u_aero, decouple); }
        res_trust_ = false;
        res_prev_ = z_prev_;
        return rot(z_);
    }

    // Study switch: replace the solution's roll and pitch by another planner's (heading kept) and price the
    // configuration there, so that what reads the plan (propulsive force) is consistent with it.
    Mat3 imposeRollPitch(double roll, double pitch, const Vec3 &F_req_W, const Vec3 &v_air_W, const Act &u) {
        Act u_aero = u;
        for (int i = AIL_L; i <= RUD; ++i) { u_aero(i) = 0.0; }
        for (int i = W0; i <= W2; ++i) { u_aero(i) = 0.0; }
        z_(0) = roll; z_(1) = pitch;
        residual(z_, F_req_W, v_air_W, u_aero, true);
        diag_.F_infeasible = infeasiblePart(diag_.F_p);
        return rot(z_);
    }

    const ConfigDiagnostics &diagnostics() const { return diag_; }
    const Vec3 &euler() const { return z_; }
    const Act &jointActuators() const { return uj_; }
    // Joint variant: the measured moment residual (torque observer), so the
    // steady moment balance is the REAL airframe's, not the model's.
    void setMomentBias(const Vec3 &tau_d) { tau_bias_ = tau_d; }

    // dF_aero/dw (world), w the wind: F depends on v_air = v - w.
    Mat3 gustAdmittance(const Mat3 &R, const Vec3 &v_air_W, const Act &u) const {
        Mat3 S;
        for (int j = 0; j < 3; ++j) {
            Vec3 d = Vec3::Zero();
            d(j) = 0.1;
            S.col(j) = -(aeroForceWorld(model_, R, u, v_air_W + d) -
                         aeroForceWorld(model_, R, u, v_air_W - d)) / 0.2;
        }
        return S;
    }

    // F_p minus its projection on the tightened envelope (body x-z; the side
    // force is the configuration's own residual and is not counted here).
    Vec3 infeasiblePart(const Vec3 &Fp) const {
        const double b = backAngle();
        const double m_up = use_margins_ ? m_up_ : reserve_z_;
        const double m_back = use_margins_ ? m_back_ : reserve_x_ * std::cos(b);
        const double m_max = use_margins_ ? m_max_ : std::max(reserve_x_, reserve_z_);
        const Eigen::Vector2d nb(std::cos(b), -std::sin(b));
        Eigen::Vector2d f(Fp.x(), Fp.z());
        for (int pass = 0; pass < 3; ++pass) {   // alternating projections on the three convex pieces
            const double db = nb.dot(f) - m_back;
            if (db < 0.0) { f -= db * nb; }
            if (!std::isnan(band_fwd_)) {
                const Eigen::Vector2d nf(std::cos(band_fwd_), -std::sin(band_fwd_));
                const double df = nf.dot(f);
                if (df > 0.0) { f -= df * nf; }
            }
            if (f.y() < m_up) { f.y() = m_up; }
            const double r = std::max(cfg_.thrust_max - m_max, 0.0);
            if (f.norm() > r) { f *= r / f.norm(); }
        }
        return Vec3(Fp.x() - f.x(), 0.0, Fp.z() - f.y());
    }

private:
    // Ideal rotor power [W] of the propulsive force at attitude z: thrust times (induced + axial inflow).
    double rotorPower(const Vec3 &z, const Vec3 &F_req_W, const Vec3 &v_air_W, const Act &u) {
        const Vec3 keep = diag_.F_p;
        const double al = diag_.alpha, be = diag_.beta;
        const auto te = diag_.terms;
        residual(z, F_req_W, v_air_W, u, true);
        const Vec3 Fp = diag_.F_p;
        diag_.F_p = keep; diag_.alpha = al; diag_.beta = be; diag_.terms = te;
        double area = 0.0;
        for (const auto &r : model_.rotors) { area += 0.25 * M_PI * r.diameter * r.diameter; }
        const double T = Fp.norm();
        const double vin = std::max(0.0, (rot(z).transpose() * v_air_W).dot(Fp) / std::max(T, 1e-3));
        return T * (0.5 * vin + std::sqrt(0.25 * vin * vin + T / (2.0 * model_.rho * area)));
    }
    // Sensitivity of the rotor power to each margin at the solution: dz/dm_i = -H^-1 J_i' dr_i/dm_i on the
    // attitude axes that are free (an axis on its trust-region bound cannot move), dP/dm_i = grad P . dz/dm_i.
    // Smoothness rows are left out: this is the settled configuration, not one cycle's step.
    void marginPrices(const Vec3 &F_req_W, const Vec3 &v_air_W, const Act &u, bool decouple) {
        const Eigen::VectorXd r0 = residual(z_, F_req_W, v_air_W, u);
        Eigen::Matrix<double, Eigen::Dynamic, 3> J(r0.size(), 3);
        Vec3 gP;
        for (int j = 0; j < 3; ++j) {
            Vec3 zp = z_, zm = z_;
            zp(j) += 1e-4; zm(j) -= 1e-4;
            J.col(j) = (residual(zp, F_req_W, v_air_W, u) - residual(zm, F_req_W, v_air_W, u)) / 2e-4;
            gP(j) = (rotorPower(zp, F_req_W, v_air_W, u) - rotorPower(zm, F_req_W, v_air_W, u)) / 2e-4;
        }
        J.bottomRows(3).setZero();
        const double bud = cfg_.margin_attitude_budget;
        for (int j = 0; j < 3; ++j) {
            const bool held = (j == 2) ? decouple : (trust_on_ && std::abs(z_(j) - z0_(j)) > bud - 1e-3);
            if (held) { J.col(j).setZero(); gP(j) = 0.0; }
        }
        const Mat3 H = J.transpose() * J + 1e-3 * Mat3::Identity();
        for (int i = 0; i < 3; ++i) {
            if (r0(2 + i) <= 0.0) { diag_.margin_price(i) = 0.0; continue; }   // margin not binding: free
            const Vec3 dz = -H.ldlt().solve(Vec3(J.row(2 + i).transpose() * cfg_.w_feasible));
            diag_.margin_price(i) = gP.dot(dz);
        }
    }
    // Damped Gauss-Newton with a step scaled (not clipped per axis) to the slew limits and a backtracking line
    // search on the true cost. The residual reads the flags margins_off_ / res_trust_ and res_prev_.
    // The trust region is a HARD box: the margined attitude is projected into +-budget (roll, pitch) around
    // the shadow's. As a soft penalty it lost to the margin it was meant to bound (a 10 N shortfall at
    // 4 /N outweighs a radian of excess at 40 /rad).
    void projectTrust(Vec3 &z) const {
        const double bud = cfg_.margin_attitude_budget;
        z(0) = std::clamp(z(0), z0_(0) - bud, z0_(0) + bud);
        z(1) = std::clamp(z(1), z0_(1) - bud, z0_(1) + bud);
    }
    void gaussNewton(Vec3 &z, const Vec3 &F_req_W, const Vec3 &v_air_W, const Act &u_aero, double step_max,
                     double dt, bool decouple) {
        if (res_trust_) { projectTrust(z); }
        double cost = residual(z, F_req_W, v_air_W, u_aero).squaredNorm();
        for (int it = 0; it < cfg_.iterations; ++it) {
            const Eigen::VectorXd r0 = residual(z, F_req_W, v_air_W, u_aero);
            Eigen::Matrix<double, Eigen::Dynamic, 3> J(r0.size(), 3);
            for (int j = 0; j < 3; ++j) {
                Vec3 zp = z, zm = z;
                zp(j) += 1e-4;
                zm(j) -= 1e-4;
                J.col(j) = (residual(zp, F_req_W, v_air_W, u_aero) - residual(zm, F_req_W, v_air_W, u_aero)) / 2e-4;
            }
            if (decouple) { J.col(2).setZero(); }   // yaw held: dz(2) = 0 exactly
            const Mat3 H = J.transpose() * J + 1e-3 * Mat3::Identity();
            Vec3 dz = -H.ldlt().solve(J.transpose() * r0);
            if (!dz.allFinite()) { break; }
            double scale = 1.0;
            for (int j = 0; j < 3; ++j) {
                const double lim = ((j < 2) ? step_max : cfg_.yaw_rate_max * dt) / cfg_.iterations;
                if (std::abs(dz(j)) * scale > lim) { scale = lim / std::abs(dz(j)); }
            }
            dz *= scale;
            bool accepted = false;
            for (int ls = 0; ls < 4; ++ls) {
                Vec3 zn = z + dz;
                zn(0) = std::clamp(zn(0), -max_tilt_, max_tilt_);
                zn(1) = std::clamp(zn(1), -max_tilt_, max_tilt_);
                zn(2) = wrap(zn(2));
                if (res_trust_) { projectTrust(zn); }
                const double cn = residual(zn, F_req_W, v_air_W, u_aero).squaredNorm();
                if (cn < cost) { z = zn; cost = cn; accepted = true; break; }
                dz *= 0.5;
            }
            if (!accepted) { break; }
        }
    }

    static double wrap(double a) {
        while (a > M_PI) { a -= 2.0 * M_PI; }
        while (a < -M_PI) { a += 2.0 * M_PI; }
        return a;
    }
    static double over(double x) { return x > 0.0 ? x : 0.0; }

    // Yaw from the heading terms only (decoupled): reference heading, sideslip and
    // smoothness with the full residual's weights; 1-D Gauss-Newton, slew-limited
    // like the full solve. Sideslip counts only while the (estimated) air comes from
    // ahead of the REFERENCE heading: in forward flight it always does, and air from
    // behind means near-hover in wind or a wrong estimate (offline a sign-flipped
    // near-hover estimate put it at 167 deg), when the reference heading should hold.
    double solveYaw(const Vec3 &v_air_W, double dt) const {
        const double Vh = std::hypot(v_air_W.x(), v_air_W.y());
        const bool air = Vh > 0.5;
        const double psi_a = air ? std::atan2(v_air_W.y(), v_air_W.x()) : 0.0;
        const double a0 = cfg_.ahead_deg * M_PI / 180.0;
        const double ahead = air ? std::clamp((2.0 * a0 - std::abs(wrap(psi_a - psi_ref_))) / a0, 0.0, 1.0) : 0.0;
        auto res = [&](double y) {
            Eigen::Vector3d r;
            r << w_heading_ * wrap(y - psi_ref_), w_beta_ * ahead * (air ? wrap(y - psi_a - beta_target_) : 0.0),
                 cfg_.w_smooth * wrap(y - z_prev_(2));
            return r;
        };
        double y = z_(2);
        for (int it = 0; it < 4; ++it) {
            const Eigen::Vector3d r0 = res(y);
            const Eigen::Vector3d J = (res(y + 1e-4) - res(y - 1e-4)) / 2e-4;
            const double dy = -J.dot(r0) / (J.squaredNorm() + 1e-6);
            if (!std::isfinite(dy)) { break; }
            y = wrap(y + dy);
        }
        const double lim = cfg_.yaw_rate_max * dt;
        return wrap(z_prev_(2) + std::clamp(wrap(y - z_prev_(2)), -lim, lim));
    }

    // ---- Joint variant ----------------------------------------------------
    static constexpr int kJ = 3 + kNumAct;
    using VecJ = Eigen::Matrix<double, kJ, 1>;
    Act jscale() const {
        Act sc; sc.setConstant(0.1); sc.head<3>().setConstant(100.0); return sc;
    }
    Eigen::VectorXd residualJoint(const Vec3 &z, const Act &u, const Vec3 &F_req_W, const Vec3 &v_air_W,
                                  bool record = false) {
        const Mat3 R = rot(z);
        Vec3 v_bc = R.transpose() * v_air_W;
        if (coord_ > 0.0) {
            const double vh = std::hypot(v_bc.x(), v_bc.y());
            const double vy = (1.0 - coord_) * v_bc.y();
            v_bc.x() = std::copysign(std::sqrt(std::max(0.0, vh * vh - vy * vy)), v_bc.x());
            v_bc.y() = vy;
        }
        const RotorStates rs = rotorStates(model_, u, v_bc, Vec3::Zero());
        const Wrench Wp = propulsionWrench(model_, rs);
        const Wrench Wa = aeroWrench(model_, u, v_bc, Vec3::Zero(), rs);
        const Vec3 F_W = R * (Wp.F + Wa.F);
        const Vec3 M = Wp.M + Wa.M;
        Vec3 Fp = Vec3::Zero();
        for (int i = 0; i < 3; ++i) { Fp += rs[i].thrust * rs[i].axis; }
        const Vec3 v_b = R.transpose() * v_air_W;
        const double V = v_air_W.norm();
        const double back = std::tan(backAngle());
        const double v_up = over(reserve_z_ - Fp.z());
        const double v_back = over(back * std::max(Fp.z(), 0.0) + reserve_x_ - Fp.x()) + fwdViolation(Fp);
        const double v_max = over(Fp.norm() + std::max(reserve_x_, reserve_z_) - cfg_.thrust_max);
        double alpha = 0.0, ex_alpha = 0.0;
        if (w_alpha_ > 0.0 && v_b.x() > 0.5 * V) {
            alpha = surfaceAlpha(model_.surfaces[wing_], v_b);
            ex_alpha = over(alpha - alpha_limit_) + over(-alpha_limit_ - alpha);
        }
        double beta = 0.0;
        const double Vh = std::hypot(v_air_W.x(), v_air_W.y());
        if (Vh > 0.5) { beta = wrap(z(2) - std::atan2(v_air_W.y(), v_air_W.x())); }
        const Act sc = jscale();
        Eigen::VectorXd r(3 + 3 + 3 + 1 + 1 + 1 + 1 + 2 + 3 + 3 + kNumAct + 2);
        int k = 0;
        for (int i = 0; i < 3; ++i) { r(k++) = cfg_.w_joint_force * (F_W(i) - F_req_W(i)); }
        for (int i = 0; i < 3; ++i) { r(k++) = cfg_.w_joint_moment * (M(i) + (cfg_.joint_moment_bias ? tau_bias_(i) : 0.0)); }
        r(k++) = cfg_.w_feasible * v_up;
        r(k++) = cfg_.w_feasible * v_back;
        r(k++) = cfg_.w_feasible * v_max;
        r(k++) = cfg_.w_power * Fp.norm();
        r(k++) = w_alpha_ * ex_alpha;
        r(k++) = w_heading_ * wrap(z(2) - psi_ref_);
        r(k++) = w_beta_ * wrap(beta - beta_target_);
        r(k++) = w_level_ * z(0);
        r(k++) = w_level_ * z(1);
        r(k++) = cfg_.w_smooth * (z(0) - z_prev_(0));
        r(k++) = cfg_.w_smooth * (z(1) - z_prev_(1));
        r(k++) = cfg_.w_smooth * wrap(z(2) - z_prev_(2));
        r(k++) = cfg_.w_joint_surf * u(AIL_L) / sc(AIL_L);
        r(k++) = cfg_.w_joint_surf * u(ELEV) / sc(ELEV);
        r(k++) = cfg_.w_joint_surf * u(RUD) / sc(RUD);
        for (int i = 0; i < kNumAct; ++i) { r(k++) = cfg_.w_joint_move * (u(i) - uj_prev_(i)) / sc(i); }
        r(k++) = 0.05 * (u(CHI0) - u(CHI1)) / sc(CHI0);
        r(k++) = 0.05 * (u(W0) - u(W1)) / sc(W0);
        if (record) { diag_.F_p = Fp; diag_.alpha = alpha; diag_.beta = beta; }
        return r;
    }

    void solveJoint(const Vec3 &F_req_W, const Vec3 &v_air_W, const Act &u_now, double dt, bool decouple) {
        if (!uj_init_) { uj_ = u_now; uj_init_ = true; }
        uj_(AIL_R) = -uj_(AIL_L);
        uj_prev_ = uj_;
        const Act sc = jscale();
        // Actuator bounds (no windmilling, at the current attitude's airflow).
        Act lo, hi;
        for (int i = 0; i < 3; ++i) { lo(i) = model_.rotors[i].w_min; hi(i) = model_.rotors[i].w_max; }
        lo(CHI0) = lo(CHI1) = model_.tilt_min; hi(CHI0) = hi(CHI1) = model_.tilt_max;
        for (int i = AIL_L; i <= RUD; ++i) { lo(i) = -model_.surf_max; hi(i) = model_.surf_max; }
        if (lim_set_) { lo = lo.cwiseMax(lim_lo_); hi = hi.cwiseMin(lim_hi_).cwiseMax(lo); }
        {
            const Vec3 vb = rot(z_).transpose() * v_air_W;
            const RotorStates rs = rotorStates(model_, uj_, vb, Vec3::Zero());
            for (int i = 0; i < 3; ++i) {
                const double v_ax = vb.dot(rs[i].axis);
                if (v_ax > 0.0) {
                    const Rotor &ro = model_.rotors[i];
                    lo(i) = std::min(std::max(lo(i), 2.0 * M_PI * v_ax / (0.9 * ro.j0 * ro.diameter)), hi(i));
                }
            }
        }
        uj_ = uj_.cwiseMax(lo).cwiseMin(hi);
        const double step_max = cfg_.rate_max * dt;
        double cost = residualJoint(z_, uj_, F_req_W, v_air_W).squaredNorm();
        for (int it = 0; it < cfg_.joint_iterations; ++it) {
            const Eigen::VectorXd r0 = residualJoint(z_, uj_, F_req_W, v_air_W);
            Eigen::Matrix<double, Eigen::Dynamic, kJ> J(r0.size(), kJ);
            for (int j = 0; j < kJ; ++j) {
                Vec3 zp = z_; Act up = uj_;
                double h;
                if (j < 3) { h = 1e-4; zp(j) += h; }
                else { h = 1e-3 * sc(j - 3); up(j - 3) += h; if (j - 3 == AIL_L) { up(AIL_R) = -up(AIL_L); } }
                J.col(j) = (residualJoint(zp, up, F_req_W, v_air_W) - r0) / h * ((j < 3) ? 1.0 : sc(j - 3));
            }
            J.col(3 + AIL_R).setZero();
            VecJ lo_s, hi_s;
            for (int j = 0; j < 3; ++j) {
                const double lim = ((j < 2) ? step_max : cfg_.yaw_rate_max * dt) / cfg_.joint_iterations;
                lo_s(j) = -lim; hi_s(j) = lim;
            }
            if (decouple) { J.col(2).setZero(); lo_s(2) = hi_s(2) = 0.0; }
            for (int i = 0; i < kNumAct; ++i) {
                lo_s(3 + i) = std::max((lo(i) - uj_(i)) / sc(i), -3.0);
                hi_s(3 + i) = std::min((hi(i) - uj_(i)) / sc(i), 3.0);
            }
            lo_s(3 + AIL_R) = hi_s(3 + AIL_R) = 0.0;
            Eigen::VectorXd b = -r0;
            VecJ d = solveBoxLS<kJ>(J, b, lo_s, hi_s, 1e-6);
            bool accepted = false;
            for (int ls = 0; ls < 4; ++ls) {
                Vec3 zn = z_ + d.head<3>();
                zn(0) = std::clamp(zn(0), -max_tilt_, max_tilt_);
                zn(1) = std::clamp(zn(1), -max_tilt_, max_tilt_);
                zn(2) = wrap(zn(2));
                Act un = uj_ + d.tail<kNumAct>().cwiseProduct(sc);
                un(AIL_R) = -un(AIL_L);
                un = un.cwiseMax(lo).cwiseMin(hi);
                const double cn = residualJoint(zn, un, F_req_W, v_air_W).squaredNorm();
                if (cn < cost) { z_ = zn; uj_ = un; cost = cn; accepted = true; break; }
                d *= 0.5;
            }
            if (!accepted) { break; }
        }
        diag_.cost = residualJoint(z_, uj_, F_req_W, v_air_W, true).squaredNorm();
    }

    Eigen::VectorXd residual(const Vec3 &z, const Vec3 &F_req_W, const Vec3 &v_air_W, const Act &u,
                             bool record = false) {
        const Mat3 R = rot(z);
        // Coordinated pricing: in forward flight the candidate attitude is
        // priced at ZERO sideslip (same airspeed). Otherwise yawing into
        // sideslip buys side force from the fuselage (CdA_y 0.178 m^2), and
        // the solve used it: commanded yaw -> real sideslip -> real side
        // force -> lateral drift -> more yaw, a positive loop that walked the
        // heading 40 deg off and pinned the rudder (turbulent decelerations).
        // Lateral force must come from banking. In hover the real crosswind
        // is priced as it is (a pinned heading must lean into it), so the
        // blend follows the same speed schedule as the coordination term.
        Vec3 v_bc = R.transpose() * v_air_W;
        if (coord_ > 0.0) {
            const double vh = std::hypot(v_bc.x(), v_bc.y());
            const double vy = (1.0 - coord_) * v_bc.y();
            const double vx = std::copysign(std::sqrt(std::max(0.0, vh * vh - vy * vy)), v_bc.x());
            v_bc.x() = vx; v_bc.y() = vy;
        }
        const RotorStates rs_a = rotorStates(model_, u, v_bc, Vec3::Zero());
        const Wrench Wa = aeroWrench(model_, u, v_bc, Vec3::Zero(), rs_a);
        const Vec3 F_aero = R * Wa.F;
        const Vec3 Fp = R.transpose() * (F_req_W - F_aero);
        const Vec3 v_b = R.transpose() * v_air_W;
        const double V = v_air_W.norm();
        // Envelope of what tilt + thrust can make, with the reserves: the
        // propulsive force must stay R_z above zero upward, R_x forward of the
        // backward-tilt stop (plus the differential kept for yaw), and inside
        // the thrust bound.
        double v_up, v_back, v_max;
        if (margins_off_) {   // shadow: the physical envelope only
            const double b = backAngle();
            v_up = over(-Fp.z());
            v_back = over(-(std::cos(b) * Fp.x() - std::sin(b) * Fp.z())) + fwdViolation(Fp);
            v_max = over(Fp.norm() - cfg_.thrust_max);
        } else if (use_margins_) {
            const double b = backAngle();
            v_up = over(m_up_ - Fp.z());
            v_back = over(m_back_ - (std::cos(b) * Fp.x() - std::sin(b) * Fp.z())) + fwdViolation(Fp);
            v_max = over(Fp.norm() + m_max_ - cfg_.thrust_max);
        } else {
            const double back = std::tan(backAngle());
            v_up = over(reserve_z_ - Fp.z());
            v_back = over(back * std::max(Fp.z(), 0.0) + reserve_x_ - Fp.x()) + fwdViolation(Fp);
            v_max = over(Fp.norm() + std::max(reserve_x_, reserve_z_) - cfg_.thrust_max);
        }
        // Wing angle of attack (only meaningful with airflow).
        // Stall protection is about a wing flying INTO the air: reversed or
        // edgewise flow (a tail wind in hover) cannot be fixed by pitching.
        double alpha = 0.0, ex_alpha = 0.0;
        if (w_alpha_ > 0.0 && v_b.x() > 0.5 * V) {
            alpha = surfaceAlpha(model_.surfaces[wing_], v_b);
            ex_alpha = over(alpha - alpha_limit_) + over(-alpha_limit_ - alpha);
        }
        // Sideslip as a HEADING error: the body heading against the direction
        // the air moves past it (nose into the relative wind, horizontal), so
        // it can only act through yaw. The body-axis sideslip asin(v_b.y/V)
        // can also be reduced by pitching and rolling the side flow out of
        // body y -- in a pinned crosswind hover that pulled the airframe to
        // 45 deg nose-up. Weighted by the horizontal airspeed.
        double beta = 0.0;
        const double Vh = std::hypot(v_air_W.x(), v_air_W.y());
        if (Vh > 0.5) { beta = wrap(z(2) - std::atan2(v_air_W.y(), v_air_W.x())); }
        // Yaw feasibility: the airframe's aerodynamic yaw moment at this
        // attitude against the yaw the actuators can make here -- differential
        // tilt up to the backward stop (front pair's thrust at the arm), the
        // reaction-torque split, and the rudder when the flow is from ahead.
        const double Tf = Fp.norm() * (2.0 / 3.0 + std::min(1.0, V / 10.0) / 3.0);
        const double gamma = std::atan2(Fp.x(), std::max(Fp.z(), 1e-3));
        const double d_back = std::clamp(gamma - cfg_.tilt_back, 0.0, 0.45);
        double auth = Tf * 0.215 * std::sin(d_back) + 0.1;
        if (v_b.x() > 0.5 * V) {
            const double q = 0.5 * model_.rho * V * V;
            auth += q * 0.0185 * 4.75 * 0.6 * 0.6 * 0.62;   // rudder: S CLa tau delta l
        }
        const double ex_yaw = over(std::abs(Wa.M.z()) - cfg_.yaw_authority_use * auth);
        if (record) {
            diag_.F_p = Fp;
            diag_.alpha = alpha;
            diag_.beta = beta;
        }
        Eigen::VectorXd r(14);
        r << cfg_.w_side * Fp.y(),
             cfg_.w_yaw_feasible * ex_yaw,
             cfg_.w_feasible * v_up,
             cfg_.w_feasible * v_back,
             cfg_.w_feasible * v_max,
             cfg_.w_power * Fp.norm(),
             w_alpha_ * ex_alpha,
             w_heading_ * wrap(z(2) - psi_ref_),
             w_beta_ * wrap(beta - beta_target_),
             w_level_ * z(0),
             w_level_ * z(1),
             cfg_.w_smooth * (z(0) - res_prev_(0)),
             cfg_.w_smooth * (z(1) - res_prev_(1)),
             cfg_.w_smooth * wrap(z(2) - res_prev_(2));
        if (record) { diag_.terms = r; }
        return r;
    }

    VehicleModel model_;
    ConfigSolverConfig cfg_;
    ConfigDiagnostics diag_;
    Vec3 z_ = Vec3::Zero();
    Vec3 z_prev_ = Vec3::Zero();
    int wing_ = 0;
    bool initialised_ = false;
    double reserve_x_ = 0.0, reserve_z_ = 0.0, alpha_limit_ = 0.3;
    bool use_margins_ = false;
    double lift_scale_ = 1.0;
    double m_up_ = 0.0, m_back_ = 0.0, m_max_ = 0.0;
    // Trust region (margin_attitude_budget): shadow solution and the residual's switches.
    Vec3 z0_ = Vec3::Zero(), res_prev_ = Vec3::Zero();
    bool shadow_init_ = false, trust_on_ = false, margins_off_ = false, res_trust_ = false;
    double decel_ref_ = 0.0;
    double w_heading_ = 1.0, w_beta_ = 0.0, psi_ref_ = 0.0;
    double decouple_left_ = 0.0;   // remaining decoupled time after a deceleration [s]
    double w_level_ = 3.0, w_alpha_ = 0.0;
    double yaw_margin_ = 4.0 * M_PI / 180.0;
    double max_tilt_ = 0.45;
    double v_ref_ = 0.0;
    double coord_ = 0.0;
    double beta_target_ = 0.0;   // fault mode only
    Act lim_lo_ = Act::Zero(), lim_hi_ = Act::Zero();
    bool lim_set_ = false;
    double band_back_ = std::nan(""), band_fwd_ = std::nan("");
    // Violation of the forward bound on the propulsive direction (0 when there is none).
    double fwdViolation(const Vec3 &Fp) const {
        if (std::isnan(band_fwd_)) { return 0.0; }
        return over(std::cos(band_fwd_) * Fp.x() - std::sin(band_fwd_) * Fp.z());
    }
    Act uj_ = Act::Zero(), uj_prev_ = Act::Zero();
    Vec3 tau_bias_ = Vec3::Zero();
    bool uj_init_ = false;
};

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_CONFIG_SOLVER_H
