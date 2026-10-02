#ifndef PX4_OFFBOARD_UNIFIED_CONFIG_SOLVER_H
#define PX4_OFFBOARD_UNIFIED_CONFIG_SOLVER_H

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

#include "px4_offboard_lowlevel/unified/vehicle_model.h"

namespace unified {

struct ConfigSolverConfig {
    // Residual weights (each residual is weight * quantity).
    double w_side = 2.0;          // propulsive side force [1/N]
    double w_feasible = 4.0;      // violation of the tilt/thrust envelope [1/N]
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
    // The schedule above is on the REFERENCE speed, so coordination fades as a
    // deceleration ends -- while a headwind still holds the airspeed at 13-16 m/s.
    // The solve then buys braking from the fuselage broadside (the airbrake loop
    // coordinated pricing exists to stop): 40-70 deg of sideslip offline, and in
    // Gazebo (2 Oct, draw 34) 60 deg, the rudder pinned and 11 m of altitude lost.
    // With this on, coordination also follows the AIRSPEED while the air comes
    // from within coord_ahead_deg of the reference heading (fading out by twice
    // that), so a hover in a crosswind is still priced as it is.
    bool coord_air_ahead = false;
    double coord_ahead_deg = 30.0;
    double coord_air_v0 = 10.0;   // the airspeed factor ramps in from here ... (above any hover-in-wind
    double coord_air_v1 = 13.0;   // ... to full here: 8 m/s (beta_speed) cost the slow scenarios in wind)
    // Sideslip ENVELOPE (beta_env), the yaw counterpart of the alpha limit. When the
    // reference asks for more braking than the backward-tilt stop allows, the
    // feasibility residual (w_feasible 4/N) outweighs side force (w_side 2/N) and
    // sideslip (w_beta 6/rad), so the solve yawed the braking force out of body x --
    // and past 60 deg of sideslip the alpha penalty switches off, leaving it free to
    // brake by rolling the thrust backward (offline: v_back 2.7 -> 15.8, beta 59 deg,
    // alpha term 0; Gazebo draw 34: roll 57 deg, 11 m lost). With the envelope the
    // unreachable braking is left as a feasibility violation, i.e. along-track lag.
    // Gated like coord_air_ahead: airspeed from within ahead of the reference heading.
    bool beta_env = false;
    double beta_env_max = 15.0 * M_PI / 180.0;   // [rad]
    double w_beta_env = 40.0;                    // [1/rad], as w_alpha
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
};

struct ConfigDiagnostics {
    Vec3 F_p = Vec3::Zero();          // propulsive force at the solution, body [N]
    Vec3 gust_force_std = Vec3::Zero();   // body [N]
    double reserve_x = 0.0, reserve_z = 0.0;
    double alpha = 0.0, alpha_limit = 0.0, beta = 0.0;
    double airspeed = 0.0;
    double coord = 0.0;               // coordination blend in use (0 hover .. 1 forward flight)
    Eigen::Matrix<double, 15, 1> terms = Eigen::Matrix<double, 15, 1>::Zero();   // residual terms at the solution
    double cost = 0.0;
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

        // Weights scheduled on airspeed.
        w_heading_ = (heading_weight >= 0.0)
                         ? heading_weight
                         : cfg_.w_heading / (1.0 + (v_ref_ / cfg_.heading_speed) * (v_ref_ / cfg_.heading_speed));
        const double vb = std::min(V, v_ref_);
        const double b = std::min(1.0, (vb / cfg_.beta_speed) * (vb / cfg_.beta_speed));
        w_beta_ = cfg_.w_beta * b;
        double bc = b;
        fwd_air_ = 0.0;
        const double Vah = std::hypot(v_air_W.x(), v_air_W.y());
        if ((cfg_.coord_air_ahead || cfg_.beta_env) && Vah > 0.5) {
            const double off = std::abs(wrap(std::atan2(v_air_W.y(), v_air_W.x()) - psi_ref));
            const double a0 = cfg_.coord_ahead_deg * M_PI / 180.0;
            const double ahead = std::clamp((2.0 * a0 - off) / a0, 0.0, 1.0);
            fwd_air_ = ahead * std::clamp((Vah - cfg_.coord_air_v0) / std::max(cfg_.coord_air_v1 - cfg_.coord_air_v0, 0.1), 0.0, 1.0);
        }
        if (cfg_.coord_air_ahead) { bc = std::max(bc, fwd_air_); }
        diag_.coord = bc;
        coord_ = cfg_.coordinated_pricing ? bc : 0.0;
        const double lv = std::clamp(V / cfg_.level_speed, 0.0, 1.0);
        w_level_ = cfg_.w_level_hover + (cfg_.w_level - cfg_.w_level_hover) * lv;
        max_tilt_ = cfg_.max_tilt_hover + (cfg_.max_tilt_rad - cfg_.max_tilt_hover) * lv;
        w_alpha_ = cfg_.w_alpha * std::clamp((V - cfg_.alpha_min_speed) /
                                             std::max(cfg_.alpha_full_speed - cfg_.alpha_min_speed, 0.1), 0.0, 1.0);

        // Gust force covariance at the current solution -> reserves.
        const Mat3 R0 = rot(z_);
        const Mat3 S = gustAdmittance(R0, v_air_W, u_aero);
        const Mat3 Cb = R0.transpose() * S * Sigma_w * S.transpose() * R0;
        diag_.gust_force_std = Cb.diagonal().cwiseMax(0.0).cwiseSqrt();
        reserve_x_ = reserve_z_ = 0.0;
        if (cfg_.reserve_enable) {
            reserve_x_ = std::clamp(cfg_.reserve_k * diag_.gust_force_std.x(), cfg_.reserve_min, cfg_.reserve_max);
            if (cfg_.reserve_decel_release > 0.0) {
                reserve_x_ *= std::clamp(1.0 - decel_ref_ / cfg_.reserve_decel_release, 0.0, 1.0);
            }
            reserve_z_ = std::clamp(cfg_.reserve_k * diag_.gust_force_std.z(), cfg_.reserve_min, cfg_.reserve_max);
        }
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
        double cost = residual(z_, F_req_W, v_air_W, u_aero).squaredNorm();
        for (int it = 0; it < cfg_.iterations; ++it) {
            const Eigen::VectorXd r0 = residual(z_, F_req_W, v_air_W, u_aero);
            Eigen::Matrix<double, Eigen::Dynamic, 3> J(r0.size(), 3);
            for (int j = 0; j < 3; ++j) {
                Vec3 zp = z_, zm = z_;
                zp(j) += 1e-4;
                zm(j) -= 1e-4;
                J.col(j) = (residual(zp, F_req_W, v_air_W, u_aero) - residual(zm, F_req_W, v_air_W, u_aero)) / 2e-4;
            }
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
                Vec3 zn = z_ + dz;
                zn(0) = std::clamp(zn(0), -max_tilt_, max_tilt_);
                zn(1) = std::clamp(zn(1), -max_tilt_, max_tilt_);
                zn(2) = wrap(zn(2));
                const double cn = residual(zn, F_req_W, v_air_W, u_aero).squaredNorm();
                if (cn < cost) { z_ = zn; cost = cn; accepted = true; break; }
                dz *= 0.5;
            }
            if (!accepted) { break; }
        }
        const Eigen::VectorXd rf = residual(z_, F_req_W, v_air_W, u_aero, true);
        diag_.cost = rf.squaredNorm();
        return rot(z_);
    }

    const ConfigDiagnostics &diagnostics() const { return diag_; }
    const Vec3 &euler() const { return z_; }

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

private:
    static double wrap(double a) {
        while (a > M_PI) { a -= 2.0 * M_PI; }
        while (a < -M_PI) { a += 2.0 * M_PI; }
        return a;
    }
    static double over(double x) { return x > 0.0 ? x : 0.0; }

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
        const double back = std::tan(cfg_.tilt_back + yaw_margin_);
        const double v_up = over(reserve_z_ - Fp.z());
        const double v_back = over(back * std::max(Fp.z(), 0.0) + reserve_x_ - Fp.x());
        const double v_max = over(Fp.norm() + std::max(reserve_x_, reserve_z_) - cfg_.thrust_max);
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
        const double ex_beta = cfg_.beta_env ? fwd_air_ * over(std::abs(beta) - cfg_.beta_env_max) : 0.0;
        Eigen::VectorXd r(15);
        r << cfg_.w_side * Fp.y(),
             cfg_.w_yaw_feasible * ex_yaw,
             cfg_.w_feasible * v_up,
             cfg_.w_feasible * v_back,
             cfg_.w_feasible * v_max,
             cfg_.w_power * Fp.norm(),
             w_alpha_ * ex_alpha,
             w_heading_ * wrap(z(2) - psi_ref_),
             w_beta_ * beta,
             w_level_ * z(0),
             w_level_ * z(1),
             cfg_.w_smooth * (z(0) - z_prev_(0)),
             cfg_.w_smooth * (z(1) - z_prev_(1)),
             cfg_.w_smooth * wrap(z(2) - z_prev_(2)),
             cfg_.w_beta_env * ex_beta;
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
    double decel_ref_ = 0.0;
    double w_heading_ = 1.0, w_beta_ = 0.0, psi_ref_ = 0.0;
    double fwd_air_ = 0.0;   // forward-flight factor from the airspeed and its direction (beta_env, coord_air_ahead)
    double w_level_ = 3.0, w_alpha_ = 0.0;
    double yaw_margin_ = 4.0 * M_PI / 180.0;
    double max_tilt_ = 0.45;
    double v_ref_ = 0.0;
    double coord_ = 0.0;
};

}  // namespace unified

#endif  // PX4_OFFBOARD_UNIFIED_CONFIG_SOLVER_H
