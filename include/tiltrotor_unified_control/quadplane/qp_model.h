#ifndef TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_MODEL_H
#define TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_MODEL_H

// SECOND AIRFRAME: the TU Delft dual-axis tilting-rotor quad-plane of Mancinelli, Remes, de Croon and Smeur,
// "Unified incremental nonlinear controller for the transition control of a hybrid dual-axis tilting rotor
// quad-plane", IEEE T-RO 41 (2025). Everything here is from that paper (Tables III, IV, VII, VIII, Eqs. 18, 27,
// 30-43) unless marked PLANT ONLY: coefficients the paper sets to zero or does not give, which a simulated plant
// needs (damping derivatives, sideslip effects, stall, the gyroscopic rotor terms, the thrust law's dependence on
// the AXIAL inflow). Both controllers fly the paper's model; the plant carries the extras, so both fly the same
// model error.
//
// Frames as the paper: world NED, body FRD about the centre of gravity. Air velocity = the body's velocity
// relative to the air, in body axes (a headwind gives u > 0).
// Actuators (their Eq. 16): rotor speeds W1..W4 [rad/s], elevation tilts b1..b4 [rad] (0 = thrust up,
// -90 deg = thrust forward), azimuth tilts g1..g4 [rad], aileron [rad] (positive = positive roll rate).
// Rotors: 1 front-left, 2 front-right, 3 back-right, 4 back-left; spin sign (-1)^i (their Eq. 38), so the
// diagonal pairs (1, 3) and (2, 4) turn the same way.
//
// ROS-free, header-only.

#include <algorithm>
#include <array>
#include <cmath>

#include <eigen3/Eigen/Eigen>

namespace qp {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
inline constexpr int kRot = 4;
inline constexpr int kAct = 13;
using Act = Eigen::Matrix<double, kAct, 1>;
inline constexpr int OM = 0, EL = 4, AZ = 8, AIL = 12;

struct Aero {
    // the paper's Table VIII (the controller's model; "not mentioned ... assumed zero")
    double CD0 = 0.38, kcd = 0.2, CL0 = 0.0, CLa = 3.0, Cm0 = 0.05, Cma = -0.05, ClDa = 0.12;
    // PLANT ONLY (zero in the paper's model). Typical of a swept flying wing; randomised in the Monte-Carlo.
    double CYb = 0.0, Clb = 0.0, Clp = 0.0, Clr = 0.0, Cnb = 0.0, Cnp = 0.0, Cnr = 0.0, Cmq = 0.0;
    double alpha_stall = 0.0;   // > 0: lift blended into a flat plate beyond it (PLANT ONLY) [rad]
    double stall_blend = 40.0;  // sharpness of that blend [1/rad]
};

struct QpModel {
    double mass = 2.44, gravity = 9.81, rho = 1.225;
    Mat3 inertia = Vec3(0.156, 0.161, 0.259).asDiagonal();   // Table VII (CAD)
    double S = 0.43, cbar = 0.3, span = 1.4;                  // Table VII
    std::array<Vec3, kRot> pos{Vec3(0.38, -0.228, 0.0), Vec3(0.38, 0.228, 0.0), Vec3(-0.38, 0.228, 0.0),
                               Vec3(-0.38, -0.228, 0.0)};     // Fig. 4: l3 = l4 = 0.38 m, l1 = l2 = 0.228 m, lz = 0
    std::array<double, kRot> spin{-1.0, 1.0, -1.0, 1.0};    // (-1)^i
    double kT0 = 0.55e-5, kM0 = 0.94e-7, k_va = 0.025;       // Eq. 18: K(Va) = K0 (1 - 0.025 Va), Va <= 20 m/s
    bool axial_inflow = false;   // PLANT ONLY: the thrust law on the axial inflow instead of the airspeed
    double Jp = 0.0;             // PLANT ONLY: propeller spin inertia [kg m^2] (gyroscopic terms)
    std::array<double, kRot> eff{1.0, 1.0, 1.0, 1.0};   // PLANT ONLY: per-rotor effectiveness (1 healthy, 0 lost)
    Aero aero;
    Act lo, hi;                  // Table IV
    QpModel() {
        lo << 150, 150, 150, 150, -120, -120, -120, -120, -45, -45, -45, -45, -25;
        hi << 1400, 1400, 1400, 1400, 25, 25, 25, 25, 45, 45, 45, 45, 25;
        for (int i = EL; i < kAct; ++i) { lo(i) *= M_PI / 180.0; hi(i) *= M_PI / 180.0; }
    }
};

struct Wrench {
    Vec3 F = Vec3::Zero(), M = Vec3::Zero();
};

// Eq. 27: propeller frame -> body.
inline Mat3 Rbp(double b, double g) {
    const double cb = std::cos(b), sb = std::sin(b), cg = std::cos(g), sg = std::sin(g);
    Mat3 R;
    R << cb, 0.0, sb,
         sg * sb, cg, -sg * cb,
         -cg * sb, sg, cg * cb;
    return R;
}
// Unit thrust direction of a rotor in body axes (thrust along -z_p).
inline Vec3 thrustDir(double b, double g) { return -Rbp(b, g).col(2); }

inline double kFactor(const QpModel &m, double v) { return std::max(0.2, 1.0 - m.k_va * std::max(0.0, v)); }

// Angle of attack and sideslip from the body air velocity (FRD).
inline void alphaBeta(const Vec3 &va, double &Va, double &alpha, double &beta) {
    Va = va.norm();
    alpha = std::atan2(va.z(), va.x());
    beta = Va > 1e-3 ? std::asin(std::clamp(va.y() / Va, -1.0, 1.0)) : 0.0;
}

// THE PAPER'S AIR DATA (both controllers): airspeed from the pitot (reads ~0 with the flow from behind), sideslip from
// the vane, angle of attack as pitch minus flight-path angle (Eq. 19), the flight-path angle by Eq. 20 from the
// vertical speed z_dot (NED, ground). Returns the body air velocity the model is evaluated with, at pitch theta.
inline double flightPath(double Va, double z_dot) {
    return (Va <= 3.0 || Va <= z_dot) ? 0.0 : std::asin(std::clamp(-z_dot / Va, -1.0, 1.0));
}
inline Vec3 airDataBody(double Va, double beta, double theta, double z_dot) {
    const double al = theta - flightPath(Va, z_dot);
    return Va * Vec3(std::cos(al) * std::cos(beta), std::sin(beta), std::sin(al) * std::cos(beta));
}

// Rotor forces and moments (Eqs. 31, 37, 38 with the moment as r x F).
inline Wrench rotorWrench(const QpModel &m, const Act &u, const Vec3 &v_air_b) {
    Wrench w;
    const double Va = v_air_b.norm();
    for (int i = 0; i < kRot; ++i) {
        const Vec3 d = thrustDir(u(EL + i), u(AZ + i));
        const double vin = m.axial_inflow ? v_air_b.dot(d) : Va;   // the body's air velocity along the thrust (advance)
        const double kf = kFactor(m, vin);
        const double W = std::max(0.0, u(OM + i));
        const double T = m.eff[i] * m.kT0 * kf * W * W;
        const Vec3 f = T * d;
        w.F += f;
        w.M += m.pos[i].cross(f) - m.spin[i] * m.eff[i] * m.kM0 * kf * W * W * (-d);   // Eq. 38: -Rbp (0,0,KM W^2)(-1)^i
    }
    return w;
}

// Aerodynamic force and moment (Eqs. 32-36), body axes.
inline Wrench aeroWrench(const QpModel &m, const Act &u, const Vec3 &v_air_b, const Vec3 &omega) {
    Wrench w;
    double Va, alpha, beta;
    alphaBeta(v_air_b, Va, alpha, beta);
    if (Va < 0.3) { return w; }
    const Aero &a = m.aero;
    const double Q = 0.5 * m.rho * Va * Va * m.S;
    double CL = a.CL0 + a.CLa * alpha;
    double CD = a.CD0 + a.kcd * CL * CL;
    if (a.alpha_stall > 0.0) {   // PLANT ONLY: sigmoid blend into a flat plate past the stall angle
        const double M = a.stall_blend;
        const double eN = std::exp(-M * (alpha - a.alpha_stall)), eP = std::exp(M * (alpha + a.alpha_stall));
        const double sig = (1.0 + eN + eP) / ((1.0 + eN) * (1.0 + eP));
        CL = (1.0 - sig) * CL + sig * 0.6 * std::sin(2.0 * alpha);
        CD = (1.0 - sig) * CD + sig * (a.CD0 + 0.6 * (1.0 - std::cos(2.0 * alpha)));
    }
    const double Y = Q * a.CYb * beta, L = Q * CL, D = Q * CD;
    const double ca = std::cos(alpha), sa = std::sin(alpha), cbt = std::cos(beta), sbt = std::sin(beta);
    Mat3 Rbw;   // Eq. 28
    Rbw << ca * cbt, -ca * sbt, -sa,
           sbt, cbt, 0.0,
           sa * cbt, -sa * sbt, ca;
    w.F = Rbw * Vec3(-D, Y, -L);
    const double bb = m.span / (2.0 * Va), cc = m.cbar / (2.0 * Va);
    w.M.x() = Q * m.span * (a.Clb * beta + bb * (a.Clp * omega.x() + a.Clr * omega.z())) + Q * m.cbar * a.ClDa * u(AIL);
    w.M.y() = Q * m.cbar * (a.Cm0 + a.Cma * alpha + cc * a.Cmq * omega.y());
    w.M.z() = Q * m.span * (a.Cnb * beta + bb * (a.Cnp * omega.x() + a.Cnr * omega.z()));
    return w;
}

inline Wrench totalWrench(const QpModel &m, const Act &u, const Vec3 &v_air_b, const Vec3 &omega) {
    Wrench w = rotorWrench(m, u, v_air_b), a = aeroWrench(m, u, v_air_b, omega);
    w.F += a.F; w.M += a.M;
    return w;
}

// PLANT ONLY: rotor inertia terms (Eqs. 39, 40, 42; the tilt inertia of Eq. 41 neglected).
inline Vec3 rotorInertiaMoment(const QpModel &m, const Act &u, const Act &u_dot, const Vec3 &omega) {
    Vec3 M = Vec3::Zero();
    if (m.Jp <= 0.0) { return M; }
    for (int i = 0; i < kRot; ++i) {
        const Mat3 R = Rbp(u(EL + i), u(AZ + i));
        const Vec3 z = R.col(2);
        const double s = m.spin[i];
        M += -m.Jp * u_dot(OM + i) * s * z;                                              // Eq. 39
        M += s * (R * Vec3(0, 0, m.Jp * u(OM + i))).cross(Vec3(u_dot(AZ + i), u_dot(EL + i), 0.0));   // Eq. 40
        M += -omega.cross(s * m.Jp * u(OM + i) * z);                                     // Eq. 42
    }
    return M;
}

// Actuator dynamics (Table III): motors first order 25 rad/s, 1 ms delay; aileron first order 20 rad/s, 15 ms;
// elevation second order 60 rad/s, zeta 1.5, 11.34 rad/s rate limit, 15 ms; azimuth second order 45 rad/s,
// zeta 1.6, 9.95 rad/s, 15 ms. `scale` > 1 makes every actuator slower (robustness).
struct QpActuators {
    Act x = Act::Zero(), xd = Act::Zero();
    std::array<Act, 64> hist;   // command history (delays), at the actuator rate
    int head = 0, nfill = 0;
    double dt = 0.001, scale = 1.0;
    Act lo, hi;
    void configure(const QpModel &m, double dt_, double scale_ = 1.0) { lo = m.lo; hi = m.hi; dt = dt_; scale = scale_; }
    void reset(const Act &x0) { x = x0; xd.setZero(); for (auto &h : hist) { h = x0; } head = 0; nfill = 0; }
    static double delayOf(int i) { return i < EL ? 0.001 : 0.015; }
    void step(const Act &cmd) {
        hist[head] = cmd.cwiseMax(lo).cwiseMin(hi);
        for (int i = 0; i < kAct; ++i) {
            const int nd = std::min(63, static_cast<int>(std::lround(delayOf(i) / dt)));
            const Act &c = hist[(head - nd + 64) % 64];
            double u = c(i);
            if (i < EL || i == AIL) {   // first order
                const double wc = (i < EL ? 25.0 : 20.0) / scale;
                const double a = 1.0 - std::exp(-wc * dt);
                const double xn = x(i) + a * (u - x(i));
                xd(i) = (xn - x(i)) / dt;
                x(i) = xn;
            } else {   // second order with a rate limit
                const bool el = i < AZ;
                const double wn = (el ? 60.0 : 45.0) / scale, z = el ? 1.5 : 1.6, rmax = (el ? 11.34 : 9.95) / scale;
                const double acc = wn * wn * (u - x(i)) - 2.0 * z * wn * xd(i);
                xd(i) = std::clamp(xd(i) + acc * dt, -rmax, rmax);
                x(i) += xd(i) * dt;
            }
            x(i) = std::clamp(x(i), lo(i), hi(i));
        }
        head = (head + 1) % 64;
    }
};

}  // namespace qp

#endif  // TILTROTOR_UNIFIED_CONTROL_QUADPLANE_QP_MODEL_H
