#ifndef TILTROTOR_UNIFIED_CONTROL_VEHICLE_MODEL_H
#define TILTROTOR_UNIFIED_CONTROL_VEHICLE_MODEL_H

// The controller's model of the T2 over the WHOLE envelope: every actuator
// (three rotor speeds, two nacelle tilts, ailerons, elevator, rudder) and an
// aerodynamic model valid at every angle of attack, so the same equations hold
// in hover, through the transition and in wing-borne flight.
//
// It mirrors the simulator's BodyAero (plant v3) by construction -- same lift
// law (linear blended into flat plate around stall), same per-axis drag, same
// propeller inflow law -- with NOMINAL parameters. The Monte-Carlo perturbs the
// plant, never this model, so the controller always flies a model error.
//
// Frames: body FLU about the centre of mass; "air velocity" is the BODY's
// velocity relative to the air (so a headwind gives v_air.x > 0).
//
// ROS-free, header-only, allocation-free per call.

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <eigen3/Eigen/Eigen>

namespace unified {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

// Actuator vector: rotor speeds [rad/s], nacelle tilts [rad] (0 = rotor axis
// along body +z, positive tilts the thrust FORWARD), surface deflections [rad]
// (joint angles, signs as the simulator's joints).
inline constexpr int kNumAct = 9;
using Act = Eigen::Matrix<double, kNumAct, 1>;
enum ActIdx : int { W0 = 0, W1 = 1, W2 = 2, CHI0 = 3, CHI1 = 4, AIL_L = 5, AIL_R = 6, ELEV = 7, RUD = 8 };

struct Surface {
    double area = 0.0, a0 = 0.0, cla = 0.0, alpha_stall = M_PI / 2, cd0 = 0.0, ar = 0.0, eff = 0.85;
    double cd90 = 2.0;         // broadside normal-force coefficient (2.0 = 2-D plate)
    Vec3 cp = Vec3::Zero();
    Vec3 fwd = Vec3::UnitX();
    Vec3 up = Vec3::UnitZ();
    int control = -1;          // actuator index (AIL_L..RUD) or -1
    double control_eff = 0.0;  // d(alpha)/d(deflection)
    int slip_rotor = -1;       // rotor index whose wake covers part of the span
    double slip_fraction = 0.0;
    double slip_gain = 1.5;    // wake speed at the surface, in induced velocities
};

struct Rotor {
    Vec3 pivot = Vec3::Zero();   // tilt pivot, or the rotor itself if fixed [m]
    Vec3 offset = Vec3::Zero();  // rotor centre from the pivot at zero tilt [m]
    double spin = 1.0;           // +1 ccw about the thrust axis (reaction torque -km*T)
    int tilt = -1;               // CHI0/CHI1, or -1 for a fixed rotor
    double k = 1.6e-5;           // thrust constant at zero inflow [N s^2/rad^2]
    double km = 0.018;           // drag-torque / thrust [m]
    double diameter = 0.254;
    double j0 = 0.72;            // advance ratio of zero thrust
    double ja = 0.25;            // f(J) = 1 - ja*x - (1-ja)*x^2, x = J/j0
    double w_min = 10.0, w_max = 1139.0;
    double inertia = 1.676e-4;   // spin inertia, for the gyroscopic term [kg m^2]
    // In-plane (H-) force and rolling moment of the gz MulticopterMotorModel:
    // F = -|w| * drag_coef * v_perp, M = -|w| * roll_coef * v_perp, v_perp the
    // air velocity perpendicular to the rotor axis. ~1.3 N per rotor at
    // 800 rad/s and 20 m/s; missing, it was read as wind by the air data.
    double drag_coef = 8.06428e-5;
    double roll_coef = 1e-6;
};

struct VehicleModel {
    double mass = 2.486;
    double gravity = 9.81;
    double rho = 1.2041;
    double stall_blend = 15.0;
    Mat3 inertia = Vec3(0.0808685, 0.1256707, 0.2036992).asDiagonal();
    // Non-lifting drag areas. x calibrated on published T2 Cruza cruise data
    // (see tools/plant_v3.py): 0.045 gave L/D 3.8 and a 23 m/s top speed.
    Vec3 cdA = Vec3(0.025, 0.178, 0.100);
    std::array<Vec3, 3> cp_drag{Vec3::Zero(), Vec3(-0.05, 0.0, 0.0), Vec3::Zero()};
    std::vector<Surface> surfaces;
    std::array<Rotor, 3> rotors;
    double tilt_min = -7.0 * M_PI / 180.0;
    double tilt_max = 90.0 * M_PI / 180.0;
    double surf_max = 0.78;   // joint travel [rad]
    bool inflow = true;
};

struct Wrench {
    Vec3 F = Vec3::Zero();   // body force [N]
    Vec3 M = Vec3::Zero();   // body moment about the CoM [N m]
    Wrench &operator+=(const Wrench &o) { F += o.F; M += o.M; return *this; }
    Eigen::Matrix<double, 6, 1> vec() const {
        Eigen::Matrix<double, 6, 1> v;
        v << F, M;
        return v;
    }
};

struct RotorOut {
    Vec3 axis = Vec3::UnitZ();   // thrust direction, body
    Vec3 pos = Vec3::Zero();     // rotor centre, body
    double thrust = 0.0;         // with the inflow factor [N]
    double v_induced = 0.0;      // at the disc [m/s]
    double w_abs = 0.0;          // |rotor speed| [rad/s]
    Vec3 v_perp = Vec3::Zero();  // air velocity perpendicular to the axis, body [m/s]
};
using RotorStates = std::array<RotorOut, 3>;

// ---- Elements ---------------------------------------------------------------

inline double inflowFactor(const Rotor &r, double J) {
    if (J <= 0.0) { return 1.0; }
    const double x = J / r.j0;
    return std::max(0.0, 1.0 - r.ja * x - (1.0 - r.ja) * x * x);
}

inline Vec3 rotorAxis(double tilt) { return Vec3(std::sin(tilt), 0.0, std::cos(tilt)); }

inline Vec3 rotorPosition(const Rotor &r, double tilt) {
    if (r.tilt < 0) { return r.pivot + r.offset; }
    const Mat3 Ry = Eigen::AngleAxisd(tilt, Vec3::UnitY()).toRotationMatrix();
    return r.pivot + Ry * r.offset;
}

// Thrust, axis and induced velocity of each rotor at actuator state u, body
// air velocity v_air_b and body rate omega_b.
inline RotorStates rotorStates(const VehicleModel &m, const Act &u, const Vec3 &v_air_b,
                               const Vec3 &omega_b) {
    RotorStates out;
    for (int i = 0; i < 3; ++i) {
        const Rotor &r = m.rotors[i];
        const double tilt = (r.tilt >= 0) ? u(r.tilt) : 0.0;
        RotorOut &o = out[i];
        o.axis = rotorAxis(tilt);
        o.pos = rotorPosition(r, tilt);
        const double w = std::max(0.0, u(i));
        const double t0 = r.k * w * w;
        const Vec3 v_loc = v_air_b + omega_b.cross(o.pos);
        const double v_ax = v_loc.dot(o.axis);
        o.w_abs = w;
        o.v_perp = v_loc - v_ax * o.axis;
        const double n = w / (2.0 * M_PI);
        const double J = (n > 1.0) ? v_ax / (n * r.diameter) : 0.0;
        o.thrust = m.inflow ? inflowFactor(r, J) * t0 : t0;
        const double area = 0.25 * M_PI * r.diameter * r.diameter;
        const double vin = std::max(v_ax, 0.0);
        o.v_induced = -0.5 * vin + std::sqrt(0.25 * vin * vin + o.thrust / (2.0 * m.rho * area));
    }
    return out;
}

// Lift and drag of one surface (body frame), the BodyAero law.
inline Vec3 surfaceForce(const Surface &s, const Vec3 &v_b, double d_alpha, double rho, double M) {
    const Vec3 span = s.fwd.cross(s.up).normalized();
    const Vec3 vLD = v_b - v_b.dot(span) * span;
    const double speed = vLD.norm();
    if (speed < 1e-6) { return Vec3::Zero(); }
    double alpha = std::atan2(-vLD.dot(s.up), vLD.dot(s.fwd)) + s.a0 + d_alpha;
    while (alpha > M_PI) { alpha -= 2.0 * M_PI; }
    while (alpha < -M_PI) { alpha += 2.0 * M_PI; }
    const double eN = std::exp(-M * (alpha - s.alpha_stall));
    const double eP = std::exp(M * (alpha + s.alpha_stall));
    const double sigma = (1.0 + eN + eP) / ((1.0 + eN) * (1.0 + eP));
    const double cl_lin = s.cla * alpha;
    const double k = 0.5 * s.cd90;
    const double cl = (1.0 - sigma) * cl_lin + sigma * k * std::sin(2.0 * alpha);
    double cd = s.cd0 + sigma * k * (1.0 - std::cos(2.0 * alpha));
    if (s.ar > 0.0 && s.eff > 0.0) {
        cd += (1.0 - sigma) * cl_lin * cl_lin / (M_PI * s.ar * s.eff);
    }
    const double q = 0.5 * rho * speed * speed;
    const Vec3 vh = vLD / speed;
    return q * s.area * (cl * span.cross(vh) - cd * vh);
}

// Angle of attack of a surface (for envelope protection), body air velocity.
inline double surfaceAlpha(const Surface &s, const Vec3 &v_b, double d_alpha = 0.0) {
    const Vec3 span = s.fwd.cross(s.up).normalized();
    const Vec3 vLD = v_b - v_b.dot(span) * span;
    if (vLD.norm() < 1e-6) { return 0.0; }
    return std::atan2(-vLD.dot(s.up), vLD.dot(s.fwd)) + s.a0 + d_alpha;
}

// Rotor forces, their moments and the drag (reaction) torques.
inline Wrench propulsionWrench(const VehicleModel &m, const RotorStates &rs) {
    Wrench w;
    for (int i = 0; i < 3; ++i) {
        const Vec3 f = rs[i].thrust * rs[i].axis;
        // v_air is the body's velocity relative to the air, so the in-plane
        // drag opposes it: F = -|w| c v_perp.
        const Vec3 fh = -rs[i].w_abs * m.rotors[i].drag_coef * rs[i].v_perp;
        w.F += f + fh;
        w.M += rs[i].pos.cross(f + fh) - m.rotors[i].spin * m.rotors[i].km * rs[i].thrust * rs[i].axis
               - rs[i].w_abs * m.rotors[i].roll_coef * rs[i].v_perp;
    }
    return w;
}

// Gyroscopic torque of the spinning rotors while the nacelles tilt at
// tilt_rate [rad/s] (index CHI0/CHI1 order) and the body turns at omega_b.
inline Vec3 gyroscopicTorque(const VehicleModel &m, const Act &u, const Eigen::Vector2d &tilt_rate,
                             const Vec3 &omega_b) {
    Vec3 tau = Vec3::Zero();
    for (int i = 0; i < 3; ++i) {
        const Rotor &r = m.rotors[i];
        const double tilt = (r.tilt >= 0) ? u(r.tilt) : 0.0;
        const Vec3 h = r.inertia * std::max(0.0, u(i)) * r.spin * rotorAxis(tilt);
        Vec3 w_n = omega_b;
        if (r.tilt >= 0) { w_n += tilt_rate(r.tilt - CHI0) * Vec3::UnitY(); }
        tau -= w_n.cross(h);   // d(h)/dt seen from the body: reaction on the airframe
    }
    return tau;
}

// Aerodynamic wrench: per-axis body drag plus every surface (with the control
// deflections and the rotor wakes).
inline Wrench aeroWrench(const VehicleModel &m, const Act &u, const Vec3 &v_air_b,
                         const Vec3 &omega_b, const RotorStates &rs) {
    Wrench w;
    for (int i = 0; i < 3; ++i) {
        if (m.cdA(i) <= 0.0) { continue; }
        const Vec3 &r = m.cp_drag[i];
        const double vi = (v_air_b + omega_b.cross(r))(i);
        Vec3 f = Vec3::Zero();
        f(i) = -0.5 * m.rho * m.cdA(i) * vi * std::abs(vi);
        w.F += f;
        w.M += r.cross(f);
    }
    for (const Surface &s : m.surfaces) {
        const double da = (s.control >= 0) ? s.control_eff * u(s.control) : 0.0;
        const Vec3 v_b = v_air_b + omega_b.cross(s.cp);
        Vec3 f = surfaceForce(s, v_b, da, m.rho, m.stall_blend);
        if (s.slip_rotor >= 0 && s.slip_fraction > 0.0) {
            const RotorOut &r = rs[s.slip_rotor];
            const double along = std::max(0.0, r.axis.dot(s.fwd));
            const double weight = along * along * along * along;   // wake along the chord only
            if (weight > 0.0 && r.v_induced > 0.0) {
                const Vec3 fw = surfaceForce(s, v_b + s.slip_gain * r.v_induced * r.axis, da,
                                             m.rho, m.stall_blend);
                f += (s.slip_fraction * weight) * (fw - f);
            }
        }
        w.F += f;
        w.M += s.cp.cross(f);
    }
    return w;
}

inline Wrench totalWrench(const VehicleModel &m, const Act &u, const Vec3 &v_air_b,
                          const Vec3 &omega_b) {
    const RotorStates rs = rotorStates(m, u, v_air_b, omega_b);
    Wrench w = propulsionWrench(m, rs);
    w += aeroWrench(m, u, v_air_b, omega_b, rs);
    return w;
}

// Aerodynamic force only, at a given attitude, in the WORLD frame: what the
// configuration solver needs to price a candidate attitude.
inline Vec3 aeroForceWorld(const VehicleModel &m, const Mat3 &R_WB, const Act &u,
                           const Vec3 &v_air_W) {
    const Vec3 v_b = R_WB.transpose() * v_air_W;
    const RotorStates rs = rotorStates(m, u, v_b, Vec3::Zero());
    return R_WB * aeroWrench(m, u, v_b, Vec3::Zero(), rs).F;
}

// Aerodynamic wrench (body) at a given attitude, free stream only.
inline Wrench aeroWrenchAt(const VehicleModel &m, const Mat3 &R_WB, const Act &u,
                           const Vec3 &v_air_W) {
    const Vec3 v_b = R_WB.transpose() * v_air_W;
    const RotorStates rs = rotorStates(m, u, v_b, Vec3::Zero());
    return aeroWrench(m, u, v_b, Vec3::Zero(), rs);
}

// ---- The T2 (plant v3 nominal) -----------------------------------------------

inline Surface makeSurface(double area, double a0, Vec3 cp, Vec3 up, double cd0, double ar) {
    Surface s;
    s.area = area; s.a0 = a0; s.cla = 4.752798721; s.alpha_stall = 0.3391428111;
    s.cd0 = cd0; s.ar = ar; s.eff = 0.85; s.cp = cp; s.up = up;
    s.cd90 = (ar >= 5.0) ? 1.30 : (ar >= 3.5) ? 1.25 : 1.20;   // Hoerner, as plant v3
    return s;
}

inline VehicleModel makeT2Model() {
    VehicleModel m;
    const double a0 = 0.05984281113, x_w = 0.03;
    Surface lin = makeSurface(0.066, a0, Vec3(x_w, 0.155, 0), Vec3::UnitZ(), 0.03, 5.45);
    lin.slip_rotor = 1; lin.slip_fraction = 0.72;
    Surface lout = makeSurface(0.066, a0, Vec3(x_w, 0.466, 0), Vec3::UnitZ(), 0.03, 5.45);
    lout.control = AIL_L; lout.control_eff = -0.5; lout.slip_rotor = 1; lout.slip_fraction = 0.10;
    Surface rin = makeSurface(0.066, a0, Vec3(x_w, -0.155, 0), Vec3::UnitZ(), 0.03, 5.45);
    rin.slip_rotor = 0; rin.slip_fraction = 0.72;
    Surface rout = makeSurface(0.066, a0, Vec3(x_w, -0.466, 0), Vec3::UnitZ(), 0.03, 5.45);
    rout.control = AIL_R; rout.control_eff = -0.5; rout.slip_rotor = 0; rout.slip_fraction = 0.10;
    Surface elev = makeSurface(0.0247, 0.0, Vec3(-0.63, 0, 0), Vec3::UnitZ(), 0.02, 4.0);
    elev.control = ELEV; elev.control_eff = -0.6;
    Surface rud = makeSurface(0.0185, 0.0, Vec3(-0.62, 0, 0.05), Vec3::UnitY(), 0.02, 2.4);
    rud.control = RUD; rud.control_eff = 0.6;
    m.surfaces = {lin, lout, rin, rout, elev, rud};

    // rotor_0: right front (y = -0.215), ccw, tilt servo 0.
    m.rotors[0].pivot = Vec3(0.20, -0.215, 0.045);
    m.rotors[0].offset = Vec3(0.0, 0.0, -0.045);
    m.rotors[0].spin = 1.0;
    m.rotors[0].tilt = CHI0;
    // rotor_1: left front, cw, tilt servo 1.
    m.rotors[1].pivot = Vec3(0.20, 0.215, 0.045);
    m.rotors[1].offset = Vec3(0.0, 0.0, -0.045);
    m.rotors[1].spin = -1.0;
    m.rotors[1].tilt = CHI1;
    // rotor_2: tail, ccw, fixed.
    m.rotors[2].pivot = Vec3(-0.40, 0.0, 0.0);
    m.rotors[2].spin = 1.0;
    m.rotors[2].tilt = -1;
    return m;
}

// ---- The THESIS plant (plant v1, the mcthesis* campaigns) -----------------------
// Same airframe, rotors and mass properties; the BodyAero block of
// model.sdf.pristine.plantv1 with the 5c2ebe3 plugin build: per-axis drag
// (0.045, 0.178, 0.100) at the CoM, two wing halves, elevator (a0 -0.2) and
// rudder ALL at cp 0 (no aerodynamic moments), no control joints (the surfaces
// do nothing), no slipstream, no propeller inflow law, flat plate cd90 2.0.
inline VehicleModel makeT2ModelThesis() {
    VehicleModel m = makeT2Model();
    m.cdA = Vec3(0.045, 0.178, 0.100);
    m.cp_drag = {Vec3::Zero(), Vec3::Zero(), Vec3::Zero()};
    m.inflow = false;
    auto plate = [](double area, double a0, Vec3 up, double cd0, double ar) {
        Surface s = makeSurface(area, a0, Vec3::Zero(), up, cd0, ar);
        s.cd90 = 2.0;
        return s;
    };
    const double a0 = 0.05984281113;
    m.surfaces = {plate(0.132, a0, Vec3::UnitZ(), 0.03, 5.45), plate(0.132, a0, Vec3::UnitZ(), 0.03, 5.45),
                  plate(0.0247, -0.2, Vec3::UnitZ(), 0.02, 4.0), plate(0.0185, 0.0, Vec3::UnitY(), 0.02, 2.4)};
    return m;
}

// A deliberately wrong model, for robustness tests: thrust constant, drag torque,
// inertia, non-lifting drag areas and lifting-surface areas scaled.
inline void scaleModel(VehicleModel &m, double ct, double km, double inertia, double cda, double surf) {
    for (auto &r : m.rotors) { r.k *= ct; r.km *= km; }
    m.inertia *= inertia;
    m.cdA *= cda;
    for (auto &s : m.surfaces) { s.area *= surf; }
}

// Another aircraft of the same layout: the wing panels' area scaled (tail unchanged), the mass and the inertia scaled together.
inline void scaleAircraft(VehicleModel &m, double wing, double mass) {
    for (auto &s : m.surfaces) { if (s.up.z() > 0.9 && s.area > 0.05) { s.area *= wing; } }
    m.mass *= mass;
    m.inertia *= mass;
}

}  // namespace unified

#endif  // TILTROTOR_UNIFIED_CONTROL_VEHICLE_MODEL_H
