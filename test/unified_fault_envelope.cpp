// Survivability map of the T2 after an actuator fault: for each fault and each
// airspeed, does a steady, level, unaccelerated trim exist with the remaining
// actuators? Still air, the aircraft's own model (vehicle_model.h), the fault
// KNOWN (this is what any controller could achieve at best, not what ours does).
//
// Unknowns (11): the three rotor speeds, the two tilts, the aileron channel (one
// servo: left = +a, right = -a, as on the production T2), elevator, rudder, and
// roll, pitch and heading relative to the flight path (sideslip). Equations (6):
// the world force balances gravity, and the body moment is zero. Solved by
// box-constrained Levenberg-Marquardt from several starts; a cell is feasible when
// the residual falls below 0.05 N and 0.01 N m.
//
//   unified_fault_envelope [vmax=22] [dv=2] [starts=12] [plant=v3|thesis]
//
// Output, one line per fault: per airspeed,
//   o  trim found, every rotor below 95 % of its maximum speed
//   s  trim found, but some rotor at 95 % or more (no thrust left for control)
//   x  no trim (residual reported in the summary)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/vehicle_model.h"

using namespace unified;

namespace {

constexpr int N = 11;
using VecN = Eigen::Matrix<double, N, 1>;
using Vec6 = Eigen::Matrix<double, 6, 1>;

enum Var { V_W0 = 0, V_W1, V_W2, V_CHI0, V_CHI1, V_AIL, V_ELEV, V_RUD, V_ROLL, V_PITCH, V_YAW };

struct Fault {
    std::string name;
    int rotor = -1;       // rotor whose thrust constant is scaled
    double keep = 1.0;    // remaining fraction
    int var = -1;         // variable frozen
    double value = 0.0;   // frozen value [rad or rad/s]
};

Act toAct(const VecN &z) {
    Act u = Act::Zero();
    u(W0) = z(V_W0); u(W1) = z(V_W1); u(W2) = z(V_W2);
    u(CHI0) = z(V_CHI0); u(CHI1) = z(V_CHI1);
    u(AIL_L) = z(V_AIL); u(AIL_R) = -z(V_AIL);
    u(ELEV) = z(V_ELEV); u(RUD) = z(V_RUD);
    return u;
}

Mat3 attitude(const VecN &z) {
    return (Eigen::AngleAxisd(z(V_YAW), Vec3::UnitZ()) * Eigen::AngleAxisd(z(V_PITCH), Vec3::UnitY()) *
            Eigen::AngleAxisd(z(V_ROLL), Vec3::UnitX())).toRotationMatrix();
}

// Scaled residual: forces in N, moments in units of 0.1 N m.
Vec6 residual(const VehicleModel &m, const VecN &z, double V) {
    const Mat3 R = attitude(z);
    const Vec3 v_air_b = R.transpose() * Vec3(V, 0.0, 0.0);
    const Wrench w = totalWrench(m, toAct(z), v_air_b, Vec3::Zero());
    Vec6 r;
    r.head<3>() = R * w.F - Vec3(0.0, 0.0, m.mass * m.gravity);
    r.tail<3>() = w.M / 0.1;
    return r;
}

struct Trim {
    bool ok = false;
    double fres = 1e9, mres = 1e9;
    VecN z = VecN::Zero();
};

Trim solveFrom(const VehicleModel &m, VecN z, const VecN &lo, const VecN &hi, double V) {
    VecN scale;
    scale << 1000, 1000, 1000, 1, 1, 1, 1, 1, 1, 1, 1;
    z = z.cwiseMax(lo).cwiseMin(hi);
    Vec6 r = residual(m, z, V);
    double cost = r.squaredNorm(), lambda = 1e-2;
    for (int it = 0; it < 200 && cost > 1e-8; ++it) {
        Eigen::Matrix<double, 6, N> J;
        for (int j = 0; j < N; ++j) {
            const double h = (j <= V_W2) ? 0.5 : 1e-4;
            VecN zp = z;
            zp(j) += h;
            J.col(j) = (residual(m, zp, V) - r) / h * scale(j);   // per unit of scaled variable
        }
        Eigen::Matrix<double, Eigen::Dynamic, N> A(6 + N, N);
        Eigen::VectorXd b(6 + N);
        A.topRows(6) = J;
        A.bottomRows(N) = std::sqrt(lambda) * Eigen::Matrix<double, N, N>::Identity();
        b.head(6) = -r;
        b.tail(N).setZero();
        const VecN dlo = (lo - z).cwiseQuotient(scale), dhi = (hi - z).cwiseQuotient(scale);
        const VecN dy = solveBoxLS<N>(A, b, dlo, dhi, 1e-12, 60);
        const VecN zn = (z + dy.cwiseProduct(scale)).cwiseMax(lo).cwiseMin(hi);
        const Vec6 rn = residual(m, zn, V);
        if (rn.squaredNorm() < cost) {
            z = zn; r = rn; cost = rn.squaredNorm();
            lambda = std::max(lambda * 0.3, 1e-8);
        } else {
            lambda *= 10.0;
            if (lambda > 1e8) { break; }
        }
    }
    Trim t;
    t.z = z;
    t.fres = r.head<3>().norm();
    t.mres = 0.1 * r.tail<3>().norm();
    t.ok = t.fres < 0.05 && t.mres < 0.01;
    return t;
}

Trim trimAt(const VehicleModel &m0, const Fault &f, double V, int starts, std::mt19937 &rng) {
    VehicleModel m = m0;
    if (f.rotor >= 0) { m.rotors[f.rotor].k *= f.keep; }
    VecN lo, hi;
    for (int i = 0; i < 3; ++i) { lo(i) = m.rotors[i].w_min; hi(i) = m.rotors[i].w_max; }
    lo(V_CHI0) = lo(V_CHI1) = m.tilt_min;
    hi(V_CHI0) = hi(V_CHI1) = m.tilt_max;
    for (int i = V_AIL; i <= V_RUD; ++i) { lo(i) = -m.surf_max; hi(i) = m.surf_max; }
    lo(V_ROLL) = -0.6; hi(V_ROLL) = 0.6;      // +-34 deg of bank
    lo(V_PITCH) = -0.5; hi(V_PITCH) = 0.6;
    lo(V_YAW) = -0.6; hi(V_YAW) = 0.6;        // sideslip
    if (f.var >= 0) { lo(f.var) = hi(f.var) = f.value; }

    const double w_h = std::sqrt(m.mass * m.gravity / 3.0 / m0.rotors[0].k);
    std::vector<VecN> guesses;
    VecN g = VecN::Zero();
    g.head<3>().setConstant(w_h);
    guesses.push_back(g);                                      // hover-like
    g(V_CHI0) = g(V_CHI1) = std::min(1.4, 0.08 * V);
    g.head<3>().setConstant(std::max(400.0, w_h * (1.0 - 0.03 * V)));
    guesses.push_back(g);                                      // conversion-like
    std::uniform_real_distribution<double> U(0.0, 1.0);
    while (static_cast<int>(guesses.size()) < starts) {
        VecN r;
        for (int i = 0; i < N; ++i) { r(i) = lo(i) + U(rng) * (hi(i) - lo(i)); }
        guesses.push_back(r);
    }
    Trim best;
    for (const VecN &z0 : guesses) {
        const Trim t = solveFrom(m, z0, lo, hi, V);
        if (t.fres + 10 * t.mres < best.fres + 10 * best.mres) { best = t; }
        if (best.ok) { break; }
    }
    return best;
}

}  // namespace

int main(int argc, char **argv) {
    double vmax = 22.0, dv = 2.0;
    int starts = 12;
    std::string plant = "v3";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto eq = a.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
        if (k == "vmax") { vmax = std::stod(v); }
        else if (k == "dv") { dv = std::stod(v); }
        else if (k == "starts") { starts = std::stoi(v); }
        else if (k == "plant") { plant = v; }
    }
    const VehicleModel m = (plant == "thesis") ? makeT2ModelThesis() : makeT2Model();
    const double d2r = M_PI / 180.0;
    std::vector<Fault> faults = {
        {"none"},
        {"w0 (front right) 70%", 0, 0.7}, {"w0 50%", 0, 0.5}, {"w0 lost", 0, 0.0},
        {"w1 (front left) 50%", 1, 0.5}, {"w1 lost", 1, 0.0},
        {"w2 (tail) 50%", 2, 0.5}, {"w2 lost", 2, 0.0},
        {"chi0 stuck -7 deg", -1, 1, V_CHI0, -7 * d2r}, {"chi0 stuck 0", -1, 1, V_CHI0, 0.0},
        {"chi0 stuck 30 deg", -1, 1, V_CHI0, 30 * d2r}, {"chi0 stuck 60 deg", -1, 1, V_CHI0, 60 * d2r},
        {"chi0 stuck 90 deg", -1, 1, V_CHI0, 90 * d2r},
        {"aileron stuck 0", -1, 1, V_AIL, 0.0}, {"aileron stuck 10 deg", -1, 1, V_AIL, 10 * d2r},
        {"elevator stuck 0", -1, 1, V_ELEV, 0.0}, {"elevator stuck 10 deg", -1, 1, V_ELEV, 10 * d2r},
        {"elevator stuck -10 deg", -1, 1, V_ELEV, -10 * d2r},
        {"rudder stuck 0", -1, 1, V_RUD, 0.0}, {"rudder stuck 10 deg", -1, 1, V_RUD, 10 * d2r},
    };
    std::printf("plant %s, still air, level flight; o = trim with rotor margin, s = trim with a rotor >= 95%%, x = none\n",
                plant.c_str());
    std::printf("%-24s", "fault \\ V [m/s]");
    for (double V = 0; V <= vmax + 1e-9; V += dv) { std::printf("%4.0f", V); }
    std::printf("\n");
    std::mt19937 rng(7);
    for (const Fault &f : faults) {
        std::printf("%-24s", f.name.c_str());
        std::string worst;
        for (double V = 0; V <= vmax + 1e-9; V += dv) {
            const Trim t = trimAt(m, f, V, starts, rng);
            char c = 'x';
            if (t.ok) {
                const double wmax = m.rotors[0].w_max;
                const bool sat = (t.z.head<3>().array() >= 0.95 * wmax).any();
                c = sat ? 's' : 'o';
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), " %.0f:%.2fN/%.3fNm", V, t.fres, t.mres);
                if (worst.size() < 60) { worst += buf; }
            }
            std::printf("%4c", c);
            std::fflush(stdout);
        }
        std::printf("   %s\n", worst.c_str());
    }
    return 0;
}
