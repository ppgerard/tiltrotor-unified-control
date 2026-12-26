// The forces a faulted aircraft can make with its moments balanced, per airspeed: the input of the height-velocity
// diagram's lower bound (the point-mass flight that loses the least height is computed from these sets).
//
// At airspeed V, angle of attack a and sideslip b, for each direction d of a fan in the plane (along the airspeed,
// normal to it), the actuators that push the force furthest along d with every moment within m_tol. The aircraft may
// bank about the airspeed at will, so the normal component is the force's whole component normal to the airspeed.
// Quasi-static: no body rate, no actuator dynamics, no rotation time. Whatever keeps its attitude under control needs
// at least the height computed from these sets; a recovery that lets the aircraft spin is not covered.
//
//   fault_force_set fault=loss:0:0 | stuck:3:90 [vmax=30] [dv=1] [gwing=1] [gmass=1] [fine=1] > set.csv
//   (loss:ROTOR:KEPT  or  stuck:ACTUATOR:DEG)
// CSV: V,alpha_deg,beta_deg,dir_deg,F_along,F_normal,moment_residual   (only solutions within the tolerance)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "tiltrotor_unified_control/box_ls.h"
#include "tiltrotor_unified_control/wrench_allocator.h"

using namespace unified;

namespace {
constexpr double kMTol = 0.05;      // [N m]
constexpr double kFScale = 25.0;    // about the weight [N]
constexpr double kReach = 60.0;     // the target along the direction, out of reach [N]

struct Problem {
    VehicleModel m;
    Act lo, hi;
    Vec3 v_b;                  // air velocity of the body, body axes
    Vec3 e_v;                  // its direction
    double dir = 0.0;
    double w_f = 0.03;         // weight of the pull along the direction against the moments

    void forces(const Act &u, double &Fa, double &Fn, Vec3 &M) const {
        const Wrench w = totalWrench(m, u, v_b, Vec3::Zero());
        Fa = w.F.dot(e_v);
        Fn = (w.F - Fa * e_v).norm();
        M = w.M;
    }
    Eigen::Matrix<double, 4, 1> residual(const Act &u) const {
        double Fa, Fn; Vec3 M;
        forces(u, Fa, Fn, M);
        Eigen::Matrix<double, 4, 1> r;
        r(0) = w_f * (Fa * std::cos(dir) + Fn * std::sin(dir) - kReach) / kFScale;
        r.tail<3>() = M / 1.0;
        return r;
    }
};

// Box-constrained Levenberg-Marquardt, the ailerons one channel.
Act solve(const Problem &p, Act u) {
    Act scale; scale.setConstant(0.1); scale.head<3>().setConstant(100.0);
    u = u.cwiseMax(p.lo).cwiseMin(p.hi); u(AIL_R) = -u(AIL_L);
    auto r = p.residual(u);
    double cost = r.squaredNorm(), lambda = 1e-2;
    for (int it = 0; it < 60; ++it) {
        Eigen::Matrix<double, 4, kNumAct> J;
        for (int j = 0; j < kNumAct; ++j) {
            Act up = u; const double h = 1e-3 * scale(j); up(j) += h;
            if (j == AIL_L) { up(AIL_R) = -up(AIL_L); }
            J.col(j) = (p.residual(up) - r) / h * scale(j);
        }
        J.col(AIL_R).setZero();
        Eigen::Matrix<double, Eigen::Dynamic, kNumAct> A(4 + kNumAct, kNumAct);
        Eigen::VectorXd b(4 + kNumAct);
        A.topRows(4) = J; A.bottomRows(kNumAct) = std::sqrt(lambda) * Eigen::Matrix<double, kNumAct, kNumAct>::Identity();
        b.head(4) = -r; b.tail(kNumAct).setZero();
        Act dlo = (p.lo - u).cwiseQuotient(scale), dhi = (p.hi - u).cwiseQuotient(scale);
        dlo(AIL_R) = dhi(AIL_R) = 0.0;
        Act du = solveBoxLS<kNumAct>(A, b, dlo, dhi, 1e-12, 60).cwiseProduct(scale);
        du(AIL_R) = -du(AIL_L);
        const Act un = (u + du).cwiseMax(p.lo).cwiseMin(p.hi);
        const auto rn = p.residual(un);
        if (rn.squaredNorm() < cost) {
            const double gain = cost - rn.squaredNorm();
            u = un; r = rn; cost = rn.squaredNorm(); lambda = std::max(lambda * 0.3, 1e-8);
            if (gain < 1e-10) { break; }
        } else {
            lambda *= 10.0;
            if (lambda > 1e8) { break; }
        }
    }
    return u;
}
}  // namespace

int main(int argc, char **argv) {
    std::string fault = "loss:0:0";
    double vmax = 30.0, dv = 1.0, wing = 1.0, mass = 1.0; int fine = 1;   // fine: the angles' steps divided by it
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i]; const auto e = a.find('=');
        if (e == std::string::npos) { std::fprintf(stderr, "key=value expected: %s\n", a.c_str()); return 2; }
        const std::string k = a.substr(0, e), v = a.substr(e + 1);
        if (k == "fault") { fault = v; } else if (k == "vmax") { vmax = std::stod(v); } else if (k == "dv") { dv = std::stod(v); }
        else if (k == "gwing") { wing = std::stod(v); } else if (k == "gmass") { mass = std::stod(v); } else if (k == "fine") { fine = std::max(1, std::stoi(v)); }
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    Problem p; p.m = makeT2Model(); scaleAircraft(p.m, wing, mass);
    char kind[16]; int act = -1; double val = 0.0;
    if (std::sscanf(fault.c_str(), "%15[^:]:%d:%lf", kind, &act, &val) != 3 || act < 0 || act >= kNumAct) { std::fprintf(stderr, "fault %s?\n", fault.c_str()); return 2; }
    const ActuatorDynamics d = ActuatorDynamics::t2(p.m);
    p.lo = d.lo; p.hi = d.hi;
    if (std::string(kind) == "loss") {
        if (act > 2) { std::fprintf(stderr, "a loss is a rotor's\n"); return 2; }
        p.m.rotors[act].k *= val; p.m.rotors[act].drag_coef *= val; p.m.rotors[act].roll_coef *= val;
    } else {
        p.lo(act) = p.hi(act) = val * M_PI / 180.0;
        if (act == AIL_L) { p.lo(AIL_R) = p.hi(AIL_R) = -p.lo(AIL_L); }
    }
    std::printf("V,alpha_deg,beta_deg,dir_deg,F_along,F_normal,moment_residual\n");
    const double r2 = M_PI / 180.0;
    for (double V = 0.0; V <= vmax + 1e-9; V += dv) {
        for (double al = -20; al <= 100 + 1e-9; al += 5.0 / fine) {
            for (double be = -30; be <= 30 + 1e-9; be += 15.0 / fine) {
                p.e_v = Vec3(std::cos(al * r2) * std::cos(be * r2), std::sin(be * r2), -std::sin(al * r2) * std::cos(be * r2));
                p.v_b = V * p.e_v;
                for (double di = -90; di <= 180 + 1e-9; di += 30.0 / fine) {
                    p.dir = di * r2;
                    double best = -1e9, Fa_b = 0, Fn_b = 0, m_b = 0;
                    for (int s = 0; s < 4; ++s) {   // starts: rotors idle or high, nacelles up or forward
                        Act u = Act::Zero();
                        u.head<3>().setConstant(s & 1 ? 700.0 : 200.0);
                        u(CHI0) = u(CHI1) = s & 2 ? 1.2 : 0.1;
                        u = solve(p, u);
                        double Fa, Fn; Vec3 M; p.forces(u, Fa, Fn, M);
                        if (M.cwiseAbs().maxCoeff() > kMTol) { continue; }
                        const double reach = Fa * std::cos(p.dir) + Fn * std::sin(p.dir);
                        if (reach > best) { best = reach; Fa_b = Fa; Fn_b = Fn; m_b = M.cwiseAbs().maxCoeff(); }
                    }
                    if (best > -1e8) { std::printf("%.2f,%g,%g,%g,%.3f,%.3f,%.4f\n", V, al, be, di, Fa_b, Fn_b, m_b); }
                }
            }
        }
    }
    return 0;
}
