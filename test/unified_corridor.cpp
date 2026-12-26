// Conversion corridor of the T2 as the configuration layer sees it: for each
// airspeed V in level, straight flight (still air), the largest along-track
// acceleration and deceleration the configuration can plan with the propulsive
// force inside its envelope (tilt stop, upward lift, thrust bound, minus the
// headroom margins m_up/m_back) and the wing angle of attack inside its limit.
// Also the nacelle angle and pitch at the trim (a = 0).
//
//   unified_corridor [margin=N] [alpha_slack=rad] [vmax=24] [dv=1] [tiltmin=deg]
//                    [alphamax=deg] [plate=1] [vmin=0] [amax=6] [mass=1] [wing=1]
//
// Output: V a_max a_min(decel) tilt_trim pitch_trim, one line per airspeed.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "tiltrotor_unified_control/config_solver.h"
#include "tiltrotor_unified_control/vehicle_model.h"

using namespace unified;

namespace {

struct Result {
    bool feasible = false;
    double tilt = 0.0, pitch = 0.0, infeas = 0.0, alpha = 0.0;
};

// Converge the configuration for a demanded along-track acceleration a at airspeed V.
Result trimAt(const VehicleModel &m, const ConfigSolverConfig &cc, double V, double a, double margin,
              double alpha_slack) {
    ConfigSolver S;
    S.configure(m, cc);
    S.reset(Mat3::Identity());
    S.setMargins(true, margin, margin, margin);
    S.setReferenceSpeed(V);
    S.setReferenceDecel(a < 0 ? -a : 0.0);
    const Vec3 v_air(V, 0.0, 0.0);
    const Vec3 F_req = m.mass * Vec3(a, 0.0, m.gravity);
    Act u = Act::Zero();
    const double w_h = std::sqrt(m.mass * m.gravity / 3.0 / m.rotors[0].k);
    u.head<3>().setConstant(w_h);
    Mat3 R = Mat3::Identity();
    for (int k = 0; k < 600; ++k) { R = S.solve(F_req, v_air, Mat3::Zero(), u, 0.0, 8.0, 0.01); }
    const ConfigDiagnostics &d = S.diagnostics();
    Result r;
    r.infeas = d.F_infeasible.norm();
    r.alpha = d.alpha;
    r.tilt = std::atan2(d.F_p.x(), std::max(d.F_p.z(), 1e-3));
    r.pitch = ConfigSolver::euler(R)(1);
    const bool alpha_ok = (V < cc.alpha_min_speed) || std::abs(d.alpha) <= d.alpha_limit + alpha_slack;
    r.feasible = r.infeas < 0.05 && alpha_ok;
    return r;
}

}  // namespace

int main(int argc, char **argv) {
    double margin = 0.0, alpha_slack = 0.02, vmax = 24.0, dv = 1.0, tiltmin_deg = std::nan("");
    double alphamax_deg = std::nan(""), plate = 1.0, vmin = 0.0, amax = 6.0, mass = 1.0, wing = 1.0;   // the configuration's angle-of-attack limit [deg]; stalled-wing force scale
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        const auto e = s.find('=');
        if (e == std::string::npos) { continue; }
        const std::string k = s.substr(0, e);
        const double v = std::atof(s.substr(e + 1).c_str());
        if (k == "margin") { margin = v; } else if (k == "alpha_slack") { alpha_slack = v; }
        else if (k == "vmax") { vmax = v; } else if (k == "dv") { dv = v; }
        else if (k == "tiltmin") { tiltmin_deg = v; }
        else if (k == "alphamax") { alphamax_deg = v; } else if (k == "plate") { plate = v; }
        else if (k == "vmin") { vmin = v; } else if (k == "amax") { amax = v; }   // airspeeds from; largest acceleration searched
        else if (k == "mass") { mass = v; } else if (k == "wing") { wing = v; }   // another aircraft: scales on the mass and the wing area
    }
    VehicleModel m = makeT2Model();
    m.mass *= mass;
    for (auto &sf : m.surfaces) { if (sf.ar >= 5.0) { sf.area *= wing; } }   // the four wing panels, aspect ratio kept
    // Design sweep: the backward tilt stop of the nacelles [deg] (the T2's is -7).
    if (!std::isnan(tiltmin_deg)) { m.tilt_min = tiltmin_deg * M_PI / 180.0; }
    ConfigSolverConfig cc;
    cc.iterations = 5;
    if (!std::isnan(alphamax_deg)) { cc.alpha_max = alphamax_deg * M_PI / 180.0; }
    for (auto &sf : m.surfaces) { sf.cd90 *= plate; }
    if (!std::isnan(tiltmin_deg)) { cc.tilt_back = m.tilt_min; }   // the solver keeps its own copy of the stop
    std::printf("# margin %.1f N, alpha slack %.3f rad\n#   V  a_max  a_min  tilt_trim  pitch_trim\n", margin, alpha_slack);
    for (double V = vmin; V <= vmax + 1e-9; V += dv) {
        const Result t0 = trimAt(m, cc, V, 0.0, margin, alpha_slack);
        // Bisect the largest feasible acceleration and deceleration.
        auto bisect = [&](double sgn) {
            double lo = 0.0, hi = amax;
            if (!t0.feasible) { return std::nan(""); }
            for (int it = 0; it < 14; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (trimAt(m, cc, V, sgn * mid, margin, alpha_slack).feasible) { lo = mid; } else { hi = mid; }
            }
            return sgn * lo;
        };
        std::printf("%5.1f %6.2f %6.2f %8.1f %10.1f%s\n", V, bisect(+1.0), bisect(-1.0), t0.tilt * 180 / M_PI,
                    t0.pitch * 180 / M_PI, t0.feasible ? "" : "   (no level trim)");
        std::fflush(stdout);
    }
    return 0;
}
