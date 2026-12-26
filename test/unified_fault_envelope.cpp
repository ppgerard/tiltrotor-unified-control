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
//   unified_fault_envelope [vmin=0] [vmax=22] [dv=2] [starts=12] [plant=v3|thesis] [gwing=1] [gmass=1]
//
// Output, one line per fault: per airspeed,
//   o  trim found, every rotor below 85 % of its maximum speed (~28 % of the thrust left for control)
//   s  trim found, but some rotor at 85 % or more
//   x  no trim (residual reported in the summary)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "tiltrotor_unified_control/fault_trim.h"
#include "tiltrotor_unified_control/wrench_allocator.h"

using namespace unified;

namespace {

using Var = FaultTrim::Var;

struct Fault {
    std::string name;
    int rotor = -1;       // rotor whose thrust constant is scaled
    double keep = 1.0;    // remaining fraction
    int act = -1;         // actuator frozen (both ailerons for AIL_L)
    double value = 0.0;   // frozen value [rad]
};

FaultTrim::Result trimAt(const VehicleModel &m0, const Fault &f, double V, int starts) {
    VehicleModel m = m0;
    if (f.rotor >= 0) { m.rotors[f.rotor].k *= f.keep; }
    ActuatorDynamics d = ActuatorDynamics::t2(m);
    if (f.act >= 0) {
        d.lo(f.act) = d.hi(f.act) = f.value;
        if (f.act == AIL_L) { d.lo(AIL_R) = d.hi(AIL_R) = -f.value; }
    }
    return FaultTrim::solve(m, d.lo, d.hi, V, nullptr, starts - 2);
}

}  // namespace

int main(int argc, char **argv) {
    double vmin = 0.0, vmax = 22.0, dv = 2.0, wing = 1.0, mass = 1.0;
    int starts = 12;
    std::string plant = "v3";
    std::string show;   // print the trim of the faults whose name contains this
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto eq = a.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
        if (k == "vmax") { vmax = std::stod(v); }
        else if (k == "dv") { dv = std::stod(v); }
        else if (k == "vmin") { vmin = std::stod(v); }
        else if (k == "gwing") { wing = std::stod(v); }
        else if (k == "gmass") { mass = std::stod(v); }
        else if (k == "starts") { starts = std::stoi(v); }
        else if (k == "plant") { plant = v; }
        else if (k == "show") { show = v; }
    }
    VehicleModel m = (plant == "thesis") ? makeT2ModelThesis() : makeT2Model();
    scaleAircraft(m, wing, mass);
    const double d2r = M_PI / 180.0;
    std::vector<Fault> faults = {
        {"none"},
        {"w0 (front right) 70%", 0, 0.7}, {"w0 50%", 0, 0.5}, {"w0 lost", 0, 0.0},
        {"w1 (front left) 50%", 1, 0.5}, {"w1 lost", 1, 0.0},
        {"w2 (tail) 50%", 2, 0.5}, {"w2 lost", 2, 0.0},
        {"chi0 stuck -7 deg", -1, 1, CHI0, -7 * d2r}, {"chi0 stuck 0", -1, 1, CHI0, 0.0},
        {"chi0 stuck 30 deg", -1, 1, CHI0, 30 * d2r}, {"chi0 stuck 60 deg", -1, 1, CHI0, 60 * d2r},
        {"chi0 stuck 90 deg", -1, 1, CHI0, 90 * d2r},
        {"aileron stuck 0", -1, 1, AIL_L, 0.0}, {"aileron stuck 3 deg", -1, 1, AIL_L, 3 * d2r},
        {"aileron stuck 10 deg", -1, 1, AIL_L, 10 * d2r},
        {"elevator stuck 0", -1, 1, ELEV, 0.0}, {"elevator stuck 10 deg", -1, 1, ELEV, 10 * d2r},
        {"elevator stuck -10 deg", -1, 1, ELEV, -10 * d2r},
        {"rudder stuck 0", -1, 1, RUD, 0.0}, {"rudder stuck 10 deg", -1, 1, RUD, 10 * d2r},
    };
    std::printf("plant %s, still air, level flight; o = trim with rotor margin, s = trim with a rotor >= 85%%, x = none\n",
                plant.c_str());
    std::printf("%-24s", "fault \\ V [m/s]");
    for (double V = vmin; V <= vmax + 1e-9; V += dv) { std::printf("%4.0f", V); }
    std::printf("\n");
    for (const Fault &f : faults) {
        std::printf("%-24s", f.name.c_str());
        std::string worst;
        for (double V = vmin; V <= vmax + 1e-9; V += dv) {
            const FaultTrim::Result t = trimAt(m, f, V, starts);
            char c = 'x';
            if (t.ok) {
                bool sat = false;
                VehicleModel mf = m;
                if (f.rotor >= 0) { mf.rotors[f.rotor].k *= f.keep; }
                for (int i = 0; i < 3; ++i) { sat = sat || (mf.rotors[i].k > 0.0 && t.z(i) >= 0.85 * mf.rotors[i].w_max); }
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
        if (!show.empty() && f.name.find(show) != std::string::npos) {
            std::printf("    %5s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s\n", "V", "w0", "w1", "w2", "chi0", "chi1",
                        "ail", "elev", "rud", "roll", "pitch", "slip");
            for (double V = vmin; V <= vmax + 1e-9; V += dv) {
                const FaultTrim::Result t = trimAt(m, f, V, starts);
                if (!t.ok) { continue; }
                const FaultTrim::VecN &z = t.z;
                const double d = 180.0 / M_PI;
                std::printf("    %5.0f %6.0f %6.0f %6.0f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f\n", V, z(0), z(1),
                            z(2), z(3) * d, z(4) * d, z(5) * d, z(6) * d, z(7) * d, z(8) * d, z(9) * d, z(10) * d);
            }
        }
    }
    return 0;
}
