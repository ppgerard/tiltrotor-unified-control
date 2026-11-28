// Their Fig. 6 (T-RO 2025): six static allocation cases, solved by the C++ controller's own allocation
// (TudController::allocateStatic), against the published solutions and the October Python port (alloc_check.py).
//   g++ -O2 -std=c++17 -Iinclude -I/usr/include/eigen3 test/qp_alloc_check.cpp -o qp_alloc_check
#include <cstdio>
#include "tiltrotor_unified_control/quadplane/qp_indi.h"
using namespace qp;
using VecZ = TudController::VecZ;
const double D = M_PI / 180.0;
VecZ U(double w, double b0, double b1, double g, double th, double ph, double w2 = -1) {
    VecZ z = VecZ::Zero();
    for (int i = 0; i < 4; ++i) { z(OM + i) = (i < 2 || w2 < 0) ? w : w2; z(EL + i) = (i < 2 ? b0 : b1) * D; z(AZ + i) = g * D; }
    z(kAct) = th * D; z(kAct + 1) = ph * D;
    return z;
}
int main(int argc, char **argv) {
    const bool fig = argc > 1;
    QpModel m;   // the paper's model, no plant extras
    TudController c;
    c.configure(m, TudGains(), 0.005);
    struct Case { int n; VecZ u0; double thd, phd; TudController::Vec6 dnu; double Va; VecZ uc; };
    using V6 = TudController::Vec6;
    Case cs[] = {
        {1, U(600, 0, 0, 0, 0, 0), 25, 25, V6::Zero(), 0, U(600, -25, -25, -25, 25, 25)},
        {2, U(600, 0, 0, 0, 0, 0), 25, 25, V6::Zero(), 10, U(150, -30, -56, 0, 3.3, 0)},
        {3, U(600, 0, 0, 0, 0, 0), 0, 0, (V6() << 0, 5, -5, 0, 0, 0).finished(), 0, U(1042, 0, 0, 31, 0, 0)},
        {4, U(600, 0, 0, 0, 0, 0), 0, 0, (V6() << 0, 5, -5, 0, 0, 0).finished(), 10, U(378, -87, -98, 0, 13.2, 30, 383)},
        {5, U(600, 0, 0, 0, 0, 0), 0, 0, (V6() << 0, 0, 0, 0, 10, 0).finished(), 0, U(737, 0, 0, 0, 0, 0, 408)},
        {6, U(600, -90, -90, 0, 0, 0), 0, 0, (V6() << 0, 0, 0, 0, 10, 0).finished(), 10, U(665, -51, -128, 0, 0, 0, 646)},
    };
    std::printf("settings: %s\n", fig ? "as their Fig. 6 evidently used" : "as published");
    for (const Case &k : cs) {
        const VecZ z = c.allocateStatic(k.u0, k.dnu, k.Va, k.thd * D, k.phd * D, fig);
        double dm = 0, da = 0;
        for (int i = 0; i < 4; ++i) { dm = std::max(dm, std::abs(z(OM + i) - k.uc(OM + i)) / k.uc(OM + i) * 100); }
        for (int i = EL; i < kAct + 2; ++i) { da = std::max(da, std::abs(z(i) - k.uc(i)) / D); }
        std::printf("case %d Va %2.0f  C++   [%4.0f %4.0f %4.0f %4.0f; b %4.0f %4.0f %4.0f %4.0f; g %3.0f %3.0f; th %5.1f ph %5.1f]\n", k.n, k.Va,
                    z(0), z(1), z(2), z(3), z(4) / D, z(5) / D, z(6) / D, z(7) / D, z(8) / D, z(9) / D, z(kAct) / D, z(kAct + 1) / D);
        std::printf("               paper [%4.0f %4.0f %4.0f %4.0f; b %4.0f %4.0f %4.0f %4.0f; g %3.0f %3.0f; th %5.1f ph %5.1f]  motors %.1f %%, angles %.1f deg\n",
                    k.uc(0), k.uc(1), k.uc(2), k.uc(3), k.uc(4) / D, k.uc(5) / D, k.uc(6) / D, k.uc(7) / D, k.uc(8) / D, k.uc(9) / D,
                    k.uc(kAct) / D, k.uc(kAct + 1) / D, dm, da);
    }
    return 0;
}
