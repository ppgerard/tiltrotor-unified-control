// The conversion corridor of the SECOND AIRFRAME (QP_RULE.txt Q4), as unified_corridor.cpp does for the T2: at each
// airspeed in level flight, the largest deceleration for which some pitch inside the AoA protection range leaves the
// rotors a force they can make (thrust <= 0.9 of the bound, elevation in [-120, +25] deg). Paper model, still air.
//   g++ -O2 -std=c++17 -Iinclude -I/usr/include/eigen3 test/qp_corridor.cpp -o qp_corridor
#include <cstdio>
#include "tiltrotor_unified_control/quadplane/qp_model.h"
using namespace qp;
int main(int argc, char **argv) {
    QpModel m;
    m.aero.model_clip = 25.0 * M_PI / 180.0;
    const double back = (argc > 1) ? std::atof(argv[1]) * M_PI / 180.0 : m.hi(EL);   // backward tilt limit
    std::printf("backward elevation limit %.0f deg\n  V [m/s]  max decel [m/s^2]  at pitch [deg]\n", back * 180 / M_PI);
    for (double V = 2.0; V <= 16.01; V += 1.0) {
        const double Tmax = 0.9 * kRot * m.kT0 * kFactor(m, V) * m.hi(OM) * m.hi(OM);
        double best = 0.0, best_th = 0.0;
        const double th_lo = V > 6.0 ? 2.0 : -20.0, th_hi = 15.0;
        for (double th_d = th_lo; th_d <= th_hi; th_d += 0.25) {
            const double th = th_d * M_PI / 180.0;
            const Mat3 R = Eigen::AngleAxisd(th, Vec3::UnitY()).toRotationMatrix();
            const Vec3 vb = R.transpose() * Vec3(V, 0, 0);
            const Act u = Act::Zero();
            const Vec3 Fa = aeroWrench(m, u, vb, Vec3::Zero()).F;
            for (double a = 0.0; a <= 12.0; a += 0.02) {
                const Vec3 Freq = m.mass * (Vec3(-a, 0, 0) - m.gravity * Vec3::UnitZ());
                const Vec3 Fp = R.transpose() * Freq - Fa;
                const double up = -Fp.z(), chi = std::atan2(Fp.x(), up);
                const bool ok = Fp.norm() <= Tmax && chi >= -back && chi <= -m.lo(EL);
                if (!ok) { break; }
                if (a > best) { best = a; best_th = th_d; }
            }
        }
        std::printf("  %5.0f    %6.2f            %5.1f\n", V, best, best_th);
    }
    return 0;
}
