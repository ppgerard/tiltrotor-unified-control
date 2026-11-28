// Their Fig. 7 (Mancinelli, Voss & Smeur, SciTech 2025) for each lost motor: the stage-1 cost of their cascaded FTC
// allocation at a fixed attitude, hover, their FTC aircraft. Usage: qp_fig7 <motor 1-4> [out.csv]
// Prints the global minimum, the minimum in each roll half (full grid and inside their Table 1 limits).
#include <cstdio>
#include <string>
#include "tiltrotor_unified_control/quadplane/qp_indi.h"
using namespace qp;
int main(int argc, char **argv) {
    const int motor = argc > 1 ? std::stoi(argv[1]) : 3;
    std::FILE *fo = argc > 2 ? std::fopen(argv[2], "w") : nullptr;
    const double D = M_PI / 180.0;
    QpModel m;   // their paper's model with their FTC aircraft's data (as qp_sim ftc=1)
    m.kM0 *= 1.106465e-5 / m.kT0; m.kT0 = 1.106465e-5; m.mass = 2.5;
    for (int i = 0; i < kRot; ++i) { m.lo(OM+i)=120; m.hi(OM+i)=1000; m.lo(EL+i)=-130*D; m.hi(EL+i)=20*D; m.lo(AZ+i)=-95*D; m.hi(AZ+i)=95*D; }
    TudGains g; g.ftc = true;
    TudController c; c.configure(m, g, 0.005);
    struct Best { double J = 1e300, th = 0, ph = 0; } all, pos, neg, posL, negL;
    if (fo) { std::fprintf(fo, "theta,phi,log10J\n"); }
    for (int th = -30; th <= 90; th += 3) for (int ph = -90; ph <= 90; ph += 3) {
        const double J = c.ftcStage1CostAt(motor - 1, th * D, ph * D);
        if (fo) { std::fprintf(fo, "%d,%d,%.5f\n", th, ph, std::log10(J)); }
        auto upd = [&](Best &b) { if (J < b.J) { b.J = J; b.th = th; b.ph = ph; } };
        upd(all); if (ph >= 0) upd(pos); if (ph <= 0) upd(neg);
        const bool lim = th >= -15 && th <= 45 && ph >= -65 && ph <= 65;
        if (lim && ph >= 0) { upd(posL); }
        if (lim && ph <= 0) { upd(negL); }
    }
    if (fo) { std::fclose(fo); }
    std::printf("motor %d lost: global min theta %3.0f phi %4.0f (log10 J %.2f) | roll>=0: %3.0f/%4.0f (%.2f) | roll<=0: %3.0f/%4.0f (%.2f)"
                " | inside Table 1: roll>=0 %3.0f/%3.0f (%.2f), roll<=0 %3.0f/%4.0f (%.2f)\n", motor, all.th, all.ph, std::log10(all.J),
                pos.th, pos.ph, std::log10(pos.J), neg.th, neg.ph, std::log10(neg.J), posL.th, posL.ph, std::log10(posL.J),
                negL.th, negL.ph, std::log10(negL.J));
}
