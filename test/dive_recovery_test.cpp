// The dive recovery's own parts (reference_governor.h, config_solver.h): the exit heading against a search, the
// phases on a point mass, and nothing at all when the switch is off or the airspeed can be trimmed.
#include <cmath>
#include <cstdio>
#include <random>

#include "tiltrotor_unified_control/config_solver.h"
#include "tiltrotor_unified_control/reference_governor.h"

using namespace unified;
namespace {
int failures = 0;
void check(bool ok, const char *what) { std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what); if (!ok) { ++failures; } }

void exitHeading() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    double worst = 0.0;
    for (int n = 0; n < 500; ++n) {
        const Mat3 R = ConfigSolver::rot(Vec3(M_PI * U(rng), 1.4 * U(rng), M_PI * U(rng)));
        const double pitch = 0.6 + 0.6 * U(rng), k = (n % 2) ? 3.0 : 0.0;
        const Vec3 v(12.0 * U(rng), 12.0 * U(rng), -12.0 + 6.0 * U(rng));
        const Vec3 u = v / v.norm();
        auto J = [&](double psi) {
            return (ConfigSolver::rot(Vec3(0.0, pitch, psi)).transpose() * R).trace() + k * (u.x() * std::cos(psi) + u.y() * std::sin(psi));
        };
        double best = -1e9;
        for (int i = 0; i < 3600; ++i) { best = std::max(best, J(i * M_PI / 1800.0)); }
        worst = std::max(worst, best - J(ConfigSolver::exitHeading(R, pitch, v, k)));
    }
    check(worst < 1e-9, "exit heading: never below a search over 3600 headings (500 random attitudes)");
    const Mat3 L = ConfigSolver::rot(Vec3(0.0, 0.7, 1.1));
    check(std::abs(ConfigSolver::exitHeading(L, 0.7, Vec3(0, 0, -5), 3.0) - 1.1) < 1e-9, "exit heading: an aircraft already there does not turn");
}

RefPoint run(ReferenceGovernor &G, const EnvelopeTrajectory &T, const Vec3 &p, const Vec3 &v, double t) {
    G.setAirspeedBand(13.0, 18.0); G.setAirspeed(v.norm()); G.setVehicleVelocity(v);
    return G.step(T, t, 0.01, p, Vec3::Zero());
}

void phases() {
    const EnvelopeTrajectory T = EnvelopeTrajectory::scenario("hover", Vec3::Zero(), 40.0, 1.5, 0.3);
    GovernorConfig off; off.enable = true;
    GovernorConfig on = off; on.dive = true;
    ReferenceGovernor A, B, F;
    A.configure(off); B.configure(on); F.configure(on);
    const Vec3 p(0, 0, 40);
    check(std::isnan(run(A, T, p, Vec3(0.1, 0, -2), 30.0).pitch), "switch off: no attitude imposed");
    check(std::isnan(run(F, T, p, Vec3(12.0, 0, 0), 30.0).pitch) && F.divePhase() == 0, "above the lowest trimmable airspeed: no dive");
    // the aircraft as a point mass that follows the acceleration asked for
    Vec3 q = p, v(0.1, 0, -2);
    double t = 30.0, pitch_max = 0.0; int seen = 0; RefPoint r; bool anchored = true;
    for (; t < 40.0 && B.divePhase() != 3; t += 0.01) {
        r = run(B, T, q, v, t); seen |= 1 << B.divePhase();
        if (B.divePhase() == 3) { break; }
        anchored = anchored && (r.p - q).norm() < 1e-12 && (r.v - v).norm() < 1e-12;
        pitch_max = std::max(pitch_max, r.pitch);
        v += 0.01 * r.a; q += 0.01 * v;
    }
    check(B.divePhase() == 3 && (seen & 2) && (seen & 4), "dive, then pull-out, then done");
    check(anchored, "the reference stays on the aircraft");
    check(pitch_max > 0.9 && pitch_max < 1.1, "nose down by the dive's pitch, no more");
    check(std::isnan(r.pitch) && B.protecting(), "then the attitude is free and the envelope protection holds the reference");
    check(p.z() - q.z() > 5.0 && p.z() - q.z() < 40.0, "height lost by the point mass between 5 and 40 m");
    const double h = std::atan2(r.v.y(), r.v.x()), track = std::atan2(v.y(), v.x());
    check(std::abs(std::remainder(h - track, 2 * M_PI)) < 1e-6, "it goes on along the track it came out on");
    GovernorConfig high = on; high.dive_height_factor = 1.5;
    ReferenceGovernor C, D, E;
    C.configure(high); D.configure(high); E.configure(high);
    D.setHeightAboveGround(15.0); E.setHeightAboveGround(25.0);
    const Vec3 slow(0.1, 0, -2);
    run(C, T, p, slow, 30.0); run(D, T, p, slow, 30.0); run(E, T, p, slow, 30.0);
    check(C.divePhase() == 0 && D.divePhase() == 0 && E.divePhase() == 1, "minimum height: no dive below it or when the height is unknown");
}
}  // namespace

int main() { exitHeading(); phases(); std::printf("%d failure(s)\n", failures); return failures != 0; }
