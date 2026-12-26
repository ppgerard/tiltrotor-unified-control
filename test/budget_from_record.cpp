// Force-error budget of a flight recorded in Gazebo (tools/unified_record.py), for either controller.
//   g++ -O2 -std=c++17 -Wall -Wextra -Iinclude -I/usr/include/eigen3 test/budget_from_record.cpp -o budget_from_record
//   budget_from_record FILE.csv ours|baseline [lam_xy lam_z k1_xy k2_xy]      (scales on the translational law's gains)
//
// The four terms of test/unified_sim.cpp, from what was recorded: the controller's force model at its wind estimate, the
// commanded and modelled actuators, the planned and measured attitude. The actuators' true state, the measured
// acceleration and the baseline's force demand were not recorded, so
//   T1 (not allocated)       ours only: solution's force minus the recorded demand; the baseline's is left in T4;
//   T2 (attitude not there)  the baseline allocates for the planned attitude; ours at the measured one: zero;
//   T3 (actuators not there) with the controller's own model of them;
//   T4 (the rest)            a - a_cmd minus the others: a from the true velocity over +-50 ms, a_cmd from the law, run
//                            again on the recorded state predicted over its age as the controller does.
// Each term is replayed through the arm's own law; output, one line: rms of the terms [m/s^2] and of the position
// error each makes alone across and above the path [cm].
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "tiltrotor_unified_control/common/sta_reaching_law.h"
#include "tiltrotor_unified_control/vehicle_model.h"

using namespace unified;

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: budget_from_record FILE.csv ours|baseline [lam_xy lam_z k1_xy k2_xy]\n"); return 2; }
    const bool ours = std::string(argv[2]) == "ours";
    double sc[4] = {1, 1, 1, 1};
    for (int i = 0; i < 4 && i + 3 < argc; ++i) { sc[i] = std::atof(argv[i + 3]); }
    Vec3 lam(1.5 * sc[0], 1.5 * sc[0], 2.0 * sc[1]);
    px4_offboard::StaGains sg;
    sg.k1 = Vec3(0.30 * sc[2], 0.30 * sc[2], 0.40); sg.k2 = Vec3(0.12 * sc[3], 0.12 * sc[3], 0.20); sg.beta = Vec3(1.05, 1.05, 0.0);
    const Vec3 wlim(3.0, 3.0, 3.0);
    const double a_max = 6.0;

    std::ifstream f(argv[1]);
    std::string line;
    if (!std::getline(f, line)) { std::fprintf(stderr, "empty file\n"); return 1; }
    std::map<std::string, size_t> H;
    { std::stringstream ss(line); std::string c; size_t i = 0; while (std::getline(ss, c, ',')) { while (!c.empty() && (c.back() == '\r')) { c.pop_back(); } H[c] = i++; } }
    for (const char *k : {"t", "px", "vx", "pxr", "vxr", "arx", "cmd_w0", "x_w0", "Frx", "wex", "grounded", "sat", "roll_d", "pitch_d", "aroll", "apitch", "ayaw", "gvx", "odo_ts", "ref_t", "tgx_raw", "Fdx", "segment"}) {
        if (!H.count(k)) { std::fprintf(stderr, "missing column %s\n", k); return 1; }
    }
    std::vector<std::vector<double>> D;
    while (std::getline(f, line)) {
        std::stringstream ss(line); std::string c; std::vector<double> r;
        while (std::getline(ss, c, ',')) { r.push_back(c.empty() ? NAN : std::atof(c.c_str())); }
        if (r.size() >= H.size()) { D.push_back(r); }
    }
    auto v3 = [&](const std::vector<double> &r, const char *k) { const size_t i = H[k]; return Vec3(r[i], r[i + 1], r[i + 2]); };
    auto act = [&](const std::vector<double> &r, const char *k) { Act a; const size_t i = H[k]; for (int j = 0; j < kNumAct; ++j) { a(j) = r[i + j]; } return a; };
    auto rot = [](double r, double p, double y) {
        return Mat3((Eigen::AngleAxisd(y, Vec3::UnitZ()) * Eigen::AngleAxisd(p, Vec3::UnitY()) * Eigen::AngleAxisd(r, Vec3::UnitX())).toRotationMatrix());
    };
    const VehicleModel m = makeT2Model();
    const double closure = 1.0 - std::exp(-0.01 / 0.04);

    enum { K = 7 };   // T1, T2, T3, T4, T1+T2, sum of the five, T5
    Vec3 e[K], ev[K], w[K];
    double da2 = 0.0; long nda = 0;
    double t2[K] = {0}, p2[K] = {0}, act2 = 0.0, d2 = 0.0;
    for (int k = 0; k < K; ++k) { e[k].setZero(); ev[k].setZero(); w[k].setZero(); }
    Vec3 w_sta = Vec3::Zero(), w_true = Vec3::Zero(), pr_prev = Vec3::Zero(), vr_prev = Vec3::Zero(), ar_prev = Vec3::Zero();
    long n = 0;
    double t_prev = NAN;
    bool started = false;
    for (size_t i = 6; i + 6 < D.size(); ++i) {
        const auto &r = D[i];
        const double t = r[H["t"]], ref_t = r[H["ref_t"]];
        if (r[H["grounded"]] > 0.5 || !std::isfinite(ref_t) || !std::isfinite(r[H["aroll"]]) || !std::isfinite(r[H["gvx"]])) { if (!started) { w_sta.setZero(); w_true.setZero(); } continue; }
        // the clock is the stamp of the state: position and velocity agree on it to 0.01 cm per step, against 4 cm on the recorder's own clock
        const double ts = r[H["odo_ts"]];
        if (!std::isfinite(ts) || (std::isfinite(t_prev) && ts <= t_prev)) { continue; }
        const double dt = std::isfinite(t_prev) ? std::min(ts - t_prev, 0.05) : 0.01;
        t_prev = ts;
        // the state the controller used, predicted over its age (its accelerometer term left out: 0.5 a d^2 < 1 cm)
        double age = t - r[H["odo_ts"]];
        if (!(std::isfinite(age) && age > 0.0 && age < 0.2)) { age = 0.02; }
        const auto &ra = D[i - 5], &rb = D[i + 5];
        const Vec3 a_true = (v3(rb, "gvx") - v3(ra, "gvx")) / std::max(rb[H["odo_ts"]] - ra[H["odo_ts"]], 1e-3);
        const Vec3 v = v3(r, "vx") + a_true * age, p = v3(r, "px") + v3(r, "vx") * age;
        const Vec3 pr = v3(r, "pxr"), vr = v3(r, "vxr"), ar = v3(r, "arx");
        const Vec3 e_p = p - pr, e_v = v - vr, s = e_v + lam.cwiseProduct(e_p);
        const Vec3 u = px4_offboard::staReachingStep(s, w_sta, sg, wlim, ours && r[H["sat"]] > 0.5, dt);
        Vec3 a_cmd = ar - lam.cwiseProduct(e_v) + u;
        for (int j = 0; j < 3; ++j) { a_cmd(j) = std::clamp(a_cmd(j), -a_max, a_max); }
        if (ours) {   // recorded: m (a_cmd + g) = F_req + F_d. The baseline's is not, and is computed again above; both are compared on ours
            const Vec3 rec = (v3(r, "Frx") + v3(r, "Fdx")) / m.mass - m.gravity * Vec3::UnitZ();
            if (r[H["segment"]] >= 4) { da2 += (rec - a_cmd).squaredNorm(); ++nda; }
            a_cmd = rec;
        }
        if (!(r[H["segment"]] >= 4)) { w_true = w_sta; continue; }   // the paper's metric starts after the takeoff

        const Mat3 R = rot(r[H["aroll"]], r[H["apitch"]], r[H["ayaw"]]);
        const Vec3 va = v3(r, "vx") - v3(r, "wex");
        auto Fm = [&](const Act &x, const Mat3 &Rx) { return Vec3(Rx * totalWrench(m, x, Rx.transpose() * va, Vec3::Zero()).F); };
        Vec3 T[K];
        if (ours) {
            const Act x1 = act(r, "x_w0"), x0 = act(D[i - 1], "x_w0");   // after and before this cycle's step
            const Act us = x0 + (x1 - x0) / closure;
            const Vec3 f2 = Fm(us, R), f3 = Fm(x0, R);
            T[0] = (f2 - v3(r, "Frx")) / m.mass; T[1].setZero(); T[2] = (f3 - f2) / m.mass;
        } else {
            const Act us = act(r, "cmd_w0"), x = act(r, "x_w0");
            const Mat3 Rs = rot(r[H["roll_d"]], r[H["pitch_d"]], r[H["ayaw"]]);
            const Vec3 f1 = Fm(us, Rs), f2 = Fm(us, R), f3 = Fm(x, R);
            T[0].setZero(); T[1] = (f2 - f1) / m.mass; T[2] = (f3 - f2) / m.mass;
        }
        // T5, state not known: the demand minus the same law on the true state (the scorer's: truth horizontally, the estimate's height, brought to now)
        const double kx = 0.9970678852281013, ky = 1.0001468437355776;   // unified_mc_score.py: PX4's local frame against Gazebo's
        const Vec3 gp = v3(r, "tgx_raw"), gv = v3(r, "gvx");
        const Vec3 pt(kx * gp.x(), ky * gp.y(), v3(r, "px").z());
        const Vec3 prs = pr - vr * age + 0.5 * ar * age * age, vrs = vr - ar * age;
        const Vec3 et = pt - prs, evt = gv - vrs;
        const Vec3 a_law = ar - lam.cwiseProduct(evt) + px4_offboard::staReachingStep(Vec3(evt + lam.cwiseProduct(et)), w_true, sg, wlim, false, dt);
        T[4] = T[0] + T[1];
        T[3] = a_true - a_cmd - T[4] - T[2];
        T[6] = a_cmd - a_law;
        T[5] = a_true - a_law;
        bool ok = true;
        for (int k = 0; k < K; ++k) { ok = ok && T[k].allFinite(); }
        if (!ok) { continue; }
        if (!started) { e[5] = et; ev[5] = evt; w[5] = w_true; }   // the sum starts from the flight's own error
        else {   // the reference as received is not the integral of its own velocity and acceleration (jitter of its arrival): its steps enter the error
            e[5] -= prs - pr_prev - 0.5 * (vrs + vr_prev) * dt;
            ev[5] -= vrs - vr_prev - 0.5 * (ar + ar_prev) * dt;
        }
        pr_prev = prs; vr_prev = vrs; ar_prev = ar;
        started = true;
        const Vec3 vh(vr.x(), vr.y(), 0.0);
        const double sp = vh.norm();
        auto perp2 = [&](const Vec3 &a) {
            if (sp < 0.5) { return a.squaredNorm(); }
            const Vec3 d = vh / sp;
            const double c = a.y() * d.x() - a.x() * d.y();
            return c * c + a.z() * a.z();
        };
        for (int k = 0; k < K; ++k) {
            for (int sub = 0; sub < 10; ++sub) {
                const double h = dt / 10;
                const Vec3 sk = ev[k] + lam.cwiseProduct(e[k]);
                const Vec3 a = px4_offboard::staReachingStep(sk, w[k], sg, wlim, false, h) - lam.cwiseProduct(ev[k]) + T[k];
                ev[k] += a * h; e[k] += ev[k] * h;
            }
            t2[k] += T[k].squaredNorm(); p2[k] += perp2(e[k]);
        }
        act2 += perp2(et); d2 += perp2(Vec3(et - e[5]));
        ++n;
    }
    if (n < 1000) { std::fprintf(stderr, "only %ld usable cycles in %s\n", n, argv[1]); return 1; }
    std::printf("n %ld acc", n);
    for (int k = 0; k < K; ++k) { std::printf(" %.4f", std::sqrt(t2[k] / n)); }
    std::printf(" path");
    for (int k = 0; k < K; ++k) { std::printf(" %.3f", 100 * std::sqrt(p2[k] / n)); }
    std::printf(" actual %.3f diff %.3f demand %.3f\n", 100 * std::sqrt(act2 / n), 100 * std::sqrt(d2 / n), nda ? std::sqrt(da2 / nda) : 0.0);
    return 0;
}
