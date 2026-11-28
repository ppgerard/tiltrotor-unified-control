// Offline simulator of the SECOND AIRFRAME (the TU Delft dual-axis tilting-rotor quad-plane, qp_model.h) for the
// comparison of their controller (qp_indi.h) and ours (qp_unified.h) on their aircraft.
//
//   qp_sim <scenario> [key=value ...]
//     ctrl=tud|tud_sta|ours   wind=speed,dir_deg (FROM which it blows, NED)   turb=sigma   seed=n   plant=n (0 nominal)
//     ascale=1 (actuators slower)   csv=file   (and controller gains, see below)
// Scenarios (heading north at start, hover at 20 m): hover, slow_square, slow_circle, transition11,
// cruise_turns11, intermediate, tud_maneuver (their T-RO flight: 15 m/s, climb, 4 m/s^2 turn, back to hover).
//
// Plant: qp_model.h with the PLANT ONLY terms on (damping, sideslip, stall, gyroscopic, axial inflow) and, for
// plant > 0, parameters drawn around nominal. Both controllers fly the paper's model. Build:
//   g++ -O2 -std=c++17 -Iinclude -I/usr/include/eigen3 test/qp_sim.cpp -o qp_sim

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "tiltrotor_unified_control/quadplane/qp_indi.h"
#include "tiltrotor_unified_control/quadplane/qp_unified.h"
#include "tiltrotor_unified_control/trajectory.h"

using namespace qp;

struct Opt {
    std::string scenario = "hover", ctrl = "tud", csv;
    double wind_speed = 0.0, wind_dir = 0.0, turb = 0.0, ascale = 1.0;
    unsigned seed = 1, plant = 0;
    bool nofail = false;   // run to the end whatever the path error (speed-reference flights)
    // ftc=1: THEIR fault-tolerance experiment (SciTech 2025): their aircraft's data from that paper (K_T 1.106465e-5,
    // motors 120..1000 rad/s, 2.5 kg, Table 1 tilt ranges), their cascaded FT controller (ctrl=tud_pub), motor
    // `fmotor` (0-based) lost at `ftime` and the controller told at once (their pilot switch)
    int ftc = 0, fmotor = 2, ftell = 1;   // ftell 0: the controller is never told
    double ftime = 10.0;
    std::map<std::string, double> kv;   // controller overrides
};

QpModel nominalPlant() {
    QpModel m;
    Aero &a = m.aero;   // PLANT ONLY: a swept flying wing's typical derivatives (stated in the paper)
    a.CYb = -0.10; a.Clb = -0.05; a.Clp = -0.45; a.Clr = 0.10; a.Cnb = 0.01; a.Cnp = -0.02; a.Cnr = -0.02; a.Cmq = -1.0;
    a.alpha_stall = 18.0 * M_PI / 180.0;   // their AoA protection stops at 15 deg ("preventing wing stall")
    m.axial_inflow = true;
    m.Jp = 5e-5;
    return m;
}

int g_pmatch = 0;   // 1: the plant IS the paper's model (no plant-only terms); 2.. one extra at a time (diagnostics)
QpModel perturbedPlant(unsigned seed, double *ascale) {
    QpModel m = nominalPlant();
    if (g_pmatch == 1) { m = QpModel(); }
    if (g_pmatch >= 2) {   // the paper's model plus ONE plant-only term
        QpModel b;
        if (g_pmatch == 2) { b.aero.alpha_stall = m.aero.alpha_stall; }
        if (g_pmatch == 3) { b.axial_inflow = true; }
        if (g_pmatch == 4) { b.Jp = m.Jp; }
        if (g_pmatch == 5) { b.aero.CYb = m.aero.CYb; b.aero.Clb = m.aero.Clb; b.aero.Cnb = m.aero.Cnb; }
        if (g_pmatch == 6) { b.aero.Clp = m.aero.Clp; b.aero.Clr = m.aero.Clr; b.aero.Cnp = m.aero.Cnp; b.aero.Cnr = m.aero.Cnr; b.aero.Cmq = m.aero.Cmq; }
        m = b;
    }
    if (seed == 0) { return m; }
    std::mt19937 r(seed * 7919u + 13u);
    auto U = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(r); };
    m.mass *= U(0.92, 1.08);
    m.inertia *= U(0.8, 1.25);
    m.kT0 *= U(0.85, 1.15);
    m.kM0 *= U(0.8, 1.2);
    m.aero.CLa *= U(0.85, 1.15);
    m.aero.CD0 *= U(0.8, 1.2);
    m.aero.Cm0 += U(-0.03, 0.03);
    m.aero.Cma += U(-0.10, 0.05);
    for (double *c : {&m.aero.Clp, &m.aero.Cmq, &m.aero.Cnr, &m.aero.Clb, &m.aero.CYb}) { *c *= U(0.5, 2.0); }
    m.aero.alpha_stall += U(-3.0, 2.0) * M_PI / 180.0;
    const double cgx = U(-0.01, 0.01);
    for (auto &p : m.pos) { p.x() -= cgx; }
    *ascale *= U(0.8, 1.6);
    return m;
}

unified::EnvelopeTrajectory scenarioTraj(const std::string &n) {
    using unified::EnvelopeTrajectory;
    EnvelopeTrajectory t(Eigen::Vector3d::Zero(), 0.0);
    if (n == "hover") { t.hold(40.0); }
    else if (n == "slow_square" || n == "slow_circle") { return EnvelopeTrajectory::scenario(n, Eigen::Vector3d::Zero()); }
    else if (n == "intermediate") {
        t.hold(5.0).seg(6.0, 5.0).seg(15.0, 5.0).seg(5.0, 8.0).seg(15.0, 8.0).seg(8.0, 4.0).seg(5.0, 0.0).hold(5.0);
    } else if (n == "transition10") {   // 10 m/s: with their CD0 0.38 a 4 m/s headwind is ~14 m/s airspeed, inside the thrust
        t.hold(5.0).seg(10.0, 10.0).seg(15.0, 10.0).seg(16.0, 0.0).hold(8.0);
    } else if (n == "cruise_turns10") {
        t.hold(3.0).seg(10.0, 10.0).seg(5.0, 10.0).seg(4.0, 10.0, 0.3).seg(16.0, 10.0, 0.3).seg(4.0, 10.0, 0.0)
         .seg(5.0, 10.0, 0.0, 2.0).seg(4.0, 10.0, 0.0, 0.0).seg(5.0, 10.0, 0.0, -2.0).seg(4.0, 10.0).seg(16.0, 0.0).hold(5.0);
    } else if (n == "tud_maneuver") {   // their T-RO flight (15 m/s, climb, a 4 m/s^2 right turn, back to hover) scaled to
        // what their published model can fly: at 15 m/s CD0 0.38 leaves ~3 N of thrust margin and a climb at 14 m/s
        // saturates it, so 12 m/s and a 3 m/s climb (their plots: z ref -3 m/s)
        const double w = 4.0 / 12.0;    // right turn = clockwise seen from above = negative ENU yaw rate
        t.hold(3.0).seg(12.0, 12.0).seg(4.0, 12.0).seg(2.0, 12.0, 0.0, 3.0).seg(5.0, 12.0, 0.0, 3.0)
         .seg(2.0, 12.0, 0.0, 0.0).seg(3.0, 12.0, -w).seg(9.0, 12.0, -w).seg(3.0, 12.0, 0.0).seg(5.0, 12.0)
         .seg(18.0, 0.0).hold(5.0);
    } else if (n == "tud_flight15") {   // their T-RO flight as flown (Figs. 8-14): 15 m/s, climb 3 m/s for 5 s, a 4 m/s^2
        const double w = 4.0 / 15.0;      // right turn, level, back to hover (speed references: ctrl=tud_pub t_pos=0 t_aff=0)
        t.hold(3.0).seg(12.0, 15.0).seg(4.0, 15.0).seg(2.0, 15.0, 0.0, 3.0).seg(5.0, 15.0, 0.0, 3.0)
         .seg(2.0, 15.0, 0.0, 0.0).seg(3.0, 15.0, -w).seg(9.0, 15.0, -w).seg(3.0, 15.0, 0.0).seg(5.0, 15.0)
         .seg(20.0, 0.0).hold(5.0);
    } else { t.hold(10.0); }
    t.build();
    return t;
}

// ENU reference -> NED (x north, y east, z down; heading from north, clockwise).
struct RefN { Vec3 p, v, a; double psi = 0.0, psid = 0.0; double speed = 0.0; };
RefN refAt(const unified::EnvelopeTrajectory &t, double time, const Vec3 &start) {
    auto conv = [](const Eigen::Vector3d &e) { return Vec3(e.y(), e.x(), -e.z()); };
    const unified::RefPoint r = t.at(time), r2 = t.at(time + 0.01);
    RefN o;
    o.p = start + conv(r.p); o.v = conv(r.v); o.a = conv(r.a);
    o.psi = M_PI / 2 - r.psi;
    double d = (M_PI / 2 - r2.psi) - o.psi;
    while (d > M_PI) { d -= 2 * M_PI; }
    while (d < -M_PI) { d += 2 * M_PI; }
    o.psid = d / 0.01;
    o.speed = r.speed;
    return o;
}

int main(int argc, char **argv) {
    Opt o;
    if (argc > 1) { o.scenario = argv[1]; }
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        const auto e = a.find('=');
        if (e == std::string::npos) { continue; }
        const std::string k = a.substr(0, e), v = a.substr(e + 1);
        if (k == "ctrl") { o.ctrl = v; }
        else if (k == "csv") { o.csv = v; }
        else if (k == "wind") { o.wind_speed = std::stod(v); o.wind_dir = std::stod(v.substr(v.find(',') + 1)); }
        else if (k == "turb") { o.turb = std::stod(v); }
        else if (k == "seed") { o.seed = std::stoul(v); }
        else if (k == "plant") { o.plant = std::stoul(v); }
        else if (k == "ascale") { o.ascale = std::stod(v); }
        else if (k == "pmatch") { g_pmatch = std::stoi(v); }
        else if (k == "nofail") { o.nofail = std::stoi(v) != 0; }
        else if (k == "ftc") { o.ftc = std::stoi(v); }
        else if (k == "fmotor") { o.fmotor = std::stoi(v); }
        else if (k == "ftime") { o.ftime = std::stod(v); }
        else if (k == "ftell") { o.ftell = std::stoi(v); }
        else { o.kv[k] = std::stod(v); }
    }
    auto K = [&](const char *k, double d) { auto it = o.kv.find(k); return it == o.kv.end() ? d : it->second; };

    const double dt_p = 0.001, dt_c = 0.005;
    double ascale = o.ascale;
    QpModel plant = perturbedPlant(o.plant, &ascale);
    QpModel model;   // the paper's model, for both controllers
    if (o.ftc) {
        const double D = M_PI / 180.0;
        for (QpModel *mm : {&plant, &model}) {
            mm->kM0 *= 1.106465e-5 / mm->kT0; mm->kT0 = 1.106465e-5; mm->mass = 2.5;
            for (int i = 0; i < kRot; ++i) {
                mm->lo(OM + i) = 120.0; mm->hi(OM + i) = 1000.0;
                mm->lo(EL + i) = -130.0 * D; mm->hi(EL + i) = 20.0 * D;
                mm->lo(AZ + i) = -95.0 * D; mm->hi(AZ + i) = 95.0 * D;
            }
        }
    }
    QpActuators act;
    act.configure(plant, dt_p, ascale);
    const double w_hover = std::sqrt(model.mass * model.gravity / 4.0 / model.kT0);
    Act u0 = Act::Zero();
    u0.head<kRot>().setConstant(w_hover);
    act.reset(u0);

    // controllers
    TudController tud;
    UnifiedQp ours;
    const bool use_ours = o.ctrl == "ours";
    if (!use_ours) {
        TudGains g;
        g.outer_sta = o.ctrl != "tud_pub";   // tud / tud_sta: their inner loop with OUR translational law
        g.k_att = K("t_att", g.k_att); g.k_pq = K("t_pq", g.k_pq); g.k_r = K("t_r", g.k_r);
        g.k_pos = K("t_pos", g.k_pos); g.a_ff = K("t_aff", 1.0) > 0.5; g.filt_wn = K("t_wn", g.filt_wn);
        g.iterations = static_cast<int>(K("t_it", g.iterations));
        g.gamma_u *= K("t_gam", 1.0);
        g.w_nu.tail<3>() *= K("t_wang", 1.0);
        g.k_beta = K("t_kbeta", g.k_beta);
        g.sta_lambda *= K("t_lam", 1.0); g.sta_k1 *= K("t_k1", 1.0); g.sta_k2 *= K("t_k2", 1.0);
        g.ftc = o.ftc != 0;
        tud.configure(model, g, dt_c);
        tud.reset(u0);
    } else {
        UnifiedQpGains g;
        for (auto &kv : o.kv) { g.set(kv.first, kv.second); }
        ours.configure(model, g, dt_c);
        ours.reset(u0);
    }

    // state
    Vec3 p(0, 0, -20), v = Vec3::Zero(), om = Vec3::Zero();
    const Vec3 start = p;
    const auto traj = scenarioTraj(o.scenario);
    Eigen::Quaterniond q(Eigen::AngleAxisd(refAt(traj, 0.0, p).psi, Vec3::UnitZ()));
    // the reference path, sampled, for the path error (distance to the path, matched forward in arc length and
    // within -60/+2 s of the reference's own time: a controller that runs late is not scored as off the path)
    std::vector<Vec3> path; std::vector<double> path_s;
    for (double tt = 0.0; tt <= traj.duration(); tt += 0.05) {
        const Vec3 pp = refAt(traj, tt, p).p;
        path_s.push_back(path.empty() ? 0.0 : path_s.back() + (pp - path.back()).norm());
        path.push_back(pp);
    }
    size_t jm = 0;
    double spath = 0.0, maxpath = 0.0, delay_max = 0.0;
    int npath = 0;
    const double T = traj.duration() + 2.0;
    // wind (blowing FROM wind_dir, NED) and turbulence
    const double wd = o.wind_dir * M_PI / 180.0;
    const Vec3 w_mean = -o.wind_speed * Vec3(std::cos(wd), std::sin(wd), 0.0);
    Vec3 turb = Vec3::Zero();
    const Vec3 turb_sig(o.turb, o.turb, 0.7 * o.turb), turb_L(60, 60, 15);
    std::mt19937 rng(o.seed * 104729u + 7u);
    std::normal_distribution<double> N(0.0, 1.0);
    auto windAt = [&]() {
        Vec3 u(1, 0, 0);
        if (w_mean.head<2>().norm() > 0.5) { u = Vec3(w_mean.x(), w_mean.y(), 0).normalized(); }
        const Vec3 vv(-u.y(), u.x(), 0.0);
        return Vec3(w_mean + turb.x() * u + turb.y() * vv + turb.z() * Vec3::UnitZ());
    };
    // measurement delay (state) and noise
    const int nd = 10;   // 10 ms
    std::vector<Vec3> hp(nd + 1, p), hv(nd + 1, v);
    Vec3 wdot_meas = Vec3::Zero(), f_b = Vec3(0, 0, -9.81);
    Vec3 gyro_meas = om, gyro_prev = om, wdot_f = Vec3::Zero(), wdot_f2 = Vec3::Zero();
    const double a30 = 1.0 - std::exp(-dt_p * 2 * M_PI * 30.0);
    Act cmd = u0;
    double se = 0.0, maxe = 0.0, aoa_max = 0.0, roll_max = 0.0, energy = 0.0, tv_rot = 0.0, tv_tilt = 0.0, t_act = 0.0;
    Act x_prev_act = act.x;
    int n = 0;
    bool failed = false;
    double af_xy = 0.0, af_dz = 0.0, af_roll = 0.0, af_pitch = 0.0, af_path = 0.0, fail_t = -1.0, cyc_max = 0.0, cyc_sum = 0.0;
    long cyc_n = 0;
    std::FILE *fcsv = o.csv.empty() ? nullptr : std::fopen(o.csv.c_str(), "w");
    if (fcsv) { std::fprintf(fcsv, "t,x,y,z,xr,yr,zr,vx,vy,vz,roll,pitch,yaw,Va,alpha,w1,w2,w3,w4,b1,b2,b3,b4,g1,g2,g3,g4,da,phic,thc\n"); }
    const int steps = static_cast<int>(T / dt_p), every = static_cast<int>(std::lround(dt_c / dt_p));
    for (int k = 0; k < steps && !failed; ++k) {
        const double t = k * dt_p;
        const Mat3 R = q.toRotationMatrix();
        if (k % every == 0) {   // controller
            const RefN r = refAt(traj, t, start);
            // the T2 simulator's sensor model (unified_sim.cpp): position 1 cm, velocity 2 cm/s, attitude 0.003 rad,
            // gyro 0.003 rad/s at 1 kHz, PX4's angular acceleration (gyro differentiated, 2 x 30 Hz), accel 0.3 m/s^2
            const Vec3 pm = hp.front() + 0.01 * Vec3(N(rng), N(rng), N(rng));
            const Vec3 vm = hv.front() + 0.02 * Vec3(N(rng), N(rng), N(rng));
            const Vec3 ea = 0.003 * Vec3(N(rng), N(rng), N(rng));
            const Mat3 Rm = R * (Eigen::AngleAxisd(ea.norm(), ea.norm() > 0 ? Vec3(ea.normalized()) : Vec3::UnitX())).toRotationMatrix();
            const Vec3 omm = gyro_meas;
            wdot_meas = wdot_f2;
            const Vec3 fbm = f_b + 0.3 * Vec3(N(rng), N(rng), N(rng));
            // their air data (their aircraft: 4525DO pitot, MAB12A sideslip vane): the pitot reads the flow along the
            // body x axis (about zero with the flow from behind), the vane is meaningless below ~3 m/s
            const Vec3 vab_true = R.transpose() * (v - windAt());
            const double va_pitot = std::max(0.0, std::max(0.0, vab_true.x()) + 0.2 * N(rng));
            const double beta_vane = vab_true.norm() > 3.0
                ? std::asin(std::clamp(vab_true.y() / vab_true.norm(), -1.0, 1.0)) + 0.017 * N(rng) : 0.0;
            if (!use_ours) {
                tud.setState(pm, vm, Rm, omm, wdot_meas, fbm, va_pitot, beta_vane);
                tud.setReference(r.p, r.v, r.a, r.psi, r.psid);
                cmd = tud.update();
            } else {
                ours.setState(pm, vm, Rm, omm, wdot_meas, fbm, va_pitot, beta_vane);
                ours.setReference(r.p, r.v, r.a, r.psi, r.psid, r.speed);
                const auto c0 = std::chrono::steady_clock::now();
                cmd = ours.update();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count();
                cyc_max = std::max(cyc_max, us); cyc_sum += us; ++cyc_n;
            }
            const Vec3 e = p - r.p;
            if (t > 2.0) { se += e.squaredNorm(); maxe = std::max(maxe, e.norm()); ++n; }
            if (o.ftc && t >= o.ftime) {   // their FTC experiment's quantities, from the failure on
                const Vec3 ef = TudController::euler(R);
                af_xy = std::max(af_xy, e.head<2>().norm()); af_dz = std::max(af_dz, e.z());
                af_roll = std::max(af_roll, std::abs(ef(0))); af_pitch = std::max(af_pitch, std::abs(ef(1)));
            }
            double dp = 1e9; size_t jb = jm;
            const size_t jt = std::min(path.size() - 1, static_cast<size_t>((t + 2.0) / 0.05));
            for (size_t j = jm; j <= jt; ++j) {
                if (path_s[j] > path_s[jm] + 30.0) { break; }
                if (j * 0.05 < t - 60.0) { continue; }
                const double dd = (p - path[j]).norm();
                if (dd < dp) { dp = dd; jb = j; }
            }
            jm = jb;
            if (t > 2.0) { spath += dp * dp; maxpath = std::max(maxpath, dp); ++npath; delay_max = std::max(delay_max, t - jm * 0.05); }
            if (o.ftc && t >= o.ftime) { af_path = std::max(af_path, dp); }
            const Vec3 vab = R.transpose() * (v - windAt());
            double Va, al, be; alphaBeta(vab, Va, al, be);
            if (Va > 6.0) { aoa_max = std::max(aoa_max, al); }
            const Vec3 eul = TudController::euler(R);
            roll_max = std::max(roll_max, std::abs(eul(0)));
            if ((dp > 3.0 && !o.nofail) || std::abs(eul(0)) > 1.4 || !p.allFinite()) { failed = true; fail_t = t; }
            if (fcsv) {
                const Vec3 ac = use_ours ? ours.attitudeCommand() : tud.attitudeCommand();
                std::fprintf(fcsv, "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.3f,%.4f", t, p.x(), p.y(), p.z(),
                             r.p.x(), r.p.y(), r.p.z(), v.x(), v.y(), v.z(), eul(0), eul(1), eul(2), Va, al);
                for (int i = 0; i < kAct; ++i) { std::fprintf(fcsv, ",%.4f", act.x(i)); }
                std::fprintf(fcsv, ",%.4f,%.4f\n", ac(0), ac(1));
            }
        }
        // plant
        if (o.ftc && t >= o.ftime && plant.eff[o.fmotor] > 0.0) {
            plant.eff[o.fmotor] = 0.0;
            if (o.ftell) {   // told at once, as theirs (their pilot switch)
                if (!use_ours) { tud.setMotorFailure(o.fmotor); } else { ours.setRotorEffectiveness(o.fmotor, 0.0); }
            }
        }
        act.step(cmd);
        for (int i = 0; i < 3; ++i) {
            if (turb_sig(i) <= 0.0) { continue; }
            const double a = std::exp(-dt_p / (turb_L(i) / std::max((v - windAt()).norm(), 3.0)));
            turb(i) = a * turb(i) + turb_sig(i) * std::sqrt(1 - a * a) * N(rng);
        }
        const Vec3 vab = R.transpose() * (v - windAt());
        const Wrench w = totalWrench(plant, act.x, vab, om);
        const Vec3 Mi = rotorInertiaMoment(plant, act.x, act.xd, om);
        f_b = w.F / plant.mass;
        const Vec3 acc = R * f_b + plant.gravity * Vec3::UnitZ();
        const Vec3 wd2 = plant.inertia.inverse() * (w.M + Mi - om.cross(plant.inertia * om));
        v += acc * dt_p; p += v * dt_p; om += wd2 * dt_p;
        const Vec3 th = om * dt_p;
        if (th.norm() > 1e-12) { q = q * Eigen::Quaterniond(Eigen::AngleAxisd(th.norm(), th.normalized())); }
        q.normalize();
        for (int i = 0; i < kRot; ++i) { energy += plant.kM0 * std::pow(std::max(0.0, act.x(OM + i)), 3) * dt_p; }
        if (t > 2.0) {   // actuator activity: total variation per second, rotors [rad/s/s] and tilts [deg/s]
            for (int i = 0; i < kRot; ++i) { tv_rot += std::abs(act.x(OM + i) - x_prev_act(OM + i)); }
            for (int i = EL; i < AIL; ++i) { tv_tilt += std::abs(act.x(i) - x_prev_act(i)) * 180.0 / M_PI; }
            t_act += dt_p;
        }
        x_prev_act = act.x;
        hp.erase(hp.begin()); hp.push_back(p); hv.erase(hv.begin()); hv.push_back(v);
        gyro_meas = om + 0.003 * Vec3(N(rng), N(rng), N(rng));
        wdot_f += a30 * ((gyro_meas - gyro_prev) / dt_p - wdot_f);
        wdot_f2 += a30 * (wdot_f - wdot_f2);
        gyro_prev = gyro_meas;
    }
    if (fcsv) { std::fclose(fcsv); }
    if (!failed && (p - path.back()).norm() > 3.0) { failed = true; fail_t = T; }   // did not complete
    std::printf("scenario=%s ctrl=%s wind=%.1f@%.0f turb=%.2f plant=%u seed=%u\n", o.scenario.c_str(), o.ctrl.c_str(),
                o.wind_speed, o.wind_dir, o.turb, o.plant, o.seed);
    std::printf("PATH rms %.1f cm, max %.1f cm, delay max %.1f s%s\n", 100.0 * std::sqrt(spath / std::max(npath, 1)),
                100.0 * maxpath, delay_max, failed ? " FAILED" : "");
    std::printf("TRACK rms %.1f cm, max %.1f cm%s | AoA max %.1f deg | roll max %.1f deg | energy %.1f kJ\n",
                100.0 * std::sqrt(se / std::max(n, 1)), 100.0 * maxe, failed ? " FAILED" : "", aoa_max * 180 / M_PI,
                roll_max * 180 / M_PI, energy / 1000.0);
    std::printf("ACTIVITY rotor %.0f rad/s/s tilt %.1f deg/s\n", tv_rot / std::max(t_act, 1e-3) / kRot,
                tv_tilt / std::max(t_act, 1e-3) / (2 * kRot));
    if (o.ftc) {
        std::printf("AFTER FAULT (motor %d at %.1f s): horizontal error max %.2f m, altitude loss max %.2f m, |roll| max "
                    "%.1f deg, |pitch| max %.1f deg, path max %.2f m, fail at %.2f s\n", o.fmotor + 1, o.ftime, af_xy,
                    af_dz, af_roll * 180 / M_PI, af_pitch * 180 / M_PI, af_path, fail_t);
    }
    if (use_ours) {
        std::printf("COMPUTE ours: mean %.0f us, max %.0f us per cycle", cyc_sum / std::max(cyc_n, 1L), cyc_max);
        if (ours.faultMode()) {
            const auto &tr = ours.trim();
            std::printf(" | trim %s roll %.1f pitch %.1f slip %.1f deg, rotor peak %.0f %% | band %s",
                        tr.ok ? "ok" : "NONE", tr.roll() * 180 / M_PI, tr.pitch() * 180 / M_PI, tr.sideslip() * 180 / M_PI,
                        100 * tr.peak, ours.band().ready ? "" : "(not ready)");
            if (ours.band().ready) {
                std::printf("%.1f..%.1f m/s map ", ours.band().floor, ours.band().ceiling);
                for (char c : ours.band().map) { std::printf("%c", c); }
            }
        }
        std::printf("\n");
    }
    return 0;
}
