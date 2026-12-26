// Offline 6-DOF simulation of the T2 under the unified controller.
//
// The plant is vehicle_model.h with PERTURBED parameters (the controller keeps
// the nominal ones), integrated at 1 kHz with the actuators' own dynamics
// (rotor spin-up/down lags, 600 deg/s tilt servos, surface servos), the
// spinning rotors' gyroscopic torque, a mean wind plus first-order
// Gauss-Markov turbulence (the plugin's law), and the measurement chain the
// controller sees on the vehicle: odometry with noise and a 10 ms delay, an
// accelerometer with noise, and PX4's angular acceleration (the gyro
// differentiated and low-passed at 30 Hz). The controller runs at 100 Hz.
//
// Not a substitute for SITL -- the plant shares the controller's equations --
// but it is where the structure is developed: a run takes a second, and the
// model error, noise and lag it injects are the ones that decide INDI-type
// designs (offline rigs with none of those got this project's filter signs
// wrong three times).
//
//   unified_sim <scenario> [key=value ...]
//     turb=1.0          turbulence sigma (u,v) [m/s]; w gets 0.7x
//     wind=5,90         mean wind speed [m/s], direction it blows TOWARD [deg]
//     seed=1            turbulence and noise seed
//     plant=1           perturbation seed (0 = nominal plant)
//     reserve=1         gust-adaptive reserve on/off
//     direct=1          direct-force path on/off
//     sigma_known=0     give the controller the true gust covariance
//     csv=path          time series out
//     heading_w=-1      heading weight (<0: speed-scheduled)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <sstream>
#include <vector>
#include <random>
#include <string>

#include "tiltrotor_unified_control/indi_nca_controller.h"
#include "tiltrotor_unified_control/mpc_baseline.h"
#include "tiltrotor_unified_control/reference_governor.h"
#include "tiltrotor_unified_control/trajectory.h"
#include "tiltrotor_unified_control/unified_controller.h"
#include "tiltrotor_unified_control/velocity_debias.h"

using namespace unified;

namespace {

double g_ptau = -1.0, g_pservo = -1.0;   // overrides of the drawn actuator-lag multipliers
// Single-parameter perturbations of the NOMINAL plant (plant=0), for isolation.
double g_wing = 1, g_mass = 1;   // another aircraft, plant and controller model alike (scaleAircraft)
double g_pmass = 1, g_pin = 1, g_pct = 1, g_pcla = 1, g_pcp = 0, g_pcda = 1, g_pcd0 = 1, g_pelev = 1;
// STRUCTURAL plant variants, which the controller's model class cannot represent by a parameter (applied to
// every plant, drawn or nominal): pinflow=0 the propellers keep their static thrust at any airspeed (what the
// Gazebo plugin did before 2 Oct); pslip scales the rotor-wake coverage of the wing panels (0: no slipstream);
// pstall scales every surface's stall angle (0.75: stalls a quarter earlier). Defaults leave the plant untouched.
// pcd90 scales the force of a fully stalled surface (0.6: a finite wing, 1.2, instead of the 2-D plate, 2.0).
int g_pinflow = 1; double g_pslip = 1, g_pstall = 1, g_pcd90 = 1;
int g_pfault_rotor = -1; double g_pfault = 1.0;
double g_cct = 1, g_ckm = 1, g_cin = 1, g_ccda = 1, g_csurf = 1; int g_iclass = 0, g_nobound = 0; int g_lockin = 0, g_llag = 0; double g_dith = 1, g_ltau = -1, g_dobsc = 1;
double g_theta = 1, g_eff = 0, g_effmax = -1, g_effexc = -1, g_effhp = -1;   // controller model scales, classical INDI form
double g_ctau_up = -1, g_ctau_dn = -1;   // controller model rotor lag [s] (<0: the model's own)
bool g_pthesis = false, g_cthesis = false;   // plant / controller model: the thesis plant (v1)   // one rotor's thrust coefficient scaled (distribution shift)

struct Options {
    std::string scenario = "hover";
    double turb = 0.0;
    double wind_speed = 0.0, wind_dir_deg = 0.0;
    unsigned seed = 1;
    unsigned plant_seed = 1;
    bool reserve = true;
    bool direct = true;
    bool sigma_known = false;
    double heading_w = -1.0;
    double cdax = -1.0;          // body drag x override (plant AND controller), <0 keeps the model's
    int ail_coupled = 1;
    double wmz = -1.0;           // allocator yaw weight override
    double tdob = -1.0, fdob = -1.0, regk = 1.0, noise = 1.0;
    double nz_gyro = 1, nz_att = 1, nz_vel = 1, nz_pos = 1, nz_acc = 1;
    int true_wind = 0;
    double direct_hz = -1.0;
    double mv_rot = -1, mv_tilt = -1, mv_srf = -1;
    double dump_t0 = -1, dump_t1 = -1;
    std::string wv;
    double rmax = -1, rk = -1, tailres = -1, rmin = -1, hb = -1, wbeta = -1, walpha = -1, yfade = -1, bspeed = -1; int coordp = -1; int ydec = -1; int lplan = -1; double ydd = -1, ydh = -1, yds = -1;
    double wqlo = 0.0, wqhi = 0.0, wzhz = 0.0, wfz = -1, wtreg = -1, wfzsat = -1, wkeep = -1, wglo = 0.0, wghi = 0.0, whb = 0.0, wpbw = 1.0; int wmode = -1;   // wing-borne vertical split
    double sigma_fixed = -1;
    double qw = -1, qwz = -1, p0w = -1;   // wind estimator process noise and initial std
    int ebias = -1, ekt = -1; double p0kt = -1;
    int sdelay = 1; double cdelay = -1;   // odometry delay [steps]; controller's state_delay [s]
    double adelay = 0.0;   // transport delay node -> actuators [ms] (DDS + PX4 output path; Gazebo has some)
    double cadelay = -1.0; // the CONTROLLER's modelled actuator delay [ms] (observer synchronisation)
    double tcov = -1, tmean = -1;
    double vbias = 0.0; int debias = 0;
    double twlow = -1;   // air-data low-airspeed pull time [s]
    double afrz = -1;    // air-data along-track freeze threshold [m/s^2]
    double rrec = -1;    // air-data gate recovery time [s] (0: never)
    double drel = -1;    // reserve_x release at this reference deceleration [m/s^2] (0: never)
   // injected vertical-velocity bias [m/s] (PX4's, measured +-0.09-0.15); remove it
   // gust-statistics averaging / slow-mean times [s]
    double apred = -1.0; // apred=<ms>: attitude predicted over the state age above this reference (< 0 off)
    double sync = 0.0;   // sync=<ms>: observers' actuator state synchronised with the IMU age above this reference
    double lb_t0 = -1, lb_dur = 0, lb_extra = 0;   // lburst=t0,dur,extra_ms: transport-delay burst (host starvation, mc8 d35)
    int jit = 0, mdelay = 0;   // jit: odometry sampled off the control tick, transport U(4,13) ms (SITL-measured);
                               // mdelay: the controller predicts over each sample's ACTUAL age (the node does)
    double p0b = -1, rz = -1, qb = -1, wrate = -1, tauwxy = -1; int gdob = -1, gstate = -1; double gdev = -1, trate = -1;   // gust intensity the reserve is designed for, applied ALWAYS (non-adaptive baseline)   // allocator wrench weights "Fx,Fy,Fz,Mx,My,Mz"
    int att = -1, trans = -1, andi = -1, aiters = -1, citers = -1;
    double k1r = -1, k2r = -1, klin = -1, closure = -1, kr = -1, kw = -1, cin = -1;
    double lam = -1, k1s = -1, k2s = -1, rkx = -1, takeoff = 0.0, rel = -1;
    // law=1: the state-of-the-art baseline (indi_nca_controller.h) and its gain scales
    // law=2: the model-predictive baseline (mpc_baseline.h); m* are scale factors on its gains (< 0: default)
    double mkpos = -1, mkpa = -1, mkpr = -1, mkdr = -1, mtau = -1, mtauy = -1, mqv = -1, mqatt = -1, mqrate = -1,
           mrth = -1, mrtr = -1, mrsp = -1, msoft = -1, mvsoft = -1, mit = -1, malam = -1, mastep = -1, mqm = -1; int malloc_ours = 0, mpref = 0;
    double balpha = -1;   // law=1: the baseline's angle-of-attack protection [deg] (< 0: its default)
    int law = 0; double bkp = -1, bkv = -1, batt = -1, brate = -1, bwn = -1, bgam = -1, bwang = -1, bamax = -1, bkpsi = -1, bit = -1, btilt = -1, btpref = -1, batw = -1, brmax = -1, bdelay = -1, bkvs = -1, bslam = -1, bsk1 = -1, bsk2 = -1, bslamz = -1, bdtilt = -1; int bsta = 0, bhclamp = 0; int bhr = 0; int bcasc = 0, bftw = 1; double bhrw = -1, bhrhz = -1;
    int gov = 0; double gdb = -1, gspan = -1, gvmax = -1, gkmin = -1, gkmax = -1, gfeas = -1, gleak = -1, gcmax = -1;
    int joint = -1, jtb = -1, jit_iters = -1; double jwf = -1, jwm = -1, jmv = -1, preview = -1;
    int hm = -1; double heps = -1, hgam = -1, htau = -1, hkmax = -1, hkmin = -1; int hcent = -1; std::string hscale; int hscore = -1; double tbud = -1, wtrust = -1, hrate = -1;   // calibrated headroom (headroom.h)
    std::string csv;
    double bcin = 0.0;     // baseline, cascaded: stage 1's feedback low-pass [Hz] (0 off)
    int swap = 0;          // 1 (law=1): the baseline flies the roll and pitch our configuration layer plans;
                           // 2 (law=0): our controller flies the roll and pitch the baseline plans
    double lamz = -1.0;    // our outer loop's vertical surface slope alone, after lam
    // Force-error budget (docs of the workspace, 2026-12-26-force-error-budget): bud=1 prints it, canc cancels terms by a
    // force on the plant the accelerometer does not see (bits 1: not allocated, 2: attitude not there, 4: actuators not
    // there, 8: disturbance not known), budcsv writes it at 100 Hz.
    int bud = 0, canc = 0;
    std::string budcsv;
    double bffhz = 0.0, bangf = 0.0, binv = 0.0;   // baseline: rate feedforward [Hz], angular filter [Hz], lag inversion [ms]
    double wrefhz = -1.0;                          // ours: rate feedforward's low-pass [Hz] (0: none; < 0: the default)
    std::string trace;   // per-cycle trace for figures: reference, airspeed, band, detector, actuators
    std::string fault;   // plant-side faults, see parseFaults()
    double ffdi = -1.0;  // tell the controller the true fault this long after it [s] (<0: never)
    double fwin = 1e9;   // score the fault over [t_fault, t_fault + fwin] only [s]
    int fslip = 1;       // gains.fault_sideslip
    int fgov = 1;        // the governor takes the survivable airspeed band after a fault
    int fyield = 1;      // ... and yields height below its floor (underspeed protection)
    int fband = 1;       // gains.fault_envelope
    double dhf = -1, havail = -1;   // governor dive_height_factor; height above the ground at the fault [m]
    int fdive = 0;       // governor dive recovery after a fault (GovernorConfig::dive)
    double dexa = -1;    // governor dive_exit_accel
    double dkh = -1;     // gains.dive_path_heading
    double dfw = -1;     // gains.dive_force_weight
    double dpit = -1, dalp = -99, drate = -1;   // imposed pitch in the dive, angle of attack in the pull-out [deg], slew [rad/s]
    double dfwd = -1, ddown = -1, dspd = -1, dlift = -1;   // its settings (< 0: the defaults)
    int fprot = 1;       // governor envelope protection after a fault
    int fbl0 = 0;        // law=1: the baseline gets our fault-aware governor layer (band, yield, protection)
    int fdi = 0;         // our law detects and isolates the fault itself (fault_detector.h)
    double fdi_thr = -1, fdi_iso = -1, fdi_win = -1, fenv_m = -1, fdi_sus = -1, fdi_wn = -1;
    int fdi_wad = -1;
    double fdi_an = -1;   // gains.fdi.aero_nuisance
    double fdi_lat = -1;  // gains.fdi.latency_sigma [s]
    double fdi_meas = -1.0;  // gains.fdi.meas_m_hz (-1: the default; 0: no sensor stages in the detector's model path)
    int fdi_mn = -1;          // gains.fdi.model_nuisance (-1: the default)
    double fdi_wpl = -1.0, fdi_wpc = -1.0;   // gains.fdi.wind_persist_level / _change [m/s] (-1: the default)
    double fdi_mns = 1.0;     // scale on every model-nuisance sigma
    int fdi_mnk = -1;         // gains.fdi.sn_k_per_rotor (-1: the default)
    int fdi_mnz = 0;          // test only: bit mask of model-nuisance parameters switched off (k km cla stall cda j0 slip cmq)
    int fenv_trim = -1;   // gains.fault_envelope_trim (-1: the default)
    long fbud = 0;        // gains.fault_eval_budget (model evaluations per cycle for the fault-mode trim work; 0 unbounded)
    int fmapo = 0;        // gains.fault_map_outward
    int fjoint = 0, fjit = 5;   // gains.fault_joint, fault_joint_iters (the quad-plane redesign, ported)
    double fjvlo = 6.0, fjvhi = 10.0, ftau = 0.0, fslew = 60.0;   // [m/s], [m/s], [s], [deg/s]
    int fstag = 0;        // gains.fault_trim_stagnation
    int fjam = 1;         // 1: a jam overrides the plant actuator's command (physical, the default since 20 Nov),
                          // 0: its state (the earlier test bed: an instantaneous jump, unphysical for a hard-over)
    int fdi_fiso = -1;    // gains.fdi.factor_on_isolation
    int fdi_trend = -1;   // gains.fdi.baseline_trend
    int fdi_sb = -1;      // gains.fdi.scale_baseline
    int fdi_piso = -1;    // gains.fdi.param_isolation
    double fdi_pres_loss = -1;   // gains.fdi.param_res_loss (0: losses exempt)
    std::string imudump;   // the 100 Hz measurement stream as the controller sees it (noise fitting)
};

Options parse(int argc, char **argv) {
    Options o;
    if (argc > 1) { o.scenario = argv[1]; }
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        const auto eq = a.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
        if (k == "turb") { o.turb = std::stod(v); }
        else if (k == "wind") {
            const auto c = v.find(',');
            o.wind_speed = std::stod(v.substr(0, c));
            if (c != std::string::npos) { o.wind_dir_deg = std::stod(v.substr(c + 1)); }
        }
        else if (k == "seed") { o.seed = std::stoul(v); }
        else if (k == "plant") { o.plant_seed = std::stoul(v); }
        else if (k == "pplant") { g_pthesis = (v == "thesis"); }
        else if (k == "cplant") { g_cthesis = (v == "thesis"); }
        else if (k == "cct") { g_cct = std::stod(v); }
        else if (k == "ckm") { g_ckm = std::stod(v); }
        else if (k == "cjin") { g_cin = std::stod(v); }
        else if (k == "ccda") { g_ccda = std::stod(v); }
        else if (k == "csurf") { g_csurf = std::stod(v); }
        else if (k == "gwing") { g_wing = std::stod(v); }
        else if (k == "gmass") { g_mass = std::stod(v); }
        else if (k == "iclass") { g_iclass = std::stoi(v); }
        else if (k == "nobound") { g_nobound = std::stoi(v); }
        else if (k == "eff") { g_eff = std::stod(v); }
        else if (k == "effmax") { g_effmax = std::stod(v); }
        else if (k == "effexc") { g_effexc = std::stod(v); }
        else if (k == "effhp") { g_effhp = std::stod(v); }
        else if (k == "theta") { g_theta = std::stod(v); }
        else if (k == "lockin") { g_lockin = std::stoi(v); }
        else if (k == "dith") { g_dith = std::stod(v); }
        else if (k == "ltau") { g_ltau = std::stod(v); }
        else if (k == "dobsc") { g_dobsc = std::stod(v); }
        else if (k == "llag") { g_llag = std::stoi(v); }
        else if (k == "reserve") { o.reserve = std::stoi(v) != 0; }
        else if (k == "direct") { o.direct = std::stoi(v) != 0; }
        else if (k == "sigma_known") { o.sigma_known = std::stoi(v) != 0; }
        else if (k == "heading_w") { o.heading_w = std::stod(v); }
        else if (k == "csv") { o.csv = v; }
        else if (k == "trace") { o.trace = v; }
        else if (k == "fault") { o.fault = v; }
        else if (k == "ffdi") { o.ffdi = std::stod(v); }
        else if (k == "fwin") { o.fwin = std::stod(v); }
        else if (k == "fslip") { o.fslip = std::stoi(v); }
        else if (k == "fgov") { o.fgov = std::stoi(v); }
        else if (k == "fyield") { o.fyield = std::stoi(v); }
        else if (k == "fband") { o.fband = std::stoi(v); }
        else if (k == "fdive") { o.fdive = std::stoi(v); }
        else if (k == "dhf") { o.dhf = std::stod(v); }
        else if (k == "havail") { o.havail = std::stod(v); }
        else if (k == "dfwd") { o.dfwd = std::stod(v); }
        else if (k == "dexa") { o.dexa = std::stod(v); }
        else if (k == "dkh") { o.dkh = std::stod(v); }
        else if (k == "dfw") { o.dfw = std::stod(v); }
        else if (k == "dpit") { o.dpit = std::stod(v); }
        else if (k == "dalp") { o.dalp = std::stod(v); }
        else if (k == "drate") { o.drate = std::stod(v); }
        else if (k == "ddown") { o.ddown = std::stod(v); }
        else if (k == "dspd") { o.dspd = std::stod(v); }
        else if (k == "dlift") { o.dlift = std::stod(v); }
        else if (k == "fprot") { o.fprot = std::stoi(v); }
        else if (k == "fbl0") { o.fbl0 = std::stoi(v); }
        else if (k == "fdi") { o.fdi = std::stoi(v); }
        else if (k == "fdi_thr") { o.fdi_thr = std::stod(v); }
        else if (k == "fdi_iso") { o.fdi_iso = std::stod(v); }
        else if (k == "fdi_win") { o.fdi_win = std::stod(v); }
        else if (k == "fdi_sus") { o.fdi_sus = std::stod(v); }
        else if (k == "fdi_wn") { o.fdi_wn = std::stod(v); }
        else if (k == "fdi_wad") { o.fdi_wad = std::stoi(v); }
        else if (k == "fdi_an") { o.fdi_an = std::stod(v); }
        else if (k == "fdi_lat") { o.fdi_lat = std::stod(v); }
        else if (k == "fdi_meas") { o.fdi_meas = std::stod(v); }
        else if (k == "fdi_mn") { o.fdi_mn = std::stoi(v); }
        else if (k == "fdi_wpl") { o.fdi_wpl = std::stod(v); }
        else if (k == "fdi_wpc") { o.fdi_wpc = std::stod(v); }
        else if (k == "fdi_mns") { o.fdi_mns = std::stod(v); }
        else if (k == "fdi_mnk") { o.fdi_mnk = std::stoi(v); }
        else if (k == "fdi_mnz") { o.fdi_mnz = std::stoi(v); }
        else if (k == "fenv_trim") { o.fenv_trim = std::stoi(v); }
        else if (k == "fbud") { o.fbud = std::stol(v); }
        else if (k == "fmapo") { o.fmapo = std::stoi(v); }
        else if (k == "fjoint") { o.fjoint = std::stoi(v); }
        else if (k == "fjit") { o.fjit = std::stoi(v); }
        else if (k == "fjvlo") { o.fjvlo = std::stod(v); }
        else if (k == "fjvhi") { o.fjvhi = std::stod(v); }
        else if (k == "ftau") { o.ftau = std::stod(v); }
        else if (k == "fslew") { o.fslew = std::stod(v); }
        else if (k == "fstag") { o.fstag = std::stoi(v); }
        else if (k == "fjam") { o.fjam = std::stoi(v); }
        else if (k == "fdi_fiso") { o.fdi_fiso = std::stoi(v); }
        else if (k == "fdi_trend") { o.fdi_trend = std::stoi(v); }
        else if (k == "fdi_sb") { o.fdi_sb = std::stoi(v); }
        else if (k == "fdi_piso") { o.fdi_piso = std::stoi(v); }
        else if (k == "fdi_pres_loss") { o.fdi_pres_loss = std::stod(v); }
        else if (k == "fenv_m") { o.fenv_m = std::stod(v); }
        else if (k == "imudump") { o.imudump = v; }
        else if (k == "cdax") { o.cdax = std::stod(v); }
        else if (k == "ail_coupled") { o.ail_coupled = std::stoi(v); }
        else if (k == "wmz") { o.wmz = std::stod(v); }
        else if (k == "tdob") { o.tdob = std::stod(v); }
        else if (k == "fdob") { o.fdob = std::stod(v); }
        else if (k == "regk") { o.regk = std::stod(v); }
        else if (k == "noise") { o.noise = std::stod(v); }
        else if (k == "nz_gyro") { o.nz_gyro = std::stod(v); }
        else if (k == "nz_att") { o.nz_att = std::stod(v); }
        else if (k == "nz_vel") { o.nz_vel = std::stod(v); }
        else if (k == "nz_pos") { o.nz_pos = std::stod(v); }
        else if (k == "nz_acc") { o.nz_acc = std::stod(v); }
        else if (k == "true_wind") { o.true_wind = std::stoi(v); }
        else if (k == "direct_hz") { o.direct_hz = std::stod(v); }
        else if (k == "mv_rot") { o.mv_rot = std::stod(v); }
        else if (k == "mv_tilt") { o.mv_tilt = std::stod(v); }
        else if (k == "mv_srf") { o.mv_srf = std::stod(v); }
        else if (k == "wv") { o.wv = v; }
        else if (k == "rmax") { o.rmax = std::stod(v); }
        else if (k == "rmin") { o.rmin = std::stod(v); }
        else if (k == "hb") { o.hb = std::stod(v); }
        else if (k == "wqlo") { o.wqlo = std::stod(v); }
        else if (k == "wqhi") { o.wqhi = std::stod(v); }
        else if (k == "wzhz") { o.wzhz = std::stod(v); }
        else if (k == "wmode") { o.wmode = std::stoi(v); }
        else if (k == "wfz") { o.wfz = std::stod(v); }
        else if (k == "wtreg") { o.wtreg = std::stod(v); }
        else if (k == "wfzsat") { o.wfzsat = std::stod(v); }
        else if (k == "wkeep") { o.wkeep = std::stod(v); }
        else if (k == "wglo") { o.wglo = std::stod(v); }
        else if (k == "whb") { o.whb = std::stod(v); }
        else if (k == "wpbw") { o.wpbw = std::stod(v); }
        else if (k == "wghi") { o.wghi = std::stod(v); }
        else if (k == "wbeta") { o.wbeta = std::stod(v); }
        else if (k == "walpha") { o.walpha = std::stod(v); }
        else if (k == "yfade") { o.yfade = std::stod(v); }
        else if (k == "bspeed") { o.bspeed = std::stod(v); }
        else if (k == "coordp") { o.coordp = std::stoi(v); }
        else if (k == "ydec") { o.ydec = std::stoi(v); }
        else if (k == "lplan") { o.lplan = std::stoi(v); }
        else if (k == "ydd") { o.ydd = std::stod(v); }
        else if (k == "ydh") { o.ydh = std::stod(v); }
        else if (k == "yds") { o.yds = std::stod(v); }
        else if (k == "sigma_fixed") { o.sigma_fixed = std::stod(v); }
        else if (k == "qw") { o.qw = std::stod(v); }
        else if (k == "qwz") { o.qwz = std::stod(v); }
        else if (k == "p0w") { o.p0w = std::stod(v); }
        else if (k == "ebias") { o.ebias = std::stoi(v); }
        else if (k == "ekt") { o.ekt = std::stoi(v); }
        else if (k == "sdelay") { o.sdelay = std::max(1, std::stoi(v)); }
        else if (k == "adelay") { o.adelay = std::stod(v); }
        else if (k == "cadelay") { o.cadelay = std::stod(v); }
        else if (k == "sync") { o.sync = std::stod(v); }
        else if (k == "apred") { o.apred = std::stod(v); }
        else if (k == "cdelay") { o.cdelay = std::stod(v); }
        else if (k == "jit") { o.jit = std::stoi(v); }
        else if (k == "lburst") {
            const auto c1 = v.find(','), c2 = v.find(',', c1 + 1);
            o.lb_t0 = std::stod(v.substr(0, c1)); o.lb_dur = std::stod(v.substr(c1 + 1, c2 - c1 - 1));
            o.lb_extra = 1e-3 * std::stod(v.substr(c2 + 1));
        }
        else if (k == "tcov") { o.tcov = std::stod(v); }
        else if (k == "vbias") { o.vbias = std::stod(v); }
        else if (k == "twlow") { o.twlow = std::stod(v); }
        else if (k == "afrz") { o.afrz = std::stod(v); }
        else if (k == "rrec") { o.rrec = std::stod(v); }
        else if (k == "drel") { o.drel = std::stod(v); }
        else if (k == "debias") { o.debias = std::stoi(v); }
        else if (k == "tmean") { o.tmean = std::stod(v); }
        else if (k == "mdelay") { o.mdelay = std::stoi(v); }
        else if (k == "p0kt") { o.p0kt = std::stod(v); }
        else if (k == "p0b") { o.p0b = std::stod(v); }
        else if (k == "rz") { o.rz = std::stod(v); }
        else if (k == "qb") { o.qb = std::stod(v); }
        else if (k == "wrate") { o.wrate = std::stod(v); }
        else if (k == "tauwxy") { o.tauwxy = std::stod(v); }
        else if (k == "gdob") { o.gdob = std::stoi(v); }
        else if (k == "gstate") { o.gstate = std::stoi(v); }
        else if (k == "gdev") { o.gdev = std::stod(v); }
        else if (k == "trate") { o.trate = std::stod(v); }
        else if (k == "ptau") { g_ptau = std::stod(v); }
        else if (k == "ctau") { const auto c = v.find(','); g_ctau_up = std::stod(v.substr(0, c)); g_ctau_dn = std::stod(v.substr(c + 1)); }
        else if (k == "pservo") { g_pservo = std::stod(v); }
        else if (k == "pmass") { g_pmass = std::stod(v); }
        else if (k == "pfault") { const auto c = v.find(','); g_pfault_rotor = std::stoi(v.substr(0, c)); g_pfault = std::stod(v.substr(c + 1)); }
        else if (k == "pin") { g_pin = std::stod(v); }
        else if (k == "pct") { g_pct = std::stod(v); }
        else if (k == "pcla") { g_pcla = std::stod(v); }
        else if (k == "pcp") { g_pcp = std::stod(v); }
        else if (k == "pcda") { g_pcda = std::stod(v); }
        else if (k == "pcd0") { g_pcd0 = std::stod(v); }
        else if (k == "pelev") { g_pelev = std::stod(v); }
        else if (k == "pinflow") { g_pinflow = std::stoi(v); }
        else if (k == "pslip") { g_pslip = std::stod(v); }
        else if (k == "pstall") { g_pstall = std::stod(v); }
        else if (k == "pcd90") { g_pcd90 = std::stod(v); }
        else if (k == "rk") { o.rk = std::stod(v); }
        else if (k == "hm") { o.hm = std::stoi(v); }
        else if (k == "hscore") { o.hscore = std::stoi(v); }
        else if (k == "hrate") { o.hrate = std::stod(v); }
        else if (k == "tbud") { o.tbud = std::stod(v); }
        else if (k == "wtrust") { o.wtrust = std::stod(v); }
        else if (k == "heps") { o.heps = std::stod(v); }
        else if (k == "hscale") { o.hscale = v; }
        else if (k == "hgam") { o.hgam = std::stod(v); }
        else if (k == "htau") { o.htau = std::stod(v); }
        else if (k == "hkmax") { o.hkmax = std::stod(v); }
        else if (k == "hkmin") { o.hkmin = std::stod(v); }
        else if (k == "hcent") { o.hcent = std::stoi(v); }
        else if (k == "tailres") { o.tailres = std::stod(v); }
        else if (k == "att") { o.att = std::stoi(v); }
        else if (k == "trans") { o.trans = std::stoi(v); }
        else if (k == "andi") { o.andi = std::stoi(v); }
        else if (k == "aiters") { o.aiters = std::stoi(v); }
        else if (k == "citers") { o.citers = std::stoi(v); }
        else if (k == "k1r") { o.k1r = std::stod(v); }
        else if (k == "k2r") { o.k2r = std::stod(v); }
        else if (k == "klin") { o.klin = std::stod(v); }
        else if (k == "closure") { o.closure = std::stod(v); }
        else if (k == "kr") { o.kr = std::stod(v); }
        else if (k == "kw") { o.kw = std::stod(v); }
        else if (k == "cin") { o.cin = std::stod(v); }
        else if (k == "joint") { o.joint = std::stoi(v); }
        else if (k == "jtb") { o.jtb = std::stoi(v); }
        else if (k == "gov") { o.gov = std::stoi(v); }
        else if (k == "gfeas") { o.gfeas = std::stod(v); }
        else if (k == "gleak") { o.gleak = std::stod(v); }
        else if (k == "gcmax") { o.gcmax = std::stod(v); }
        else if (k == "lam") { o.lam = std::stod(v); }
        else if (k == "takeoff") { o.takeoff = std::stod(v); }
        else if (k == "law") { o.law = std::stoi(v); }
        else if (k == "mkpos") { o.mkpos = std::stod(v); } else if (k == "mkpa") { o.mkpa = std::stod(v); }
        else if (k == "mkpr") { o.mkpr = std::stod(v); } else if (k == "mkdr") { o.mkdr = std::stod(v); }
        else if (k == "mtau") { o.mtau = std::stod(v); } else if (k == "mtauy") { o.mtauy = std::stod(v); }
        else if (k == "mqv") { o.mqv = std::stod(v); } else if (k == "mqatt") { o.mqatt = std::stod(v); }
        else if (k == "mqrate") { o.mqrate = std::stod(v); } else if (k == "mrth") { o.mrth = std::stod(v); }
        else if (k == "mrtr") { o.mrtr = std::stod(v); } else if (k == "mrsp") { o.mrsp = std::stod(v); }
        else if (k == "msoft") { o.msoft = std::stod(v); } else if (k == "mvsoft") { o.mvsoft = std::stod(v); }
        else if (k == "mit") { o.mit = std::stod(v); }
        else if (k == "malam") { o.malam = std::stod(v); } else if (k == "mastep") { o.mastep = std::stod(v); }
        else if (k == "mqm") { o.mqm = std::stod(v); }
        else if (k == "malloc") { o.malloc_ours = std::stoi(v); }
        else if (k == "mpref") { o.mpref = std::stoi(v); }
        else if (k == "bhr") { o.bhr = std::stoi(v); }
        else if (k == "bhrw") { o.bhrw = std::stod(v); }
        else if (k == "bhrhz") { o.bhrhz = std::stod(v); }
        else if (k == "bkp") { o.bkp = std::stod(v); }
        else if (k == "bkv") { o.bkv = std::stod(v); }
        else if (k == "batt") { o.batt = std::stod(v); }
        else if (k == "brate") { o.brate = std::stod(v); }
        else if (k == "bwn") { o.bwn = std::stod(v); }
        else if (k == "bgam") { o.bgam = std::stod(v); }
        else if (k == "bwang") { o.bwang = std::stod(v); }
        else if (k == "bamax") { o.bamax = std::stod(v); }
        else if (k == "bkpsi") { o.bkpsi = std::stod(v); }
        else if (k == "bit") { o.bit = std::stod(v); }
        else if (k == "brmax") { o.brmax = std::stod(v); }
        else if (k == "bdelay") { o.bdelay = std::stod(v); }
        else if (k == "bsta") { o.bsta = std::stoi(v); }
        else if (k == "bcasc") { o.bcasc = std::stoi(v); }
        else if (k == "bcin") { o.bcin = std::stod(v); }
        else if (k == "swap") { o.swap = std::stoi(v); }
        else if (k == "lamz") { o.lamz = std::stod(v); }
        else if (k == "bud") { o.bud = std::stoi(v); }
        else if (k == "canc") { o.canc = std::stoi(v); }
        else if (k == "budcsv") { o.budcsv = v; }
        else if (k == "bffhz") { o.bffhz = std::stod(v); }
        else if (k == "bangf") { o.bangf = std::stod(v); }
        else if (k == "binv") { o.binv = std::stod(v); }
        else if (k == "wrefhz") { o.wrefhz = std::stod(v); }
        else if (k == "bftw") { o.bftw = std::stoi(v); }
        else if (k == "bkvs") { o.bkvs = std::stod(v); }
        else if (k == "bslam") { o.bslam = std::stod(v); }
        else if (k == "bslamz") { o.bslamz = std::stod(v); }
        else if (k == "bdtilt") { o.bdtilt = std::stod(v); }
        else if (k == "bsk1") { o.bsk1 = std::stod(v); }
        else if (k == "bsk2") { o.bsk2 = std::stod(v); }
        else if (k == "bhclamp") { o.bhclamp = std::stoi(v); }
        else if (k == "btilt") { o.btilt = std::stod(v); }
        else if (k == "btpref") { o.btpref = std::stod(v); }
        else if (k == "balpha") { o.balpha = std::stod(v); }
        else if (k == "batw") { o.batw = std::stod(v); }
        else if (k == "rel") { o.rel = std::stod(v); }
        else if (k == "k1s") { o.k1s = std::stod(v); }
        else if (k == "k2s") { o.k2s = std::stod(v); }
        else if (k == "gdb") { o.gdb = std::stod(v); }
        else if (k == "gspan") { o.gspan = std::stod(v); }
        else if (k == "gvmax") { o.gvmax = std::stod(v); }
        else if (k == "gkmin") { o.gkmin = std::stod(v); }
        else if (k == "gkmax") { o.gkmax = std::stod(v); }
        else if (k == "preview") { o.preview = std::stod(v); }
        else if (k == "jiters") { o.jit_iters = std::stoi(v); }
        else if (k == "jwf") { o.jwf = std::stod(v); }
        else if (k == "jwm") { o.jwm = std::stod(v); }
        else if (k == "jmv") { o.jmv = std::stod(v); }
        else if (k == "dump") { const auto c = v.find(','); o.dump_t0 = std::stod(v.substr(0, c)); o.dump_t1 = std::stod(v.substr(c + 1)); }
    }
    return o;
}

// The plant: the nominal model with each uncertain parameter drawn uniformly
// in a bound (the Monte-Carlo campaign's ranges where they exist).
VehicleModel perturbedPlant(unsigned seed, ActuatorDynamics *dyn, double cdax) {
    VehicleModel m = g_pthesis ? makeT2ModelThesis() : makeT2Model();
    if (g_wing != 1.0 || g_mass != 1.0) { scaleAircraft(m, g_wing, g_mass); }
    if (cdax >= 0.0) { m.cdA.x() = cdax; }
    *dyn = ActuatorDynamics::t2(m, g_pthesis ? 0.010 : 0.030);
    if (g_pinflow == 0) { m.inflow = false; }
    if (g_pslip != 1.0) { for (auto &sf : m.surfaces) { sf.slip_fraction *= g_pslip; } }
    if (g_pcd90 != 1.0) { for (auto &sf : m.surfaces) { sf.cd90 *= g_pcd90; } }
    if (g_pstall != 1.0) { for (auto &sf : m.surfaces) { sf.alpha_stall *= g_pstall; } }
    if (seed == 0) {
        m.mass *= g_pmass;
        m.inertia *= g_pin;
        for (auto &r : m.rotors) { r.k *= g_pct; }
        if (g_pfault_rotor >= 0 && g_pfault_rotor < static_cast<int>(m.rotors.size())) { m.rotors[g_pfault_rotor].k *= g_pfault; }
        for (auto &s : m.surfaces) {
            s.cla *= g_pcla; s.cp.x() += g_pcp; s.cd0 *= g_pcd0;
            if (s.control == ELEV) { s.control_eff *= g_pelev; }
        }
        m.cdA *= g_pcda;
        if (g_ptau > 0.0) { for (int i = 0; i < 3; ++i) { dyn->tau_up(i) *= g_ptau; dyn->tau_down(i) *= g_ptau; } }
        if (g_pservo > 0.0) { for (int i = CHI0; i <= RUD; ++i) { dyn->tau_up(i) *= g_pservo; dyn->tau_down(i) *= g_pservo; } }
        return m;
    }
    std::mt19937 g(seed * 7919u + 13u);
    auto U = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(g); };
    m.mass *= U(0.92, 1.08);
    const double in = U(0.8, 1.25);
    m.inertia *= in;
    const double ct = U(0.85, 1.15);
    for (auto &r : m.rotors) { r.k *= ct; r.km *= U(0.85, 1.15); r.j0 *= U(0.9, 1.1); }
    const double cla = U(0.85, 1.15);
    const double cp_shift = U(-0.015, 0.015);
    for (auto &s : m.surfaces) {
        s.cla *= cla;
        s.cd0 *= U(0.8, 1.3);
        if (s.control >= 0) { s.control_eff *= U(0.8, 1.2); }
        s.cp.x() += cp_shift;
    }
    m.cdA *= U(0.8, 1.25);
    // Rotor lag: the thesis's back-EMF analysis bounds the real T2 rotor at
    // 25-56 ms against the model's 36 ms, i.e. x0.7..x1.55.
    double tau = U(0.7, 1.55);
    if (g_ptau > 0.0) { tau = g_ptau; }
    for (int i = 0; i < 3; ++i) { dyn->tau_up(i) *= tau; dyn->tau_down(i) *= tau; }
    double servo = U(0.8, 1.6);
    if (g_pservo > 0.0) { servo = g_pservo; }
    for (int i = CHI0; i <= RUD; ++i) { dyn->tau_up(i) *= servo; dyn->tau_down(i) *= servo; }
    return m;
}

// ---- Plant-side faults (the controller is not told) -----------------------------
//   fault=<kind>:<actuator>:<t>[:<value>][;...]
//     loss  : a rotor (w0|w1|w2) keeps <value> of its thrust constant (default 0 = lost)
//     stuck : any actuator frozen at <value> (rotors rad/s, tilts and surfaces deg),
//             or at its value at time t when no value is given
//   Actuators: w0 (right front), w1 (left front), w2 (tail), chi0, chi1, ail_l, ail_r,
//   elev, rud, or their index 0..8.
struct FaultSpec {
    std::string kind;
    int act = -1;
    double t = 0.0, value = 0.0;
    bool has_value = false, applied = false, told = false;
    double plant_value = 0.0;   // the value applied to the plant
};

int actuatorIndex(const std::string &a) {
    static const char *names[] = {"w0", "w1", "w2", "chi0", "chi1", "ail_l", "ail_r", "elev", "rud"};
    for (int i = 0; i < 9; ++i) { if (a == names[i]) { return i; } }
    return std::stoi(a);
}

std::vector<FaultSpec> parseFaults(const std::string &spec) {
    std::vector<FaultSpec> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ';')) {
        if (item.empty()) { continue; }
        std::vector<std::string> f;
        std::stringstream is(item);
        std::string tok;
        while (std::getline(is, tok, ':')) { f.push_back(tok); }
        if (f.size() < 3) { std::fprintf(stderr, "bad fault spec '%s'\n", item.c_str()); std::exit(1); }
        FaultSpec fs;
        fs.kind = f[0];
        fs.act = actuatorIndex(f[1]);
        fs.t = std::stod(f[2]);
        if (f.size() > 3) { fs.value = std::stod(f[3]); fs.has_value = true; }
        if (fs.kind != "loss" && fs.kind != "stuck") { std::fprintf(stderr, "unknown fault '%s'\n", fs.kind.c_str()); std::exit(1); }
        if (fs.kind == "loss" && fs.act > 2) { std::fprintf(stderr, "loss applies to rotors only\n"); std::exit(1); }
        out.push_back(fs);
    }
    return out;
}

struct Plant {
    VehicleModel m;
    ActuatorDynamics dyn;
    Vec3 p = Vec3::Zero(), v = Vec3::Zero(), omega = Vec3::Zero();
    Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
    Act x = Act::Zero();
    Vec3 a_spf = Vec3(0, 0, 9.81);
    Vec3 a_ext = Vec3::Zero();   // study only: an acceleration added to the airframe, not seen by the accelerometer [m/s^2]
    // Wind.
    Vec3 wind_mean = Vec3::Zero();
    Vec3 turb_sigma = Vec3::Zero(), turb_L = Vec3(100, 100, 15), turb = Vec3::Zero();
    std::mt19937 rng;
    std::normal_distribution<double> N{0.0, 1.0};
    Eigen::Vector2d tilt_rate = Eigen::Vector2d::Zero();
    std::vector<std::pair<int, double>> stuck;   // actuator index, frozen value
    // A jam overrides the actuator's COMMAND, so a runaway reaches its value through the servo's dynamics (600 deg/s
    // for the tilts), as on the aircraft and in Gazebo; false (the earlier test bed) writes the value into the state at
    // once, which for a nacelle hard-over makes a ~1500 rad/s tilt rate and an unphysical gyroscopic impulse.
    bool jam_on_command = false;

    Vec3 wind() const {
        Vec3 u(1, 0, 0);
        if (wind_mean.head<2>().norm() > 0.5) { u = Vec3(wind_mean.x(), wind_mean.y(), 0).normalized(); }
        const Vec3 vv(-u.y(), u.x(), 0.0);
        return wind_mean + turb.x() * u + turb.y() * vv + turb.z() * Vec3::UnitZ();
    }

    void step(const Act &cmd, double dt) {
        const Act x_prev = x;
        if (jam_on_command) {
            Act c = cmd;
            for (const auto &f : stuck) { c(f.first) = f.second; }
            x = dyn.step(x, c, dt);
        } else {
            x = dyn.step(x, cmd, dt);
            for (const auto &f : stuck) { x(f.first) = f.second; }
        }
        tilt_rate = Eigen::Vector2d((x(CHI0) - x_prev(CHI0)) / dt, (x(CHI1) - x_prev(CHI1)) / dt);
        // Turbulence.
        const double airspeed = std::max((v - wind()).norm(), 3.0);
        for (int i = 0; i < 3; ++i) {
            if (turb_sigma(i) <= 0.0) { continue; }
            const double a = std::exp(-dt / (turb_L(i) / airspeed));
            turb(i) = a * turb(i) + turb_sigma(i) * std::sqrt(1 - a * a) * N(rng);
        }
        const Mat3 R = q.toRotationMatrix();
        const Vec3 v_air_b = R.transpose() * (v - wind());
        const Wrench w = totalWrench(m, x, v_air_b, omega);
        const Vec3 Mg = gyroscopicTorque(m, x, tilt_rate, omega);
        a_spf = w.F / m.mass;
        const Vec3 acc = R * a_spf - m.gravity * Vec3::UnitZ() + a_ext;
        const Vec3 wdot = m.inertia.inverse() * (w.M + Mg - omega.cross(m.inertia * omega));
        v += acc * dt;
        p += v * dt;
        omega += wdot * dt;
        const Vec3 th = omega * dt;
        const double ang = th.norm();
        if (ang > 1e-12) { q = q * Eigen::Quaterniond(Eigen::AngleAxisd(ang, th / ang)); }
        q.normalize();
    }
};

struct Meas {
    Vec3 p = Vec3::Zero(), v = Vec3::Zero(), omega = Vec3::Zero(), a_spf = Vec3::Zero(),
         omega_dot = Vec3::Zero();
    Mat3 R = Mat3::Identity();
};

struct SegStats {
    std::string name;
    int n = 0;
    double e2 = 0, eh2 = 0, ev2 = 0, emax = 0, vmax = 0, tilt_sum = 0, tilt_max = -1e9, tilt_min = 1e9;
    double alpha_max = -1e9, power = 0, rx = 0, rz = 0, sat = 0, speed_sum = 0;
    double tv_surf = 0, tv_tilt = 0, tv_rotor = 0;   // total variation of the actuator STATES
};

}  // namespace

int main(int argc, char **argv) {
    const Options o = parse(argc, argv);
    const double dt_sim = 0.001, dt_ctl = 0.01;

    Plant P;
    P.jam_on_command = o.fjam != 0;
    P.m = perturbedPlant(o.plant_seed, &P.dyn, o.cdax);
    P.rng.seed(o.seed);
    P.p = Vec3(0, 0, 30);
    const double wd = o.wind_dir_deg * M_PI / 180.0;
    P.wind_mean = o.wind_speed * Vec3(std::cos(wd), std::sin(wd), 0);
    P.turb_sigma = Vec3(o.turb, o.turb, 0.7 * o.turb);
    const double w_h = std::sqrt(P.m.mass * P.m.gravity / 3.0 / P.m.rotors[0].k);
    P.x.head<3>().setConstant(w_h);

    UnifiedConfig cfg;
    if (g_cthesis) { cfg.model = makeT2ModelThesis(); cfg.dyn = ActuatorDynamics::t2(cfg.model, 0.010); }
    if (g_wing != 1.0 || g_mass != 1.0) { scaleAircraft(cfg.model, g_wing, g_mass); cfg.gains.wing_scla *= g_wing; }
    scaleModel(cfg.model, g_cct, g_ckm, g_cin, g_ccda, g_csurf);
    if (g_ctau_up > 0) { for (int i = 0; i < 3; ++i) { cfg.dyn.tau_up(i) = g_ctau_up; cfg.dyn.tau_down(i) = g_ctau_dn; } }
    cfg.gains.indi_classical = g_iclass != 0;
    cfg.gains.eff_forget = g_eff;
    cfg.gains.eff_theta_fixed = g_theta;
    cfg.gains.lockin = g_lockin != 0;
    cfg.gains.lockin_lag = g_llag != 0;
    cfg.gains.fault_sideslip = o.fslip != 0;
    if (o.dkh >= 0) { cfg.gains.dive_path_heading = o.dkh; }
    if (o.dfw >= 0) { cfg.gains.dive_force_weight = o.dfw; }
    cfg.gains.fault_envelope = o.fband != 0;
    if (o.fenv_m > 0) { cfg.gains.envelope.m_tol = o.fenv_m; }
    cfg.gains.fdi_enable = o.fdi != 0;
    if (o.fdi_thr > 0) { cfg.gains.fdi.threshold = o.fdi_thr; }
    if (o.fdi_iso > 0) { cfg.gains.fdi.isolation = o.fdi_iso; }
    if (o.fdi_sus > 0) { cfg.gains.fdi.suspect = o.fdi_sus; }
    if (o.fdi_wn >= 0) { cfg.gains.fdi.wind_nuisance = o.fdi_wn; }
    if (o.fdi_wad >= 0) { cfg.gains.fdi.wind_airdata = o.fdi_wad != 0; }
    if (o.fdi_an >= 0) { cfg.gains.fdi.aero_nuisance = o.fdi_an; }
    if (o.fdi_lat >= 0) { cfg.gains.fdi.latency_sigma = o.fdi_lat; }
    if (o.fdi_meas >= 0) { cfg.gains.fdi.meas_m_hz = o.fdi_meas; }
    if (o.fdi_mn >= 0) { cfg.gains.fdi.model_nuisance = o.fdi_mn != 0; }
    if (o.fdi_wpl >= 0.0) { cfg.gains.fdi.wind_persist_level = o.fdi_wpl; }
    if (o.fdi_wpc >= 0.0) { cfg.gains.fdi.wind_persist_change = o.fdi_wpc; }
    if (o.fdi_mnk >= 0) { cfg.gains.fdi.sn_k_per_rotor = o.fdi_mnk != 0; }
    {
        auto &f = cfg.gains.fdi;
        double *sg[8] = {&f.sn_k, &f.sn_km, &f.sn_cla, &f.sn_stall, &f.sn_cda, &f.sn_j0, &f.sn_slip, &f.sn_cmq};
        for (int b = 0; b < 8; ++b) { if (o.fdi_mnz & (1 << b)) { *sg[b] = 0.0; } }
    }
    if (o.fdi_mns != 1.0) {
        auto &f = cfg.gains.fdi;
        for (double *v : {&f.sn_k, &f.sn_km, &f.sn_cla, &f.sn_stall, &f.sn_cda, &f.sn_j0, &f.sn_slip, &f.sn_cmq}) { *v *= o.fdi_mns; }
    }
    if (o.fenv_trim >= 0) { cfg.gains.fault_envelope_trim = o.fenv_trim != 0; }
    cfg.gains.fault_eval_budget = o.fbud;
    cfg.gains.fault_map_outward = o.fmapo != 0;
    cfg.gains.fault_joint = o.fjoint; cfg.gains.fault_joint_iters = o.fjit;
    cfg.gains.fault_joint_v_lo = o.fjvlo; cfg.gains.fault_joint_v_hi = o.fjvhi;
    cfg.gains.fault_tau = o.ftau; cfg.gains.fault_slew = o.fslew * M_PI / 180.0;
    cfg.gains.fault_trim_stagnation = o.fstag;
    if (o.fdi_fiso >= 0) { cfg.gains.fdi.factor_on_isolation = o.fdi_fiso != 0; }
    if (o.fdi_trend >= 0) { cfg.gains.fdi.baseline_trend = o.fdi_trend != 0; }
    if (o.fdi_sb >= 0) { cfg.gains.fdi.scale_baseline = o.fdi_sb != 0; }
    if (o.fdi_piso >= 0) { cfg.gains.fdi.param_isolation = o.fdi_piso != 0; }
    if (o.fdi_pres_loss >= 0) { cfg.gains.fdi.param_res_loss = o.fdi_pres_loss; }
    if (o.fdi_win > 0) { cfg.gains.fdi.window = o.fdi_win; }
    cfg.gains.dither_amp *= g_dith;
    if (g_ltau > 0) { cfg.gains.lockin_tau = g_ltau; }
    cfg.gains.dob_alpha_max *= g_dobsc; cfg.gains.dob_force_max *= g_dobsc;
    if (g_effmax > 0) { cfg.gains.eff_theta_max = g_effmax; }
    if (g_effexc >= 0) { cfg.gains.eff_excite = g_effexc; }
    if (g_effhp > 0) { cfg.gains.eff_hp_hz = g_effhp; }
    if (g_nobound) { cfg.gains.dob_force_max = 1e6; cfg.gains.dob_alpha_max *= 1e6; }
    cfg.dt = dt_ctl;
    cfg.state_delay = o.cdelay >= 0 ? o.cdelay : 0.010 * o.sdelay;   // the odometry delay below
    cfg.direct_force = o.direct;
    cfg.config.reserve_enable = o.reserve;
    cfg.alloc.coupled_ailerons = o.ail_coupled != 0;
    if (o.wmz >= 0.0) { cfg.alloc.wrench(5) = o.wmz; }
    if (o.tdob >= 0.0) { cfg.gains.torque_dob_hz = o.tdob; }
    if (o.fdob >= 0.0) { cfg.gains.force_dob_hz = o.fdob; }
    cfg.alloc.reg *= o.regk;
    if (o.direct_hz >= 0.0) { cfg.gains.direct_hz = o.direct_hz; }
    if (o.rmax >= 0) { cfg.config.reserve_max = o.rmax; }
    if (o.rmin >= 0) { cfg.config.reserve_min = o.rmin; }
    if (o.hb >= 0) { cfg.gains.handback_tau = o.hb; }
    cfg.gains.wing_q_lo = o.wqlo; cfg.gains.wing_q_hi = o.wqhi; cfg.gains.wing_z_hz = o.wzhz;
    if (o.wmode >= 0) { cfg.gains.wing_mode = o.wmode; }
    if (o.wfz >= 0) { cfg.gains.wing_fz_weight = o.wfz; }
    if (o.wtreg >= 0) { cfg.gains.wing_tilt_reg = o.wtreg; }
    if (o.wfzsat >= 0) { cfg.gains.wing_fz_sat = o.wfzsat; }
    if (o.wkeep >= 0) { cfg.gains.wing_lift_keep = o.wkeep; }
    cfg.gains.wing_gust_lo = o.wglo; cfg.gains.wing_gust_hi = o.wghi;
    cfg.gains.wing_hb_tau = o.whb; cfg.gains.wing_pitch_bw = o.wpbw;
    if (o.wbeta >= 0) { cfg.config.w_beta = o.wbeta; }
    if (o.walpha >= 0) { cfg.config.w_alpha = o.walpha; }
    if (o.yfade >= 0) { cfg.config.yaw_margin_fade_q = o.yfade; }
    if (o.bspeed >= 0) { cfg.config.beta_speed = o.bspeed; }
    if (o.coordp >= 0) { cfg.config.coordinated_pricing = o.coordp != 0; }
    if (o.ydec >= 0) { cfg.config.yaw_decouple = o.ydec != 0; }
    if (o.lplan >= 0) { cfg.config.level_on_plan = o.lplan != 0; }
    if (o.ydd >= 0) { cfg.config.yaw_decouple_decel = o.ydd; }
    if (o.ydh >= 0) { cfg.config.yaw_decouple_hold = o.ydh; }
    if (o.yds >= 0) { cfg.config.yaw_decouple_speed = o.yds; }
    if (o.qw >= 0) { cfg.air.q_wind_xy = o.qw; }
    if (o.qwz >= 0) { cfg.air.q_wind_z = o.qwz; }
    if (o.p0w >= 0) { cfg.air.p0_xy = o.p0w; }
    if (o.ebias >= 0) { cfg.air.estimate_bias = o.ebias != 0; }
    if (o.ekt >= 0) { cfg.air.estimate_thrust_scale = o.ekt != 0; }
    if (o.tcov > 0) { cfg.air.tau_cov = o.tcov; }
    if (o.twlow >= 0) { cfg.air.tau_wlow = o.twlow; }
    if (o.afrz >= 0) { cfg.air.a_freeze = o.afrz; }
    if (o.rrec >= 0) { cfg.air.reject_recovery_s = o.rrec; }
    if (o.drel >= 0) { cfg.config.reserve_decel_release = o.drel; }
    if (o.tmean > 0) { cfg.air.tau_mean = o.tmean; }
    if (o.p0kt >= 0) { cfg.air.p0_kt = o.p0kt; }
    if (o.p0b >= 0) { cfg.air.p0_bias = o.p0b; }
    if (o.rz >= 0) { cfg.air.r_force_z = o.rz; }
    if (o.qb >= 0) { cfg.air.q_bias = o.qb; }
    if (o.wrate >= 0) { cfg.air.wind_rate_max = o.wrate; }
    if (o.tauwxy >= 0) { cfg.air.tau_wxy = o.tauwxy; }
    if (o.gdob >= 0) { cfg.gains.gust_from_dob = o.gdob != 0; }
    if (o.gstate >= 0) { cfg.air.gust_state = o.gstate != 0; }
    if (o.gdev >= 0) { cfg.air.gust_dev_max = o.gdev; }
    if (o.trate >= 0) { cfg.air.trend_rate_max = o.trate; }
    if (o.rk >= 0) { cfg.config.reserve_k = o.rk; }
    if (o.hm >= 0) { cfg.headroom.mode = o.hm; }
    if (o.hscore >= 0) { cfg.headroom.score = o.hscore; }
    if (o.hrate >= 0) { cfg.headroom.margin_rate_max = o.hrate; }
    if (o.tbud >= 0) { cfg.config.margin_attitude_budget = o.tbud * M_PI / 180.0; }
    if (o.wtrust >= 0) { cfg.config.w_trust = o.wtrust; }
    if (o.heps > 0) { cfg.headroom.eps = o.heps; }
    if (o.hgam >= 0) { cfg.headroom.gamma = o.hgam; }
    if (o.htau > 0) { cfg.headroom.tau_cov = o.htau; }
    if (o.hkmax > 0) { cfg.headroom.kappa_max = o.hkmax; }
    if (o.hkmin >= 0) { cfg.headroom.kappa_min = o.hkmin; }
    if (!o.hscale.empty()) {
        auto &hs = cfg.headroom.scale;
        if (std::sscanf(o.hscale.c_str(), "%lf,%lf,%lf", &hs[0], &hs[1], &hs[2]) != 3) { std::fprintf(stderr, "hscale\n"); return 1; }
    }
    if (o.hcent >= 0) { cfg.headroom.centered = o.hcent != 0; }
    if (cfg.headroom.mode > 0 && cfg.headroom.mode != 3) { cfg.config.reserve_enable = false; }
    if (o.tailres >= 0) { cfg.gains.tail_reserve_n = o.tailres; }
    if (!o.wv.empty()) {
        std::string t = o.wv; for (auto &ch : t) { if (ch == ',') ch = ' '; }
        std::sscanf(t.c_str(), "%lf %lf %lf %lf %lf %lf", &cfg.alloc.wrench(0), &cfg.alloc.wrench(1), &cfg.alloc.wrench(2),
                    &cfg.alloc.wrench(3), &cfg.alloc.wrench(4), &cfg.alloc.wrench(5));
    }
    if (o.mv_rot >= 0) { cfg.alloc.move.head<3>().setConstant(o.mv_rot); }
    if (o.mv_tilt >= 0) { cfg.alloc.move(CHI0) = cfg.alloc.move(CHI1) = o.mv_tilt; }
    if (o.mv_srf >= 0) { cfg.alloc.move.tail<4>().setConstant(o.mv_srf); }
    if (o.cdax >= 0.0) { cfg.model.cdA.x() = o.cdax; }
    if (o.att >= 0) { cfg.gains.att_law = o.att; }
    if (o.trans >= 0) { cfg.gains.trans_law = o.trans; }
    if (o.k1r >= 0) { cfg.gains.k1_R *= o.k1r; }
    if (o.k2r >= 0) { cfg.gains.k2_R *= o.k2r; }
    if (o.klin >= 0) { cfg.gains.k_lin *= o.klin; }
    if (o.andi >= 0) { cfg.alloc.invert_dynamics = o.andi != 0; }
    if (o.aiters >= 0) { cfg.alloc.iterations = o.aiters; }
    if (o.citers >= 0) { cfg.config.iterations = o.citers; }
    if (o.closure >= 0) { cfg.gains.closure_tau = o.closure; }
    if (o.cadelay >= 0) { cfg.act_delay = o.cadelay * 1e-3; }
    cfg.sync_age_ref = o.sync * 1e-3;
    cfg.att_predict_ref = o.apred < 0.0 ? -1.0 : o.apred * 1e-3;
    if (o.kr >= 0) { cfg.gains.K_R *= o.kr; }
    if (o.lam >= 0) { cfg.gains.lambda *= o.lam; }
    if (o.lamz >= 0) { cfg.gains.lambda(2) *= o.lamz; }
    if (o.rel >= 0) { cfg.air.release_hold_s = o.rel; }
    if (o.k1s >= 0) { cfg.gains.k1 *= o.k1s; }
    if (o.k2s >= 0) { cfg.gains.k2 *= o.k2s; }
    if (o.kw >= 0) { cfg.gains.K_W *= o.kw; }
    if (o.cin >= 0) { cfg.gains.config_input_hz = o.cin; }
    if (o.wrefhz >= 0) { cfg.gains.omega_ref_hz = o.wrefhz; }
    if (o.joint >= 0) { cfg.config.joint = o.joint != 0; }
    if (o.jtb >= 0) { cfg.config.joint_moment_bias = o.jtb != 0; }
    if (o.jit_iters >= 0) { cfg.config.joint_iterations = o.jit_iters; }
    if (o.jwf >= 0) { cfg.config.w_joint_force = o.jwf; }
    if (o.jwm >= 0) { cfg.config.w_joint_moment = o.jwm; }
    if (o.jmv >= 0) { cfg.config.w_joint_move = o.jmv; }
    UnifiedController C;
    C.configure(cfg);
    C.setHeadingWeight(o.heading_w);
    IndiNcaController B;
    IndiNcaGains bud_gains[2];   // the translational law each controller flies: [0] ours, [1] the baseline's
    {
        IndiNcaGains bg;
        if (o.bkp > 0) { bg.kp_pos *= o.bkp; }
        if (o.bkv > 0) { bg.kv_lin *= o.bkv; }
        if (o.batt > 0) { bg.k_att *= o.batt; }
        if (o.brate > 0) { bg.k_rate *= o.brate; }
        if (o.bwn > 0) { bg.filt_wn = o.bwn; }
        if (o.bgam > 0) { bg.gamma = o.bgam; }
        if (o.bwang > 0) { bg.w_ang = o.bwang; }
        if (o.bamax > 0) { bg.a_max *= o.bamax; }
        if (o.bkpsi > 0) { bg.k_psi = o.bkpsi; }
        if (o.bit > 0) { bg.iterations = static_cast<int>(o.bit); }
        if (o.btilt >= 0) { bg.w_tilt = o.btilt; }
        if (o.btpref >= 0) { bg.tilt_pref = o.btpref * M_PI / 180.0; }
        if (o.batw >= 0) { bg.w_att = o.batw; }
        if (o.balpha > 0) { bg.alpha_max = o.balpha * M_PI / 180.0; }
        if (o.brmax >= 0) { bg.r_max = o.brmax * M_PI / 180.0; }
        if (o.bdelay >= 0) { bg.act_delay = o.bdelay * 1e-3; }
        if (o.bkvs >= 0) { bg.kv_sched = o.bkvs; }
        if (o.bdtilt >= 0) { bg.w_dtilt = o.bdtilt; }
        if (o.bsta) {
            bg.outer_sta = true;
            bg.sta_lambda = cfg.gains.lambda; bg.sta_k1 = cfg.gains.k1; bg.sta_k2 = cfg.gains.k2;
            bg.sta_beta = cfg.gains.beta; bg.sta_w_limit = cfg.gains.sta_w_limit; bg.sta_accel_max = cfg.gains.accel_max;
            if (o.bslam > 0) { bg.sta_lambda.head<2>() *= o.bslam; }
            if (o.bslamz > 0) { bg.sta_lambda(2) *= o.bslamz; }
            if (o.bsk1 > 0) { bg.sta_k1.head<2>() *= o.bsk1; }
            if (o.bsk2 > 0) { bg.sta_k2.head<2>() *= o.bsk2; }
            bg.sta_heading_clamp = o.bhclamp != 0;
        }
        if (o.bhr) {   // our calibrated headroom, the calibrated arm's settings
            bg.hr.mode = 2; bg.hr.eps = 0.01; bg.hr.kappa_min = 2.33; bg.hr.score = 1;
        }
        if (o.bhrw >= 0) { bg.hr_weight = o.bhrw; }
        bg.cascaded = o.bcasc;   // the cascaded allocation (Mancinelli, Voss and Smeur 2025)
        bg.ftc_weights = o.bftw != 0;
        bg.cas_plan_hz = o.bcin;
        bg.att_ff_hz = o.bffhz; bg.ang_filt_hz = o.bangf; bg.inv_tau = o.binv * 1e-3;
        bud_gains[1] = bg;
        if (o.bhrhz > 0) { bg.hr_plan_hz = o.bhrhz; }
        B.configure(cfg.model, cfg.dyn, cfg.air, bg, cfg.dt);
        B.setStateDelay(cfg.state_delay);
    }
    MpcBaselineController M;
    {
        MpcGains mg;
        if (o.mkpos > 0) { mg.k_pos *= o.mkpos; }
        if (o.mkpa > 0) { mg.kp_att *= o.mkpa; }
        if (o.mkpr > 0) { mg.kp_rate *= o.mkpr; }
        if (o.mkdr > 0) { mg.kd_rate *= o.mkdr; }
        if (o.mtau > 0) { mg.tau_att *= o.mtau; }
        if (o.mtauy > 0) { mg.tau_yaw *= o.mtauy; }
        if (o.mqv > 0) { mg.q_v *= o.mqv; }
        if (o.mqatt > 0) { mg.q_att *= o.mqatt; }
        if (o.mqrate > 0) { mg.q_rate *= o.mqrate; }
        if (o.mrth > 0) { mg.r_thrust *= o.mrth; }
        if (o.mrtr > 0) { mg.r_tilt_rate *= o.mrtr; }
        if (o.mrsp > 0) { mg.r_sp *= o.mrsp; }
        if (o.msoft > 0) { mg.w_soft *= o.msoft; }
        if (o.mvsoft > 0) { mg.v_soft *= o.mvsoft; }
        if (o.mit > 0) { mg.iterations = static_cast<int>(o.mit); }
        if (o.malam > 0) { mg.alloc_lambda *= o.malam; }
        if (o.mastep > 0) { mg.alloc_step *= o.mastep; }
        if (o.mqm > 0) { mg.q_m *= o.mqm; }
        mg.alloc_ours = o.malloc_ours != 0;
        mg.alloc_pref_tilt = o.mpref != 0;
        M.configure(cfg.model, cfg.dyn, cfg.air, mg, cfg.dt);
        M.setStateDelay(cfg.state_delay);
    }
    auto windEst = [&]() {
        return o.law == 2 ? Vec3(M.airData().wind()) : o.law == 1 ? Vec3(B.airData().wind()) : Vec3(C.airData().wind());
    };

    // takeoff > 0: the SITL prefix (climb takeoff m at 1.5 m/s, settle, then the
    // scenario) -- the long hover in which the wind estimate can settle wrongly.
    const EnvelopeTrajectory traj = EnvelopeTrajectory::scenario(o.scenario, P.p, o.takeoff);
    const double T = traj.duration();
    ReferenceGovernor G;
    {
        GovernorConfig gc;
        gc.enable = o.gov != 0;
        if (o.gdb >= 0) { gc.deadband = o.gdb; }
        if (o.gspan > 0) { gc.span = o.gspan; }
        if (o.gvmax >= 0) { gc.v_air_max = o.gvmax; }
        if (o.gkmin > 0) { gc.kappa_min = o.gkmin; }
        if (o.gkmax > 0) { gc.kappa_max = o.gkmax; }
        if (o.gfeas >= 0) { gc.feas_tau = o.gfeas; }
        if (o.gleak > 0) { gc.feas_leak = o.gleak; }
        if (o.gcmax > 0) { gc.feas_c_max = o.gcmax; }
        gc.protect = o.fprot != 0;
        gc.dive = o.fdive != 0;
        if (o.dhf >= 0) { gc.dive_height_factor = o.dhf; }
        gc.floor_margin = cfg.gains.fault_speed_margin;
        if (o.dfwd >= 0) { gc.dive_fwd = o.dfwd; }
        if (o.ddown >= 0) { gc.dive_down = o.ddown; }
        if (o.dexa > 0) { gc.dive_exit_accel = o.dexa; }
        if (o.dpit >= 0) { gc.dive_pitch = o.dpit * M_PI / 180.0; }
        if (o.dalp > -90) { gc.dive_alpha = o.dalp * M_PI / 180.0; }
        if (o.drate > 0) { gc.dive_rate = o.drate; }
        if (o.dspd > 0) { gc.dive_speed = o.dspd; }
        if (o.dlift > 0) { gc.dive_lift = o.dlift; }
        G.configure(gc);
    }
    // The planned PATH (geometry only), for the path error every arm is scored on.
    std::vector<Vec3> path;
    for (double s = 0.0; s <= T; s += 0.02) { path.push_back(traj.at(s).p); }
    double path_e2 = 0.0, path_emax = 0.0, kappa_min_seen = 1.0; int path_n = 0;
    auto pathError = [&](const Vec3 &q, double tau) {
        const int c = static_cast<int>(tau / 0.02);
        const int lo = std::max(0, c - 500), hi = std::min(static_cast<int>(path.size()) - 1, c + 500);
        double best = 1e18;
        for (int i = lo; i < hi; ++i) {
            const Vec3 a = path[i], b = path[i + 1], ab = b - a;
            const double L2 = ab.squaredNorm();
            const double x = L2 > 1e-12 ? std::clamp((q - a).dot(ab) / L2, 0.0, 1.0) : 0.0;
            best = std::min(best, (a + x * ab - q).squaredNorm());
        }
        return std::sqrt(best);
    };
    auto pathErrorH = [&](const Vec3 &q, double tau) {   // horizontal distance to the path
        const int c = static_cast<int>(tau / 0.02);
        const int lo = std::max(0, c - 500), hi = std::min(static_cast<int>(path.size()) - 1, c + 500);
        double best = 1e18;
        const Eigen::Vector2d q2 = q.head<2>();
        for (int i = lo; i < hi; ++i) {
            const Eigen::Vector2d a = path[i].head<2>(), ab = path[i + 1].head<2>() - a;
            const double L2 = ab.squaredNorm();
            const double x = L2 > 1e-12 ? std::clamp((q2 - a).dot(ab) / L2, 0.0, 1.0) : 0.0;
            best = std::min(best, (a + x * ab - q2).squaredNorm());
        }
        return std::sqrt(best);
    };
    double pf_h2 = 0.0, pf_hmax = 0.0, yield_max = 0.0, z_fault = std::nan(""), drop_max = 0.0, end_vair = 0.0, end_vz = 0.0, end_up = 1.0, pf_t2 = 0.0, pf_tmax = 0.0, t_protect = 1e9;
    int dive_seen = 0;
    const double T_end = o.gov ? 2.5 * T : T;
    double t_done = T;

    // Measurement chain.
    std::mt19937 nrng(o.seed + 101);
    std::normal_distribution<double> N(0.0, 1.0);
    auto n3 = [&](double s) { return Vec3(s * N(nrng), s * N(nrng), s * N(nrng)); };
    std::deque<Meas> delay;
    unified::VelocityDebias debias_f(o.debias ? 1.0 : 0.0);
    struct Pending { double ts, td; Meas m; };
    std::deque<Pending> pend;
    Meas last_meas; double last_ts = -1.0, last_td = -1.0;
    std::uniform_real_distribution<double> U(0.004, 0.013);
    int k_odo = 7;   // odometry phase: 3 ms after the control tick
    Vec3 gyro_prev = Vec3::Zero(), wdot_f = Vec3::Zero(), wdot_f2 = Vec3::Zero();
    const double a30 = 1.0 - std::exp(-dt_sim * 2 * M_PI * (std::getenv("USIM_WDOT_HZ") ? std::atof(std::getenv("USIM_WDOT_HZ")) : 30.0));   // test only: the gyro-derivative filter

    std::vector<double> plan_rate; double plan_lag2 = 0.0; long plan_n = 0; Vec3 plan_last = Vec3::Zero();
    FILE *csv = o.csv.empty() ? nullptr : std::fopen(o.csv.c_str(), "w");
    FILE *trc = o.trace.empty() ? nullptr : std::fopen(o.trace.c_str(), "w");
    if (trc) {
        std::fprintf(trc, "t,x,y,z,xr,yr,zr,vxr,vyr,vzr,airspeed,floor,ceiling,fault_mode,stat,n_decl,"
                          "w0,w1,w2,chi0,chi1,ail,elev,rud,roll,pitch,yaw\n");
    }
    FILE *imu = o.imudump.empty() ? nullptr : std::fopen(o.imudump.c_str(), "w");
    if (imu) { std::fprintf(imu, "t,gx,gy,gz,dx,dy,dz,ax,ay,az,vx,vy,vz,px,py,pz\n"); }
    if (csv) {
        std::fprintf(csv, "t,seg,x,y,z,xr,yr,zr,vx,vy,vz,vxr,vyr,vzr,roll,pitch,yaw,roll_d,pitch_d,yaw_d,"
                          "w0,w1,w2,chi0,chi1,ail_l,ail_r,elev,rud,airspeed,alpha,beta,"
                          "wind_x,wind_y,wind_z,west_x,west_y,west_z,rx,rz,fpx,fpy,fpz,gx,gz,sat,mz,ymargin,hw,fcx,fcy,fcz,fdx,fdy,fdz,tdz,hoff,frx,fry,frz,rsx,rsy,rsz,rmx,rmy,rmz,sx,sy,sz,wsx,wsy,wsz,Pxx,Pzz,Sxx,Szz,bx,by,bz,kt,hmu,hmb,hmm,hku,hkb,hkm,hviol,hok,kap,gc,fix,fiy,fiz,rmsat,gwe\n");
    }

    // ---- Force-error budget ----
    // T1 not allocated, T2 attitude not there, T3 actuators not there, T4 disturbance not known; [4] T1+T2, [5] the sum of the
    // five terms; [6] T5, state not known: the demand made minus what the same law asks on the true state, at every instant.
    struct Budget {
        enum { K = 8 };                        // six signals through the arm's own law, [6] the sum through the other arm's, [7] T5
        Vec3 T[7];                             // [m/s^2], world
        Vec3 p_r = Vec3::Zero(), v_r = Vec3::Zero(), a_r = Vec3::Zero(), w_true = Vec3::Zero();
        double h = 0.0;                        // time since the control cycle [s]
        Vec3 e[K], ev[K], w[K];                // position error each one makes alone
        double t2[7] = {0}, p2[K] = {0}, pp2[K] = {0}, act2 = 0, actp2 = 0, diff2 = 0;
        long n = 0;
        bool on = false;
        Vec3 a_cmd = Vec3::Zero(), F_req = Vec3::Zero(), wind = Vec3::Zero(), u_dir = Vec3::Zero();
        Act u = Act::Zero();
        Mat3 Rs = Mat3::Identity();
    } bu;
    for (int k = 0; k < 7; ++k) { bu.T[k].setZero(); }
    for (int k = 0; k < Budget::K; ++k) { bu.e[k].setZero(); bu.ev[k].setZero(); bu.w[k].setZero(); }
    bud_gains[0].sta_lambda = cfg.gains.lambda; bud_gains[0].sta_k1 = cfg.gains.k1; bud_gains[0].sta_k2 = cfg.gains.k2;
    bud_gains[0].sta_beta = cfg.gains.beta; bud_gains[0].sta_w_limit = cfg.gains.sta_w_limit;
    const bool budget = o.bud != 0 || o.canc != 0;
    FILE *bcsv = o.budcsv.empty() ? nullptr : std::fopen(o.budcsv.c_str(), "w");
    if (bcsv) {
        std::fprintf(bcsv, "t,seg,vref,airspeed");
        for (const char *n : {"t1", "t2", "t3", "t4", "t12", "sum"}) { std::fprintf(bcsv, ",%s_a,%s_c,%s_z", n, n, n); }
        for (const char *n : {"t1", "t2", "t3", "t4", "t12", "sum", "sumx", "t5"}) { std::fprintf(bcsv, ",e_%s_a,e_%s_c,e_%s_z", n, n, n); }
        std::fprintf(bcsv, ",e_a,e_c,e_z\n");
    }
    // along the horizontal reference velocity, across it, up (world axes below 0.5 m/s)
    auto pathFrame = [&](const Vec3 &a) {
        const Vec3 &d = bu.u_dir;
        return d.norm() < 0.5 ? a : Vec3(a.dot(d), a.y() * d.x() - a.x() * d.y(), a.z());
    };
    auto budgetStep = [&]() {   // at the plant's rate, on the state just reached
        if (!bu.on) { return; }
        const VehicleModel &mc = cfg.model;
        const Mat3 R = P.q.toRotationMatrix();
        const Vec3 va = P.v - bu.wind, g3 = mc.gravity * Vec3::UnitZ();
        auto Fm = [&](const Act &u, const Mat3 &Rx) { return Vec3(Rx * totalWrench(mc, u, Rx.transpose() * va, P.omega).F); };
        const Vec3 f1 = Fm(bu.u, bu.Rs), f2 = Fm(bu.u, R), f3 = Fm(P.x, R), Fd = mc.mass * (bu.a_cmd + g3) - bu.F_req;
        bu.T[0] = (f1 - bu.F_req) / mc.mass;
        bu.T[1] = (f2 - f1) / mc.mass;
        bu.T[2] = (f3 - f2) / mc.mass;
        bu.T[3] = R * P.a_spf - (f3 + Fd) / mc.mass;
        {   // T5: the law on the true state, with an integral state of its own
            bu.h += dt_sim;
            const IndiNcaGains &G1 = bud_gains[o.law == 1 ? 1 : 0];
            px4_offboard::StaGains sg;
            sg.k1 = G1.sta_k1; sg.k2 = G1.sta_k2; sg.beta = G1.sta_beta;
            const Vec3 et = P.p - (bu.p_r + bu.v_r * bu.h + 0.5 * bu.a_r * bu.h * bu.h), ev = P.v - (bu.v_r + bu.a_r * bu.h);
            const Vec3 al = bu.a_r - G1.sta_lambda.cwiseProduct(ev) +
                            px4_offboard::staReachingStep(ev + G1.sta_lambda.cwiseProduct(et), bu.w_true, sg, G1.sta_w_limit, false, dt_sim);
            bu.T[6] = bu.a_cmd - al;
        }
        P.a_ext.setZero();
        for (const int k : {0, 1, 2, 3, 6}) {   // bit 16 for T5
            if (o.canc & (k == 6 ? 16 : 1 << k)) { P.a_ext -= bu.T[k]; bu.T[k].setZero(); }
        }
        bu.T[4] = bu.T[0] + bu.T[1];
        bu.T[5] = bu.T[4] + bu.T[2] + bu.T[3] + bu.T[6];
        for (int k = 0; k < Budget::K; ++k) {
            const IndiNcaGains &G1 = bud_gains[(o.law == 1) != (k == 6) ? 1 : 0];
            px4_offboard::StaGains sg;
            sg.k1 = G1.sta_k1; sg.k2 = G1.sta_k2; sg.beta = G1.sta_beta;
            const Vec3 s = bu.ev[k] + G1.sta_lambda.cwiseProduct(bu.e[k]);
            const Vec3 a = px4_offboard::staReachingStep(s, bu.w[k], sg, G1.sta_w_limit, false, dt_sim) -
                           G1.sta_lambda.cwiseProduct(bu.ev[k]) + bu.T[k < 6 ? k : k == 6 ? 5 : 6];
            bu.ev[k] += a * dt_sim;
            bu.e[k] += bu.ev[k] * dt_sim;
        }
    };

    std::map<int, SegStats> stats;
    std::vector<double> ctl_us;
    long fault_evals_max = 0;   // the most fault-mode trim evaluations in one cycle
    std::vector<double> ages_ms;   // IMU sample age at each control cycle (jit only)
    std::map<int, int> sat_bits;
    Act cmd = P.x;
    std::deque<Act> cmd_hist;   // actuator transport delay (adelay)
    Act x_last = P.x;
    bool failed = false;
    double fail_t = -1;
    std::vector<FaultSpec> faults = parseFaults(o.fault);
    double t_fault = 1e9, pf_e2 = 0.0, pf_emax = 0.0; int pf_n = 0;
    for (const auto &f : faults) { t_fault = std::min(t_fault, f.t); }
    int k_ctl = 0;
    bool map_printed = false;
    double fdi_pre_max = 0.0; int fdi_pre_h = -1; size_t fdi_reported = 0, fdi_revised = 0; int fdi_dbg_last = -1, fdi_dump_last = -1;
    double t_infeasible = 1e9, low_since = -1.0;
    for (double t = 0.0; t < T_end; t += dt_sim) {
        if (o.gov && G.tau() >= T - 1e-9) { t_done = t; break; }
        cmd_hist.push_back(cmd);
        while (cmd_hist.size() > static_cast<size_t>(std::lround(o.adelay * 1e-3 / dt_sim)) + 1) { cmd_hist.pop_front(); }
        for (auto &f : faults) {
            if (f.applied || t < f.t) { continue; }
            f.applied = true;
            if (f.kind == "loss") {
                const double keep = f.has_value ? f.value : 0.0;
                P.m.rotors[f.act].k *= keep;            // a damaged propeller loses its in-plane drag too
                P.m.rotors[f.act].drag_coef *= keep;
                P.m.rotors[f.act].roll_coef *= keep;
                f.plant_value = keep;
            } else {
                const double v = !f.has_value ? P.x(f.act) : (f.act <= W2 ? f.value : f.value * M_PI / 180.0);
                P.stuck.push_back({f.act, v});
                f.plant_value = v;
            }
            std::printf("  fault: %s on actuator %d at t=%.2f s%s, value %.4f, true airspeed %.1f m/s\n", f.kind.c_str(), f.act, t,
                        (f.kind == "stuck" && !f.has_value) ? " (at its current value)" : "", f.plant_value,
                        (P.v - P.wind()).norm());
        }
        for (auto &f : faults) {   // a perfect detector: the true fault, ffdi seconds late
            if (!f.applied || f.told || o.ffdi < 0.0 || t < f.t + o.ffdi) { continue; }
            f.told = true;
            if (o.law == 1) {
                if (f.kind == "loss") { B.setRotorEffectiveness(f.act, f.plant_value); }
                else { B.setActuatorStuck(f.act, f.plant_value); }
            } else if (f.kind == "loss") { C.setRotorEffectiveness(f.act, f.plant_value); }
            else { C.setActuatorStuck(f.act, f.plant_value); }
            std::printf("  controller told: %s on actuator %d at t=%.2f s\n", f.kind.c_str(), f.act, t);
        }
        if (o.law == 0 && C.faultMode() && std::fmod(t + 1e-9, 0.25) < dt_sim) {
            const FaultTrim::Result &tr = C.faultTrim();
            if (std::getenv("USIM_TRIM_DEBUG")) {
                std::printf("  trim t=%.2f ok=%d fres=%.2f mres=%.3f chi=%.0f/%.0f w=%.0f/%.0f/%.0f slip=%.1f\n", t, tr.ok ? 1 : 0,
                            tr.fres, tr.mres, tr.z(3) * 57.3, tr.z(4) * 57.3, tr.z(0), tr.z(1), tr.z(2), tr.z(10) * 57.3);
            }
            if (std::getenv("USIM_FAULT_TRACE")) {   // test only: what the faulted aircraft and the sector do
                const auto &dg = C.diagnostics();
                const auto &cd = C.configDiagnostics();
                const Vec3 eu = unified::ConfigSolver::euler(P.q.toRotationMatrix());
                std::printf("  trace t=%.2f V %.1f z %.1f roll %.0f pitch %.0f chi %.0f/%.0f w %.0f/%.0f/%.0f band %.0f..%.0f "
                            "Fp dir %.0f |Fp| %.1f infeas %.1f floor %.1f\n", t, (P.v - P.wind()).norm(), P.p.z(),
                            eu(0) * 57.3, eu(1) * 57.3, P.x(3) * 57.3, P.x(4) * 57.3, P.x(0), P.x(1), P.x(2),
                            dg.tilt_band(0) * 57.3, dg.tilt_band(1) * 57.3, std::atan2(cd.F_p.x(), cd.F_p.z()) * 57.3,
                            cd.F_p.norm(), cd.F_infeasible.norm(), C.faultAirspeedFloor());
            }
        }
        P.step(cmd_hist.front(), dt_sim);
        if (budget) { budgetStep(); }
        // PX4-style angular acceleration: differentiate the gyro, 2x 30 Hz low-pass.
        const Vec3 gyro = P.omega + n3(0.003 * o.noise * o.nz_gyro);
        wdot_f += a30 * ((gyro - gyro_prev) / dt_sim - wdot_f);
        wdot_f2 += a30 * (wdot_f - wdot_f2);
        gyro_prev = gyro;

        auto sample = [&]() {
            Meas mm;
            mm.p = P.p + n3(0.01 * o.noise * o.nz_pos);
            mm.v = P.v + n3(0.02 * o.noise * o.nz_vel) + Vec3(0.0, 0.0, o.vbias);
            mm.R = P.q.toRotationMatrix() * Eigen::AngleAxisd(0.003 * o.noise * o.nz_att * N(nrng), Vec3::UnitX()).toRotationMatrix();
            mm.omega = gyro;
            mm.a_spf = P.a_spf + n3(0.3 * o.noise * o.nz_acc);
            mm.omega_dot = wdot_f2;
            return mm;
        };
        if (o.jit && ++k_odo >= 10) {   // PX4 publishes at 100 Hz, unsynchronised with the node's timer
            k_odo = 0;
            const double extra = (o.lb_dur > 0.0 && t >= o.lb_t0 && t < o.lb_t0 + o.lb_dur) ? o.lb_extra : 0.0;
            last_td = std::max(last_td, t + U(nrng) + extra);   // DDS delivers in order
            pend.push_back({t, last_td, sample()});
        }
        if (++k_ctl < 10) { continue; }
        k_ctl = 0;
        if (o.jit) {
            while (!pend.empty() && pend.front().td <= t + 1e-9) { last_meas = pend.front().m; last_ts = pend.front().ts; pend.pop_front(); }
            if (last_ts < 0.0) { continue; }
            if (o.mdelay) { C.setStateDelay(t - last_ts); B.setStateDelay(t - last_ts); M.setStateDelay(t - last_ts); }
            C.setMeasurementAge(t - last_ts);
            ages_ms.push_back(1e3 * (t - last_ts));
        }
        Meas mm;
        mm.p = P.p + n3(0.01 * o.noise * o.nz_pos);
        mm.v = P.v + n3(0.02 * o.noise * o.nz_vel);
        mm.R = P.q.toRotationMatrix() * Eigen::AngleAxisd(0.003 * o.noise * o.nz_att * N(nrng), Vec3::UnitX()).toRotationMatrix();
        mm.omega = gyro;
        mm.a_spf = P.a_spf + n3(0.3 * o.noise * o.nz_acc);
        mm.omega_dot = wdot_f2;
        if (o.jit) { mm = last_meas; delay.push_back(mm); } else { delay.push_back(mm); }
        if (!o.jit && delay.size() < static_cast<size_t>(o.sdelay) + 1) { continue; }
        const Meas d = delay.front();
        delay.pop_front();
        if (imu) {
            std::fprintf(imu, "%.4f,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n", t,
                         d.omega.x(), d.omega.y(), d.omega.z(), d.omega_dot.x(), d.omega_dot.y(), d.omega_dot.z(),
                         d.a_spf.x(), d.a_spf.y(), d.a_spf.z(), d.v.x(), d.v.y(), d.v.z(), d.p.x(), d.p.y(), d.p.z());
        }

        if (o.law != 1 && C.faultMapComplete() && !map_printed) {
            map_printed = true;
            std::string ms;
            for (char c : C.faultMap()) { ms += (c == 2) ? 'o' : (c == 1 ? 's' : 'x'); }
            std::printf("  fault map 0..%.0f m/s: %s  floor %.1f m/s, ceiling %.1f m/s (t=%.2f s)\n",
                        cfg.gains.fault_map_vmax, ms.c_str(), C.faultAirspeedFloor(), C.faultAirspeedCeiling(), t);
        }
        const double t_dbg = std::getenv("USIM_FDI_T0") ? std::atof(std::getenv("USIM_FDI_T0")) : t_fault;   // debug window start
        const bool fine = std::getenv("USIM_FDI_FINE") != nullptr;   // every control cycle over [t0 - 0.03, t0 + 0.15]
        if (o.fdi && o.law != 1 && std::getenv("USIM_FDI_DEBUG") && t > t_dbg - (fine ? 0.03 : 0.2) && t < t_dbg + (fine ? 0.15 : 3.0) &&
            (fine ? static_cast<int>(t * 100) != fdi_dbg_last : static_cast<int>(t * 10) != fdi_dbg_last)) {
            fdi_dbg_last = fine ? static_cast<int>(t * 100) : static_cast<int>(t * 10);
            const auto &D = C.faultDetector();
            std::printf("  fdi t=%.2f best %s onset %.2f n %zu |", t, unified::FaultDetector::name(D.best()).c_str(), D.onset(), D.windowSamples());
            for (int h = 0; h < unified::FaultDetector::kH; ++h) { std::printf(" %.0f/%.2f", D.stats()[h], D.thetas()[h]); }
            std::printf(" | model w0 %.0f chi %.2f %.2f, plant w0 %.0f chi %.2f %.2f\n", C.allocator().stateSeen()(0), C.allocator().stateSeen()(3), C.allocator().stateSeen()(4), P.x(0), P.x(3), P.x(4));
        }
        if (o.fdi && o.law != 1 && std::getenv("USIM_FDI_DUMP") && static_cast<int>(t * 5) != fdi_dump_last && t > t_dbg && t < t_dbg + 3.0) {
            fdi_dump_last = static_cast<int>(t * 5);
            const auto &D = C.faultDetector();
            const auto dr = D.lastResidual(), v = D.variance();
            const auto ls = D.lastLossSig(0), jp = D.lastStuckPred(3, P.x(3));
            std::printf("  dump t=%.2f dr [%5.2f %5.2f %5.2f | %6.3f %6.3f %6.3f] sd [%4.2f %4.2f %4.2f | %5.3f %5.3f %5.3f]\n", t,
                        dr(0), dr(1), dr(2), dr(3), dr(4), dr(5), std::sqrt(v(0)), std::sqrt(v(1)), std::sqrt(v(2)), std::sqrt(v(3)), std::sqrt(v(4)), std::sqrt(v(5)));
            std::printf("        w0 loss sig [%5.2f %5.2f %5.2f | %6.3f %6.3f %6.3f]  chi0@true [%5.2f %5.2f %5.2f | %6.3f %6.3f %6.3f]\n",
                        ls(0), ls(1), ls(2), ls(3), ls(4), ls(5), jp(0), jp(1), jp(2), jp(3), jp(4), jp(5));
        }
        if (o.fdi && o.law != 1) {
            const double st = C.faultDetector().bestStat();
            if (t < t_fault) { if (st > fdi_pre_max) { fdi_pre_max = st; fdi_pre_h = C.faultDetector().best(); } }
            while (fdi_revised < C.lossRevisions().size()) {
                const auto &rv = C.lossRevisions()[fdi_revised++];
                std::printf("  FDI revised rotor %d to keep %.2f at t=%.2f s\n", rv.first, rv.second, t);
            }
            while (fdi_reported < C.declaredFaults().size()) {
                const auto &h = C.declaredFaults()[fdi_reported++];
                std::printf("  FDI declared %s act %d value %.3f stat %.0f at t=%.2f s (%.2f s after the fault, %.2f s after the onset)\n",
                            h.kind == unified::FaultHypothesis::kLoss ? "loss" : "stuck", h.act, h.value, h.stat, t,
                            t - t_fault, C.faultDetector().declarationLag());
            }
        }
        if (o.fgov && o.law == 1 && o.fbl0 && B.band().ready()) {   // baseline given our fault-aware L0
            G.setAirspeedBand(B.band().floor(), B.band().ceiling());
            G.setAirspeed(o.fyield ? B.airspeed() : -1.0);
            G.setVehicleVelocity(d.v);
            if (o.havail >= 0 && !std::isnan(z_fault)) { G.setHeightAboveGround(o.havail - (z_fault - P.p.z())); }
        }
        if (o.fgov && o.law != 1 && C.faultMapReady()) {
            G.setAirspeedBand(C.faultAirspeedFloor(), C.faultAirspeedCeiling());
            G.setAirspeed(o.fyield ? C.diagnostics().v_air_b.norm() : -1.0);
            G.setVehicleVelocity(d.v);
            if (o.havail >= 0 && !std::isnan(z_fault)) { G.setHeightAboveGround(o.havail - (z_fault - P.p.z())); }
        }
        G.setInfeasibleAccel((o.law == 1 ? Vec3::Zero() : Vec3(C.diagnostics().F_infeasible_W)) / cfg.model.mass);
        const RefPoint r = G.step(traj, t, dt_ctl, d.p, windEst());
        // The mission becomes infeasible after a fault when the reference asks for an airspeed below the
        // survivable floor for over a second (a hover after a front-rotor loss): the scoring window ends
        // there, what follows is mission management's problem, not the controller's.
        if (o.law != 1 && !(o.fprot && o.fgov) && C.faultMapReady() && C.faultAirspeedFloor() > 0.0 && t_infeasible > 1e8) {
            const double v_ref_air = (r.v - windEst()).head<2>().norm();
            if (v_ref_air < 0.9 * C.faultAirspeedFloor()) {
                if (low_since < 0.0) { low_since = t; }
                if (t - low_since > 1.0) { t_infeasible = low_since; }
            } else {
                low_since = -1.0;
            }
        }
        kappa_min_seen = std::min(kappa_min_seen, G.kappa());
        const double t_samp = o.jit ? last_ts : t - 0.01 * o.sdelay;
        const Vec3 v_db = debias_f.update(d.p, d.v, t_samp);
        C.setState(d.p, v_db, d.R, d.omega);
        C.setImu(d.a_spf, d.omega_dot, true);
        C.setReference(r.p, r.v, r.a, r.psi);
        C.setReferencePitch(r.pitch);
        B.setState(d.p, v_db, d.R, d.omega);
        B.setImu(d.a_spf, d.omega_dot, true);
        B.setReference(r.p, r.v, r.a, r.psi);
        B.setReferencePitch(r.pitch, cfg.gains.dive_force_weight);
        if (o.law == 2) {
            M.setState(d.p, v_db, d.R, d.omega);
            M.setImu(d.a_spf, d.omega_dot, true);
            M.setReference(r.p, r.v, r.a, r.psi);
        }
        if (o.preview > 0.0) { C.setReferencePreview(traj.at(std::min(t + o.preview, T)).a); }
        if (o.sigma_fixed >= 0.0) {
            const Vec3 sf(o.sigma_fixed, o.sigma_fixed, 0.7 * o.sigma_fixed);
            C.setGustOverride(true, Eigen::Matrix3d(sf.cwiseProduct(sf).asDiagonal()));
        } else if (o.sigma_known) {
            const Vec3 s = P.turb_sigma;
            C.setGustOverride(true, Eigen::Matrix3d(s.cwiseProduct(s).asDiagonal()));
        }
        if (o.true_wind) { C.setWindOverride(true, o.true_wind == 2 ? Vec3(P.wind_mean) : Vec3(P.wind())); }   // 2: the mean wind only
        const auto tc0 = std::chrono::steady_clock::now();
        if (o.swap == 1 && o.law == 1) {          // ours plans on the baseline's actuators, the baseline flies the plan
            C.overrideActuators(B.actuatorState(), B.command());
            C.update();
            const Vec3 z = ConfigSolver::euler(C.diagnostics().R_d);
            B.setExternalAttitude(z(0), z(1));
        } else if (o.swap == 2 && o.law == 0) {   // the baseline plans on our actuators, ours flies the plan
            B.overrideActuators(C.allocator().stateSeen(), C.allocator().command());
            B.update();
            C.setExternalAttitude(B.attitudeCommand()(0), B.attitudeCommand()(1));
        }
        cmd = (o.law == 2) ? M.update() : (o.law == 1) ? B.update() : C.update();
        if (budget) {   // what this cycle's allocation was asked, chose, and the attitude it chose it for
            const auto &dg = C.diagnostics();
            const Vec3 vr2(r.v.x(), r.v.y(), 0.0);
            bu.u_dir = vr2.norm() > 0.5 ? Vec3(vr2.normalized()) : Vec3(Vec3::Zero());
            bu.wind = windEst();
            if (o.law == 1) {
                const Vec3 eu = ConfigSolver::euler(d.R), ac = B.attitudeCommand();
                const bool joint = o.bcasc == 0 && o.swap != 1;   // the cascaded forms allocate at the measured attitude
                bu.Rs = joint ? Mat3((Eigen::AngleAxisd(eu(2), Vec3::UnitZ()) * Eigen::AngleAxisd(ac(1), Vec3::UnitY()) *
                                      Eigen::AngleAxisd(ac(0), Vec3::UnitX())).toRotationMatrix())
                              : d.R;
                bu.a_cmd = B.accelerationDemand(); bu.u = B.solution();
                bu.F_req = cfg.model.mass * (B.linearTarget() + cfg.model.gravity * Vec3::UnitZ());
            } else {
                bu.Rs = dg.R_alloc; bu.a_cmd = dg.a_cmd; bu.F_req = dg.F_req; bu.u = C.allocator().solution();
            }
            bu.p_r = r.p; bu.v_r = r.v; bu.a_r = r.a; bu.h = 0.0;
            const Vec3 ea = P.p - r.p;
            if (bu.on) {
                ++bu.n;
                for (int k = 0; k < 7; ++k) { bu.t2[k] += bu.T[k].squaredNorm(); }
                for (int k = 0; k < Budget::K; ++k) {
                    bu.p2[k] += bu.e[k].squaredNorm();
                    bu.pp2[k] += bu.u_dir.norm() < 0.5 ? bu.e[k].squaredNorm() : pathFrame(bu.e[k]).tail<2>().squaredNorm();
                }
                bu.act2 += ea.squaredNorm();
                bu.actp2 += bu.u_dir.norm() < 0.5 ? ea.squaredNorm() : pathFrame(ea).tail<2>().squaredNorm();
                bu.diff2 += (ea - bu.e[5]).squaredNorm();
                if (bcsv) {
                    std::fprintf(bcsv, "%.2f,%d,%.2f,%.2f", t, r.segment, r.v.head<2>().norm(), (P.v - P.wind()).norm());
                    for (const int k : {0, 1, 2, 3, 4, 5}) { const Vec3 q = pathFrame(bu.T[k]); std::fprintf(bcsv, ",%.4f,%.4f,%.4f", q(0), q(1), q(2)); }
                    for (int k = 0; k < Budget::K; ++k) { const Vec3 q = pathFrame(bu.e[k]); std::fprintf(bcsv, ",%.4f,%.4f,%.4f", q(0), q(1), q(2)); }
                    const Vec3 q = pathFrame(ea);
                    std::fprintf(bcsv, ",%.4f,%.4f,%.4f\n", q(0), q(1), q(2));
                }
            }
            bu.on = true;
        }
        {   // planned attitude (roll, pitch): how fast it moves, how far the aircraft is from it
            const Vec3 pl = (o.law == 1) ? B.attitudeCommand() : ConfigSolver::euler(C.diagnostics().R_d);
            const Vec3 at = ConfigSolver::euler(d.R);
            if (t > 5.0) {
                if (plan_n > 0) { plan_rate.push_back((pl - plan_last).head<2>().norm() / dt_ctl); }
                plan_lag2 += (pl - at).head<2>().squaredNorm();
                ++plan_n;
            }
            plan_last = pl;
        }
        const double tc_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0).count();
        ctl_us.push_back(tc_us);
        if (o.law != 1) { fault_evals_max = std::max(fault_evals_max, C.faultEvaluationsLastCycle()); }
        if (t >= o.dump_t0 && t <= o.dump_t1) {
            const WrenchAllocator &A = C.allocator();
            const Wrench &tg = A.lastTarget();
            std::fprintf(stderr, "ALLOC t=%.2f tgt", t);
            for (int i = 0; i < 6; ++i) { std::fprintf(stderr, " %.5f", tg.vec()(i)); }
            std::fprintf(stderr, " vair %.5f %.5f %.5f om %.5f %.5f %.5f warm", A.lastAir().x(), A.lastAir().y(), A.lastAir().z(),
                         A.lastOmega().x(), A.lastOmega().y(), A.lastOmega().z());
            for (int i = 0; i < kNumAct; ++i) { std::fprintf(stderr, " %.5f", A.lastWarmStart()(i)); }
            std::fprintf(stderr, " sol");
            for (int i = 0; i < kNumAct; ++i) { std::fprintf(stderr, " %.5f", A.solution()(i)); }
            std::fprintf(stderr, " cost %.4f res", A.cost());
            for (int i = 0; i < 6; ++i) { std::fprintf(stderr, " %.4f", A.residual()(i)); }
            std::fprintf(stderr, "\n");
            const ConfigDiagnostics &cd = C.solver().diagnostics();
            std::fprintf(stderr, "CFG t=%.2f decoupled %d beta %.1f alpha %.1f Fp %.2f %.2f %.2f terms", t, cd.yaw_decoupled ? 1 : 0,
                         cd.beta * 57.3, cd.alpha * 57.3, cd.F_p.x(), cd.F_p.y(), cd.F_p.z());
            for (int i = 0; i < 14; ++i) { std::fprintf(stderr, " %.3f", cd.terms(i)); }
            std::fprintf(stderr, "\n");
        }

        // Statistics on the TRUE state.
        const Vec3 e = P.p - r.p;
        const Mat3 Rt = P.q.toRotationMatrix();
        const Vec3 eul = ConfigSolver::euler(Rt);
        const Vec3 v_air_b = Rt.transpose() * (P.v - P.wind());
        const double alpha = surfaceAlpha(P.m.surfaces[0], v_air_b);
        const ConfigDiagnostics &cd = C.configDiagnostics();
        double power = 0.0;
        const RotorStates rs = rotorStates(P.m, P.x, v_air_b, P.omega);
        for (const auto &ro : rs) { power += ro.thrust * (ro.v_induced + std::max(0.0, v_air_b.dot(ro.axis))); }
        SegStats &S = stats[r.segment];
        if (S.n == 0) { S.name = traj.segments()[r.segment].name; }
        ++S.n;
        S.e2 += e.squaredNorm();
        S.eh2 += e.head<2>().squaredNorm();
        S.ev2 += e.z() * e.z();
        S.emax = std::max(S.emax, e.norm());
        const double tilt = 0.5 * (P.x(CHI0) + P.x(CHI1)) * 180 / M_PI;
        S.tilt_sum += tilt; S.tilt_max = std::max(S.tilt_max, tilt); S.tilt_min = std::min(S.tilt_min, tilt);
        if (v_air_b.norm() > 4.0) { S.alpha_max = std::max(S.alpha_max, alpha * 180 / M_PI); }
        S.power += power;
        S.rx += cd.reserve_x; S.rz += cd.reserve_z;
        S.sat += C.diagnostics().alloc_saturated ? 1 : 0;
        for (int b = 0; b < 12; ++b) { if (C.allocator().saturationMask() & (1 << b)) { ++sat_bits[b]; } }
        S.speed_sum += v_air_b.norm();
        S.tv_surf += std::abs(P.x(AIL_L) - x_last(AIL_L)) + std::abs(P.x(ELEV) - x_last(ELEV)) +
                     std::abs(P.x(RUD) - x_last(RUD));
        S.tv_tilt += std::abs(P.x(CHI0) - x_last(CHI0)) + std::abs(P.x(CHI1) - x_last(CHI1));
        S.tv_rotor += (P.x.head<3>() - x_last.head<3>()).cwiseAbs().sum();
        x_last = P.x;
        if (trc && o.law != 1) {
            const double st = o.fdi ? C.faultDetector().bestStat() : 0.0;
            std::fprintf(trc, "%.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%d,%.1f,%zu,"
                              "%.1f,%.1f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                         t, P.p.x(), P.p.y(), P.p.z(), r.p.x(), r.p.y(), r.p.z(), r.v.x(), r.v.y(), r.v.z(),
                         v_air_b.norm(), C.faultAirspeedFloor(), C.faultAirspeedCeiling(), C.faultMode() ? 1 : 0, st,
                         C.declaredFaults().size(), P.x(0), P.x(1), P.x(2), P.x(3), P.x(4), P.x(5), P.x(7), P.x(8),
                         eul(0), eul(1), eul(2));
        }
        if (csv) {
            const Vec3 ed = ConfigSolver::euler(C.diagnostics().R_d);
            const Vec3 we = windEst();
            const Vec3 wt = P.wind();
            std::fprintf(csv, "%.2f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,"
                              "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                              "%.2f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%.4f,%.3f,%.3f,%.3f,%.3f,%d,%.3f\n",
                         t, r.segment, P.p.x(), P.p.y(), P.p.z(), r.p.x(), r.p.y(), r.p.z(),
                         P.v.x(), P.v.y(), P.v.z(), r.v.x(), r.v.y(), r.v.z(),
                         eul(0), eul(1), eul(2), ed(0), ed(1), ed(2),
                         P.x(0), P.x(1), P.x(2), P.x(3), P.x(4), P.x(5), P.x(6), P.x(7), P.x(8),
                         v_air_b.norm(), alpha, cd.beta, wt.x(), wt.y(), wt.z(), we.x(), we.y(), we.z(),
                         cd.reserve_x, cd.reserve_z, cd.F_p.x(), cd.F_p.y(), cd.F_p.z(),
                         cd.gust_force_std.x(), cd.gust_force_std.z(), C.diagnostics().alloc_saturated ? 1 : 0,
                         C.diagnostics().mz_demand, C.diagnostics().yaw_margin, C.diagnostics().heading_weight,
                         C.diagnostics().F_cfg.x(), C.diagnostics().F_cfg.y(), C.diagnostics().F_cfg.z(),
                         C.diagnostics().F_d_hat.x(), C.diagnostics().F_d_hat.y(), C.diagnostics().F_d_hat.z(),
                         C.diagnostics().tau_d_hat.z(), C.diagnostics().heading_offset,
                         C.diagnostics().F_req.x(), C.diagnostics().F_req.y(), C.diagnostics().F_req.z(),
                         C.allocator().residual()(0), C.allocator().residual()(1), C.allocator().residual()(2),
                         C.allocator().residual()(3), C.allocator().residual()(4), C.allocator().residual()(5),
                         C.diagnostics().s.x(), C.diagnostics().s.y(), C.diagnostics().s.z(),
                         C.staState().x(), C.staState().y(), C.staState().z(),
                         C.airData().covariance()(0, 0), C.airData().covariance()(2, 2),
                         C.diagnostics().gust_sigma(0, 0), C.diagnostics().gust_sigma(2, 2),
                         C.airData().bias().x(), C.airData().bias().y(), C.airData().bias().z(),
                         C.airData().thrustScale(),
                         C.diagnostics().hr_margin(0), C.diagnostics().hr_margin(1), C.diagnostics().hr_margin(2),
                         C.diagnostics().hr_kappa(0), C.diagnostics().hr_kappa(1), C.diagnostics().hr_kappa(2),
                         C.diagnostics().hr_viol, C.diagnostics().hr_plan_ok ? 1 : 0,
                         G.kappa(), G.feasibilityCorrection(), C.diagnostics().F_infeasible_W.x(), C.diagnostics().F_infeasible_W.y(),
                         C.diagnostics().F_infeasible_W.z(), (C.allocator().saturationMask() >> 9) & 7,
                         C.diagnostics().gust_w_est);
        }
        {
            const double pe = pathError(P.p, G.tau());
            path_e2 += pe * pe; path_emax = std::max(path_emax, pe); ++path_n;
            if (t >= t_fault && t < t_fault + o.fwin && t < t_infeasible) {
                pf_t2 += e.squaredNorm(); pf_tmax = std::max(pf_tmax, e.norm());
                if (G.protecting() && t_protect > 1e8) { t_protect = t; }
                pf_e2 += pe * pe; pf_emax = std::max(pf_emax, pe); ++pf_n;
                const double ph = pathErrorH(P.p, G.tau());
                pf_h2 += ph * ph; pf_hmax = std::max(pf_hmax, ph);
                yield_max = std::max(yield_max, -G.heightYield());
                if (std::isnan(z_fault)) { z_fault = P.p.z(); }
                drop_max = std::max(drop_max, z_fault - P.p.z());
                dive_seen = std::max(dive_seen, G.divePhase());
                end_vair = (P.v - P.wind()).norm(); end_vz = P.v.z(); end_up = P.q.toRotationMatrix()(2, 2);
            }
        }
        if (!P.p.allFinite() || e.norm() > 25.0) { failed = true; fail_t = t; break; }
    }
    if (csv) { std::fclose(csv); }
    if (trc) { std::fclose(trc); }
    if (imu) { std::fclose(imu); }
    if (bcsv) { std::fclose(bcsv); }

    // Report.
    double e2 = 0; int n = 0; double emax = 0;
    for (auto &kv : stats) { e2 += kv.second.e2; n += kv.second.n; emax = std::max(emax, kv.second.emax); }
    std::printf("scenario=%s turb=%.2f wind=%.1f@%.0f plant=%u seed=%u reserve=%d direct=%d sigma_known=%d\n",
                o.scenario.c_str(), o.turb, o.wind_speed, o.wind_dir_deg, o.plant_seed, o.seed,
                o.reserve, o.direct, o.sigma_known);
    std::printf("  %-8s %5s %8s %8s %8s %7s %6s %13s %7s %6s %6s %6s %5s %7s %7s %7s\n", "segment", "V", "rms[cm]", "rmsH",
                "rmsV", "max", "tilt", "range", "alpha", "P[W]", "Rx", "Rz", "sat%", "TVsrf", "TVtlt", "TVrot");
    for (auto &kv : stats) {
        const SegStats &S = kv.second;
        const double N = std::max(1, S.n);
        const double Tseg = N * 0.01;
        std::printf("  %-8s %5.1f %8.1f %8.1f %8.1f %7.1f %6.1f %6.1f..%-6.1f %7.1f %6.0f %6.2f %6.2f %5.1f %7.0f %7.0f %7.0f\n",
                    S.name.c_str(), S.speed_sum / N, 100 * std::sqrt(S.e2 / N), 100 * std::sqrt(S.eh2 / N),
                    100 * std::sqrt(S.ev2 / N), 100 * S.emax, S.tilt_sum / N, S.tilt_min, S.tilt_max,
                    S.alpha_max, S.power / N, S.rx / N, S.rz / N, 100 * S.sat / N,
                    S.tv_surf / Tseg * 180 / M_PI, S.tv_tilt / Tseg * 180 / M_PI, S.tv_rotor / Tseg);
    }
    double tvs = 0, tvt = 0, tvr = 0;
    for (auto &kv : stats) { tvs += kv.second.tv_surf; tvt += kv.second.tv_tilt; tvr += kv.second.tv_rotor; }
    const double Ttot = std::max(1, n) * 0.01;
    std::printf("  TOTAL rms %.1f cm, max %.1f cm, TV surf %.0f deg/s tilt %.0f deg/s rotor %.0f rad/s^2%s\n",
                100 * std::sqrt(e2 / std::max(1, n)), 100 * emax, tvs / Ttot * 180 / M_PI, tvt / Ttot * 180 / M_PI,
                tvr / Ttot, failed ? "  ** FAILED **" : "");
    if (failed) { std::printf("  failed at t=%.1f\n", fail_t); }
    if (o.fdi && o.law != 1) {
        std::printf("  FDI max statistic before the fault: %.0f (%s)\n", fdi_pre_max, unified::FaultDetector::name(fdi_pre_h).c_str());
        std::printf("  FDI truncated tests: %d\n", C.faultDetector().truncations());
    }
    if (!faults.empty()) {
        const double t_win_end = std::min(t_fault + o.fwin, t_infeasible);
        std::printf("  AFTER FAULT (%.1f s on): path rms %.1f cm, max %.1f cm over %.1f s%s\n", t_fault,
                    100 * std::sqrt(pf_e2 / std::max(1, pf_n)), 100 * pf_emax, pf_n * 0.01,
                    (failed && fail_t < t_win_end) ? ", FAILED" : "");
        if (t_infeasible < 1e8) { std::printf("  mission infeasible after the fault from t=%.1f s\n", t_infeasible); }
        std::printf("  AFTER FAULT tracking: rms %.1f cm, max %.1f cm%s\n", 100 * std::sqrt(pf_t2 / std::max(1, pf_n)),
                    100 * pf_tmax, t_protect < 1e8 ? "" : "");
        if (t_protect < 1e8) { std::printf("  envelope protection from t=%.1f s\n", t_protect); }
        std::printf("  AFTER FAULT horizontal: rms %.1f cm, max %.1f cm; height yielded max %.2f m\n",
                    100 * std::sqrt(pf_h2 / std::max(1, pf_n)), 100 * pf_hmax, yield_max);
        std::printf("  AFTER FAULT height: lost max %.2f m; dive phase %d; at the end airspeed %.1f m/s, climb %.1f m/s, body z up %.2f\n",
                    drop_max, dive_seen, end_vair, end_vz, end_up);
    }
    double energy = 0.0;
    for (auto &kv : stats) { energy += kv.second.power * 0.01; }
    std::printf("  ENERGY %.0f J, mean power %.1f W\n", energy, energy / Ttot);
    std::printf("  PATH rms %.1f cm, max %.1f cm, delay %.1f s, kappa min %.2f\n",
                100 * std::sqrt(path_e2 / std::max(1, path_n)), 100 * path_emax, o.gov ? t_done - T : 0.0,
                kappa_min_seen);
    if (!plan_rate.empty()) {
        double r2 = 0.0;
        for (double x : plan_rate) { r2 += x * x; }
        std::sort(plan_rate.begin(), plan_rate.end());
        std::printf("  PLAN rate rms %.2f p99.9 %.2f deg/s, attitude minus plan rms %.3f deg\n",
                    std::sqrt(r2 / plan_rate.size()) * 180 / M_PI,
                    plan_rate[static_cast<size_t>(0.999 * (plan_rate.size() - 1))] * 180 / M_PI,
                    std::sqrt(plan_lag2 / plan_n) * 180 / M_PI);
    }
    if (budget) {   // order: T1, T2, T3, T4, T1+T2, sum (and the sum through the other controller's law)
        const double n = std::max(1L, bu.n);
        std::printf("  BUDGET acc [m/s2]");
        for (int k = 0; k < 7; ++k) { std::printf(" %.4f", std::sqrt(bu.t2[k] / n)); }
        std::printf("\n  BUDGET pos [cm]");
        for (int k = 0; k < Budget::K; ++k) { std::printf(" %.3f", 100 * std::sqrt(bu.p2[k] / n)); }
        std::printf("\n  BUDGET path [cm]");
        for (int k = 0; k < Budget::K; ++k) { std::printf(" %.3f", 100 * std::sqrt(bu.pp2[k] / n)); }
        std::printf("\n  BUDGET check actual %.3f path %.3f replay minus actual %.3f [cm]\n", 100 * std::sqrt(bu.act2 / n),
                    100 * std::sqrt(bu.actp2 / n), 100 * std::sqrt(bu.diff2 / n));
    }
    std::printf("  AIRDATA rejected %d, gate recoveries %d\n", C.airData().rejected(), C.airData().recoveries());
    {
        const Headroom &H = (o.law == 1) ? B.headroom() : C.headroom();
        const double n = std::max(1L, H.planOkCount());
        std::printf("  HEADROOM mode %d eps %.4f plan_ok %ld viol up %.4f back %.4f max %.4f kappa %.2f %.2f %.2f\n",
                    cfg.headroom.mode, cfg.headroom.eps, H.planOkCount(), H.violationCount(0) / n, H.violationCount(1) / n,
                    H.violationCount(2) / n, H.kappa(0), H.kappa(1), H.kappa(2));
        if (cfg.headroom.score == 1 || (o.law == 1 && o.bhr)) {
            const double nc = std::max(1L, H.cycleCount());
            std::printf("  HEADROOM2 cycles %ld exceed up %.4f back %.4f max %.4f shortfall up %.4f back %.4f max %.4f\n",
                        H.cycleCount(), H.exceedCount(0) / nc, H.exceedCount(1) / nc, H.exceedCount(2) / nc,
                        H.shortfallCount(0) / nc, H.shortfallCount(1) / nc, H.shortfallCount(2) / nc);
        }
    }
    std::printf("  DOBBOUND force %.4f torque %.4f\n", C.forceClampFraction(), C.torqueClampFraction());
    std::printf("  EFF theta %.3f updates %d\n", C.effectivenessScale(), C.effectivenessUpdates());
    std::printf("  LOCKIN theta %.3f %.3f %.3f updates %ld\n", C.lockinTheta()(0), C.lockinTheta()(1), C.lockinTheta()(2), C.lockinUpdates());
    std::printf("  LOCKLAG %.4f %.4f %.4f\n", C.lockinLag()(0), C.lockinLag()(1), C.lockinLag()(2));
    if (!ages_ms.empty()) {
        std::sort(ages_ms.begin(), ages_ms.end());
        std::printf("  AGE %.1f ms median, %.1f ms p99, %.1f ms max\n", ages_ms[ages_ms.size() / 2],
                    ages_ms[static_cast<size_t>(0.99 * (ages_ms.size() - 1))], ages_ms.back());
    }
    if (!ctl_us.empty()) {
        std::sort(ctl_us.begin(), ctl_us.end());
        std::printf("  CONTROLLER %.0f us median, %.0f us p99, %.0f us max per 10 ms cycle\n", ctl_us[ctl_us.size() / 2],
                    ctl_us[static_cast<size_t>(0.99 * (ctl_us.size() - 1))], ctl_us.back());
    }
    std::printf("  FAULT WORK max %ld trim evaluations in one cycle\n", fault_evals_max);
    std::printf("  saturation causes [%% of cycles]:");
    const char *nm[12] = {"w0", "w1", "w2", "chi0", "chi1", "ailL", "ailR", "elev", "rud", "-", "Fz", "M"};
    for (auto &kv : sat_bits) { std::printf(" %s %.1f", nm[kv.first], 100.0 * kv.second / std::max(1, n)); }
    std::printf("\n");
    return failed ? 2 : 0;
}
