// The INDUSTRIAL BASELINE for the unified controller: PX4's own VTOL tiltrotor
// controllers (multicopter position/attitude, fixed-wing NPFG/TECS, the
// transition state machine and its tilt schedule) flying the SAME reference.
//
// In: /command/trajectory (the envelope trajectory node's reference, ENU/FLU,
// identical to what the unified controller tracks). Out: offboard position +
// velocity + acceleration setpoints (NED) to PX4, and the transition commands,
// issued when the reference's horizontal speed crosses fw_speed upward
// (MAV_CMD_DO_VTOL_TRANSITION -> FW) and mc_speed downward (-> MC). PX4 then
// flies the transition on its own schedule, airspeed-less like the real T2
// (SYS_HAS_NUM_ASPD 0). Heading: the reference's in hover; in forward flight
// PX4 points the nose along the path itself.
//
// It also publishes /unified/diag in the unified node's layout (state,
// reference, odometry timestamp; zeros where a field has no PX4 counterpart),
// so the SAME recorder and scorer apply to every arm.

#include <cmath>
#include <memory>
#include <string>

#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <px4_msgs/msg/vtol_vehicle_status.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <trajectory_msgs/msg/multi_dof_joint_trajectory_point.hpp>

using namespace std::chrono_literals;

namespace {

// ENU <-> NED for vectors (x_ned = y_enu, y_ned = x_enu, z_ned = -z_enu).
Eigen::Vector3d enuToNed(const Eigen::Vector3d &v) { return Eigen::Vector3d(v.y(), v.x(), -v.z()); }
Eigen::Vector3d nedToEnu(const Eigen::Vector3d &v) { return Eigen::Vector3d(v.y(), v.x(), -v.z()); }
double wrapPi(double a) { while (a > M_PI) { a -= 2 * M_PI; } while (a < -M_PI) { a += 2 * M_PI; } return a; }

}  // namespace

class Px4VtolBridge : public rclcpp::Node {
public:
    Px4VtolBridge() : Node("px4_vtol_bridge") {
        fw_speed_ = declare_parameter<double>("fw_speed", 12.0);   // reference speed that starts the forward transition [m/s]
        mc_speed_ = declare_parameter<double>("mc_speed", 9.0);    // ... and the back transition, decelerating [m/s]
        auto qos = rclcpp::QoS(rclcpp::KeepLast(5)).best_effort();
        odom_sub_ = create_subscription<px4_msgs::msg::VehicleOdometry>(
            "/fmu/out/vehicle_odometry", qos, [this](const px4_msgs::msg::VehicleOdometry::SharedPtr m) { onOdom(*m); });
        status_sub_ = create_subscription<px4_msgs::msg::VehicleStatus>(
            "/fmu/out/vehicle_status_v1", qos, [this](const px4_msgs::msg::VehicleStatus::SharedPtr m) { onStatus(*m); });
        status_sub0_ = create_subscription<px4_msgs::msg::VehicleStatus>(
            "/fmu/out/vehicle_status", qos, [this](const px4_msgs::msg::VehicleStatus::SharedPtr m) { onStatus(*m); });
        // VTOL state from its own topic: px4_msgs declares VehicleStatus v3 against the
        // firmware's v1, so vehicle_type / in_transition_mode decode as garbage there
        // (only arming_state and nav_state, which precede the v3 fields, are reliable).
        vtol_sub_ = create_subscription<px4_msgs::msg::VtolVehicleStatus>(
            "/fmu/out/vtol_vehicle_status", qos, [this](const px4_msgs::msg::VtolVehicleStatus::SharedPtr m) {
                const auto st = m->vehicle_vtol_state;
                fw_ = st == px4_msgs::msg::VtolVehicleStatus::VEHICLE_VTOL_STATE_FW;
                in_transition_ = st == px4_msgs::msg::VtolVehicleStatus::VEHICLE_VTOL_STATE_TRANSITION_TO_FW ||
                                 st == px4_msgs::msg::VtolVehicleStatus::VEHICLE_VTOL_STATE_TRANSITION_TO_MC;
                have_vtol_ = true;
            });
        traj_sub_ = create_subscription<trajectory_msgs::msg::MultiDOFJointTrajectoryPoint>(
            "command/trajectory", 10,
            [this](const trajectory_msgs::msg::MultiDOFJointTrajectoryPoint::SharedPtr m) { onTrajectory(*m); });
        ocm_pub_ = create_publisher<px4_msgs::msg::OffboardControlMode>("/fmu/in/offboard_control_mode", 10);
        sp_pub_ = create_publisher<px4_msgs::msg::TrajectorySetpoint>("/fmu/in/trajectory_setpoint", 10);
        cmd_pub_ = create_publisher<px4_msgs::msg::VehicleCommand>("/fmu/in/vehicle_command", 10);
        diag_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/unified/diag", 10);
        timer_ = create_wall_timer(10ms, [this]() { step(); });
        RCLCPP_INFO(get_logger(), "PX4 VTOL bridge: forward transition at %.1f m/s of reference speed, back at %.1f m/s.",
                    fw_speed_, mc_speed_);
    }

private:
    void onOdom(const px4_msgs::msg::VehicleOdometry &m) {
        p_ = nedToEnu(Eigen::Vector3d(m.position[0], m.position[1], m.position[2]));
        v_ = nedToEnu(Eigen::Vector3d(m.velocity[0], m.velocity[1], m.velocity[2]));
        odo_us_ = m.timestamp_sample;
        have_odom_ = true;
    }
    void onStatus(const px4_msgs::msg::VehicleStatus &m) {
        offboard_ = m.nav_state == px4_msgs::msg::VehicleStatus::NAVIGATION_STATE_OFFBOARD;
        armed_ = m.arming_state == px4_msgs::msg::VehicleStatus::ARMING_STATE_ARMED;
    }
    void onTrajectory(const trajectory_msgs::msg::MultiDOFJointTrajectoryPoint &m) {
        if (m.transforms.empty()) { return; }
        const auto &tr = m.transforms[0];
        p_r_ = Eigen::Vector3d(tr.translation.x, tr.translation.y, tr.translation.z);
        const Eigen::Quaterniond q(tr.rotation.w, tr.rotation.x, tr.rotation.y, tr.rotation.z);
        const Eigen::Matrix3d R = q.toRotationMatrix();
        psi_r_ = std::atan2(R(1, 0), R(0, 0));
        v_r_.setZero(); a_r_.setZero();
        if (!m.velocities.empty()) { v_r_ = Eigen::Vector3d(m.velocities[0].linear.x, m.velocities[0].linear.y, m.velocities[0].linear.z); }
        if (!m.accelerations.empty()) { a_r_ = Eigen::Vector3d(m.accelerations[0].linear.x, m.accelerations[0].linear.y, m.accelerations[0].linear.z); }
        have_ref_ = true;
    }

    void transition(bool to_fw) {
        px4_msgs::msg::VehicleCommand c;
        c.timestamp = now().nanoseconds() / 1000;
        c.command = px4_msgs::msg::VehicleCommand::VEHICLE_CMD_DO_VTOL_TRANSITION;
        c.param1 = to_fw ? 4.0f : 3.0f;   // MAV_VTOL_STATE_FW / _MC
        c.target_system = 1; c.target_component = 1; c.source_system = 1; c.source_component = 1;
        c.from_external = true;
        cmd_pub_->publish(c);
        RCLCPP_INFO(get_logger(), "Transition to %s commanded at reference speed %.1f m/s.", to_fw ? "FW" : "MC",
                    v_r_.head<2>().norm());
    }

    void step() {
        px4_msgs::msg::OffboardControlMode ocm;
        ocm.timestamp = now().nanoseconds() / 1000;
        ocm.position = true; ocm.velocity = true; ocm.acceleration = !fw_;
        ocm_pub_->publish(ocm);
        if (!have_odom_) { return; }
        if (!have_ref_) { p_r_ = p_; v_r_.setZero(); a_r_.setZero(); }
        // Transitions on the reference speed, with hysteresis; re-sent until PX4 reports them.
        const double vh = v_r_.head<2>().norm();
        if (armed_ && offboard_ && have_vtol_) {
            if (!want_fw_ && vh >= fw_speed_) { want_fw_ = true; }
            if (want_fw_ && vh <= mc_speed_ && v_r_.head<2>().dot(a_r_.head<2>()) < 0.0) { want_fw_ = false; }
            if (want_fw_ != (fw_ || in_transition_) && ++resend_ % 50 == 1) { transition(want_fw_); }
        }
        px4_msgs::msg::TrajectorySetpoint sp;
        sp.timestamp = now().nanoseconds() / 1000;
        const Eigen::Vector3d pn = enuToNed(p_r_), vn = enuToNed(v_r_), an = enuToNed(a_r_);
        for (int i = 0; i < 3; ++i) {
            sp.position[i] = static_cast<float>(pn(i));
            sp.velocity[i] = static_cast<float>(vn(i));
            sp.acceleration[i] = fw_ ? std::nanf("") : static_cast<float>(an(i));
            sp.jerk[i] = std::nanf("");
        }
        sp.yaw = static_cast<float>(wrapPi(M_PI / 2.0 - psi_r_));
        sp.yawspeed = std::nanf("");
        sp_pub_->publish(sp);
        publishDiag();
    }

    // The unified node's /unified/diag layout (73 fields); see unified_controller_node.cpp.
    void publishDiag() {
        std_msgs::msg::Float64MultiArray m;
        auto &a = m.data;
        a.reserve(73);
        a.push_back(now().seconds());
        for (int i = 0; i < 3; ++i) { a.push_back(p_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(v_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(p_r_(i)); }
        for (int i = 0; i < 3; ++i) { a.push_back(v_r_(i)); }
        a.push_back(psi_r_);
        for (int i = 0; i < 3 + 9 + 9 + 3 + 3 + 3; ++i) { a.push_back(0.0); }   // 14-43: e_R, cmd, state, F_req, F_d, tau_d
        for (int i = 0; i < 3; ++i) { a.push_back(0.0); }                       // 44-46: wind estimate
        for (int i = 0; i < 6; ++i) { a.push_back(0.0); }                   // airspeed .. sat
        a.push_back((armed_ && offboard_) ? 0.0 : 1.0);                      // "grounded" until PX4 flies offboard
        for (int i = 0; i < 3; ++i) { a.push_back(0.0); }                   // R_d euler
        for (int i = 0; i < 3; ++i) { a.push_back(a_r_(i)); }
        for (int i = 0; i < 4; ++i) { a.push_back(0.0); }                   // Fp, heading offset
        a.push_back(1e-6 * static_cast<double>(odo_us_));
        for (int i = 0; i < 8; ++i) { a.push_back(0.0); }                   // headroom fields
        if (a.size() != 73) {   // the recorder drops any other length silently
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "diag has %zu fields, expected 73", a.size());
        }
        diag_pub_->publish(m);
    }

    double fw_speed_ = 12.0, mc_speed_ = 9.0;
    Eigen::Vector3d p_ = Eigen::Vector3d::Zero(), v_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d p_r_ = Eigen::Vector3d::Zero(), v_r_ = Eigen::Vector3d::Zero(), a_r_ = Eigen::Vector3d::Zero();
    double psi_r_ = 0.0;
    uint64_t odo_us_ = 0;
    bool have_odom_ = false, have_ref_ = false, fw_ = false, in_transition_ = false, offboard_ = false, armed_ = false;
    bool want_fw_ = false, have_vtol_ = false;
    long resend_ = 0;
    rclcpp::Subscription<px4_msgs::msg::VehicleOdometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<px4_msgs::msg::VehicleStatus>::SharedPtr status_sub_, status_sub0_;
    rclcpp::Subscription<px4_msgs::msg::VtolVehicleStatus>::SharedPtr vtol_sub_;
    rclcpp::Subscription<trajectory_msgs::msg::MultiDOFJointTrajectoryPoint>::SharedPtr traj_sub_;
    rclcpp::Publisher<px4_msgs::msg::OffboardControlMode>::SharedPtr ocm_pub_;
    rclcpp::Publisher<px4_msgs::msg::TrajectorySetpoint>::SharedPtr sp_pub_;
    rclcpp::Publisher<px4_msgs::msg::VehicleCommand>::SharedPtr cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr diag_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<Px4VtolBridge>());
    rclcpp::shutdown();
    return 0;
}
