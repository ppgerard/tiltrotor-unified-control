// Whole-envelope reference for the unified controller: one of the offline
// simulator's scenarios (include/tiltrotor_unified_control/trajectory.h),
// prefixed by a vertical takeoff from wherever the vehicle sits when it is
// armed in offboard. Publishes command/trajectory at 100 Hz (position, heading,
// velocity, acceleration), the topic every control law in this package reads.
//
//   ros2 run tiltrotor_unified_control envelope_trajectory_node --ros-args
//       -p scenario:=transition -p takeoff_alt:=25.0

#include <chrono>
#include <cmath>
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <trajectory_msgs/msg/multi_dof_joint_trajectory_point.hpp>

#include "tiltrotor_unified_control/common/px4_frame_conversions.h"
#include "tiltrotor_unified_control/reference_governor.h"
#include "tiltrotor_unified_control/trajectory.h"

using namespace std::chrono_literals;
using std::placeholders::_1;

class EnvelopeTrajectoryNode : public rclcpp::Node {
public:
    EnvelopeTrajectoryNode() : Node("envelope_trajectory_node") {
        scenario_ = declare_parameter<std::string>("scenario", "hover");
        takeoff_alt_ = declare_parameter<double>("takeoff_alt", 25.0);
        climb_rate_ = declare_parameter<double>("climb_rate", 1.5);
        // Offboard left and entered again: start the scenario again from the vehicle's position (off: it runs on).
        restart_ = declare_parameter<bool>("restart_on_reengage", false);
        // Reference governor (reference_governor.h): time-scales the scenario so an
        // infeasible demand becomes lag along the path. Off by default.
        {
            unified::GovernorConfig gc;
            gc.enable = declare_parameter<bool>("gov_enable", false);
            gc.deadband = declare_parameter<double>("gov_deadband", gc.deadband);
            gc.span = declare_parameter<double>("gov_span", gc.span);
            gc.v_air_max = declare_parameter<double>("gov_v_air_max", gc.v_air_max);
            gc.kappa_min = declare_parameter<double>("gov_kappa_min", gc.kappa_min);
            gc.kappa_max = declare_parameter<double>("gov_kappa_max", gc.kappa_max);
            gc.dive = declare_parameter<bool>("gov_dive", false);   // dive recovery after a fault (reference_governor.h)
            gc.dive_pitch = declare_parameter<double>("gov_dive_pitch_deg", gc.dive_pitch * 180.0 / M_PI) * M_PI / 180.0;
            gc.dive_alpha = declare_parameter<double>("gov_dive_alpha_deg", gc.dive_alpha * 180.0 / M_PI) * M_PI / 180.0;
            gc.dive_speed = declare_parameter<double>("gov_dive_speed", gc.dive_speed);
            gc.dive_rate = declare_parameter<double>("gov_dive_rate", gc.dive_rate);
            gc.dive_height_factor = declare_parameter<double>("gov_dive_height_factor", gc.dive_height_factor);
            gov_.configure(gc);
        }
        const auto qp = rmw_qos_profile_sensor_data;
        const auto qos = rclcpp::QoS(rclcpp::QoSInitialization(qp.history, 5), qp);
        odom_sub_ = create_subscription<px4_msgs::msg::VehicleOdometry>(
            "/fmu/out/vehicle_odometry", qos, [this](px4_msgs::msg::VehicleOdometry::SharedPtr m) {
                Eigen::Quaterniond q; Eigen::Vector3d v, w;
                px4_frames::eigenOdometryFromPX4Msg(m, p_, q, v, w);
                gov_.setVehicleVelocity(v);
                const Eigen::Matrix3d R = q.normalized().toRotationMatrix();
                yaw_ = std::atan2(R(1, 0), R(0, 0));
                have_odom_ = true;
            });
        status_sub_ = create_subscription<px4_msgs::msg::VehicleStatus>(
            declare_parameter<std::string>("status_topic", "/fmu/out/vehicle_status_v1"), qos,
            [this](px4_msgs::msg::VehicleStatus::SharedPtr m) {
                const bool active = m->nav_state == px4_msgs::msg::VehicleStatus::NAVIGATION_STATE_OFFBOARD &&
                                    m->arming_state == px4_msgs::msg::VehicleStatus::ARMING_STATE_ARMED;
                if (restart_ && active_ && !active && started_) {
                    // Without this the clock runs on while PX4 flies, and the next engagement gets a reference far away.
                    started_ = false; done_reported_ = false; t_prev_ = 0.0; t_end_wall_ = -1.0;
                    gov_.reset();
                    RCLCPP_WARN(get_logger(), "Left offboard: the scenario restarts at the next engagement.");
                }
                active_ = active;
            });
        // The controller's wind estimate (indices 44..46 of /unified/diag), for the
        // governor's airspeed cap.
        diag_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
            "/unified/diag", 10, [this](std_msgs::msg::Float64MultiArray::SharedPtr m) {
                if (m->data.size() > 46) { wind_ = Eigen::Vector3d(m->data[44], m->data[45], m->data[46]); }
                // after a fault: the survivable airspeed band and the airspeed (underspeed and envelope protection)
                if (m->data.size() > 76 && (m->data[75] > 0.0 || m->data[76] > 0.0)) {
                    gov_.setAirspeedBand(m->data[75], m->data[76]);
                    gov_.setAirspeed(m->data[47]);
                }
            });
        pub_ = create_publisher<trajectory_msgs::msg::MultiDOFJointTrajectoryPoint>("command/trajectory", 10);
        seg_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/unified/reference_info", 10);
        timer_ = create_wall_timer(10ms, [this]() { tick(); });
        RCLCPP_INFO(get_logger(), "Envelope trajectory '%s', takeoff to +%.1f m at %.1f m/s.",
                    scenario_.c_str(), takeoff_alt_, climb_rate_);
    }

private:
    void tick() {
        if (!have_odom_) { return; }
        if (!started_) {
            if (!active_) { return; }
            traj_ = unified::EnvelopeTrajectory::scenario(scenario_, p_, takeoff_alt_, climb_rate_, yaw_);
            t0_ = now();
            started_ = true;
            z_ground_ = p_.z();   // where the scenario starts; engaged in the air, the height is under-estimated and the dive refused
            RCLCPP_INFO(get_logger(), "Started at (%.2f, %.2f, %.2f), heading %.1f deg, %.1f s long.",
                        p_.x(), p_.y(), p_.z(), yaw_ * 180.0 / M_PI, traj_.duration());
        }
        const double t_wall = (now() - t0_).seconds();
        const double dt = std::clamp(t_wall - t_prev_, 0.0, 0.05);
        t_prev_ = t_wall;
        gov_.setHeightAboveGround(p_.z() - z_ground_);
        const unified::RefPoint r = gov_.step(traj_, t_wall, dt, p_, wind_);
        // Scenario clock (= wall clock when the governor is off). Governed, it stops
        // at the end of the trajectory; past that it runs on with the wall clock so
        // the completion logic downstream (here and in the recorder) still fires.
        double t = gov_.tau();
        if (gov_.config().enable) {
            if (t >= traj_.duration() && t_end_wall_ < 0.0) { t_end_wall_ = t_wall; }
            if (t_end_wall_ >= 0.0) { t = traj_.duration() + (t_wall - t_end_wall_); }
        }
        trajectory_msgs::msg::MultiDOFJointTrajectoryPoint m;
        geometry_msgs::msg::Transform tr;
        tr.translation.x = r.p.x(); tr.translation.y = r.p.y(); tr.translation.z = r.p.z();
        const Eigen::Quaterniond q(Eigen::AngleAxisd(r.psi, Eigen::Vector3d::UnitZ()));
        tr.rotation.w = q.w(); tr.rotation.x = q.x(); tr.rotation.y = q.y(); tr.rotation.z = q.z();
        m.transforms.push_back(tr);
        if (std::isfinite(r.pitch)) {   // a second transform: the attitude itself is imposed (wings level at this pitch)
            const Eigen::Quaterniond qi(Eigen::AngleAxisd(r.psi, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(r.pitch, Eigen::Vector3d::UnitY()));
            tr.rotation.w = qi.w(); tr.rotation.x = qi.x(); tr.rotation.y = qi.y(); tr.rotation.z = qi.z();
            m.transforms.push_back(tr);
        }
        if (gov_.divePhase() != dive_reported_) {
            dive_reported_ = gov_.divePhase();
            RCLCPP_WARN(get_logger(), "Dive recovery: phase %d (1 dive, 2 pull-out, 3 done) at height %.1f m.", dive_reported_, p_.z());
        }
        geometry_msgs::msg::Twist v;
        v.linear.x = r.v.x(); v.linear.y = r.v.y(); v.linear.z = r.v.z();
        m.velocities.push_back(v);
        geometry_msgs::msg::Twist a;
        a.linear.x = r.a.x(); a.linear.y = r.a.y(); a.linear.z = r.a.z();
        m.accelerations.push_back(a);
        m.time_from_start = rclcpp::Duration::from_seconds(t);
        pub_->publish(m);
        std_msgs::msg::Float64MultiArray info;
        // 8: the takeoff prefix's duration, so scenario time = t - info[8] (fault injection uses it)
        info.data = {now().seconds(), t, static_cast<double>(r.segment), r.speed, traj_.duration(), gov_.kappa(),
                     gov_.heightYield(), gov_.protecting() ? 1.0 : 0.0,
                     unified::EnvelopeTrajectory::takeoffPrefix(takeoff_alt_, climb_rate_)};
        seg_pub_->publish(info);
        if (t > traj_.duration() + 1.0 && !done_reported_) {
            RCLCPP_INFO(get_logger(), "Scenario complete.");
            done_reported_ = true;
        }
    }

    std::string scenario_;
    double takeoff_alt_ = 25.0, climb_rate_ = 1.5;
    unified::EnvelopeTrajectory traj_;
    unified::ReferenceGovernor gov_;
    int dive_reported_ = 0;
    double z_ground_ = 0.0;
    Eigen::Vector3d wind_ = Eigen::Vector3d::Zero();
    double t_prev_ = 0.0, t_end_wall_ = -1.0;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr diag_sub_;
    Eigen::Vector3d p_ = Eigen::Vector3d::Zero();
    double yaw_ = 0.0;
    bool have_odom_ = false, active_ = false, started_ = false, done_reported_ = false, restart_ = false;
    rclcpp::Time t0_;
    rclcpp::Subscription<px4_msgs::msg::VehicleOdometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<px4_msgs::msg::VehicleStatus>::SharedPtr status_sub_;
    rclcpp::Publisher<trajectory_msgs::msg::MultiDOFJointTrajectoryPoint>::SharedPtr pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr seg_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<EnvelopeTrajectoryNode>());
    rclcpp::shutdown();
    return 0;
}
