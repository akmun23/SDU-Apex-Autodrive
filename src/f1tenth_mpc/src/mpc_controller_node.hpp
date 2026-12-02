#pragma once
// Private controller class.
// The MPC consumes synchronized localization and permitted sensor inputs,
// then directly publishes steering and normalized throttle.

#include "mpc_cycle.h"
#include "mpc_control_time_predictor.hpp"
#include "mpc_drive_command.hpp"
#include "mpc_publication_deadline.hpp"
#include "mpc_plant_snapshot.hpp"
#include "mpc_state_synchronizer.hpp"
#include "mpc_trajectory_io.hpp"
#include "unity_source_plant.hpp"
#include "vehicle_model.h"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <sdu_apex_msgs/msg/drive_command.hpp>
#include <sdu_apex_msgs/msg/unity_plant_state.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#endif

namespace f1tenth_mpc {
namespace controller_detail {

constexpr std::uint32_t kUnityPlantStateSchemaVersion = 12;
constexpr int64_t kBridgeControlPeriodNs = 25'000'000;
inline int64_t steady_time_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline double clamp(double value, double lower, double upper)
{
    return std::min(std::max(value, lower), upper);
}

using Waypoint = MpcTrajectorySample_t;

}  // namespace controller_detail
using namespace controller_detail;

class MpcControllerNode final : public rclcpp::Node {
public:
    explicit MpcControllerNode(const rclcpp::NodeOptions & options)
        : Node("mpc_controller_node", options)
    {
        enabled_ = declare_parameter<bool>("enabled", false);
        odom_topic_ = declare_parameter<std::string>("odom_topic", "/odom");
        pose_topic_ = declare_parameter<std::string>(
            "pose_topic", "/current_map_pose");
        drive_command_topic_ = declare_parameter<std::string>(
            "drive_command_topic", "/mpc/drive_command");
        path_frame_ = declare_parameter<std::string>("path_frame", "map");
        command_frame_ = declare_parameter<std::string>("command_frame", "base_link");
        trajectory_file_ = declare_parameter<std::string>("trajectory_file", "");
        state_extrapolation_max_s_ = std::clamp(
            declare_parameter<double>("state_extrapolation_max_s", 0.12),
            0.0, 0.5);
        state_stale_fault_grace_s_ = std::clamp(
            declare_parameter<double>("state_stale_fault_grace_s", 0.5),
            0.0, 2.0);
        state_freshness_guard_ = MpcStateFreshnessGuard(
            state_stale_fault_grace_s_);
        unity_plant_state_topic_ = declare_parameter<std::string>(
            "unity_plant_state_topic", "/odom/unity_plant_state");
        control_time_predictor_config_.maximum_state_age_s =
            state_extrapolation_max_s_;
        control_time_predictor_config_.maximum_prediction_lead_s =
            std::clamp(declare_parameter<double>(
                "maximum_command_publication_lead_s", 0.500), 0.0, 0.750);
        control_time_predictor_config_.model_integration_step_s =
            TIME_STEP_SECONDS;
        pose_odom_max_skew_s_ = std::clamp(
            declare_parameter<double>("pose_odom_max_skew_s", 0.12),
            0.0, 0.5);
        MpcSyncConfig sync_config;
        sync_config.max_pose_odom_skew_s = pose_odom_max_skew_s_;
        sync_config.max_state_age_s = state_extrapolation_max_s_;
        state_synchronizer_ = MpcStateSynchronizer(sync_config);
        startup_path_max_distance_m_ = std::max(
            0.0, declare_parameter<double>("startup_path_max_distance_m", 0.80));
        startup_path_heading_tolerance_rad_ = std::max(
            0.0, declare_parameter<double>("startup_path_heading_tolerance_rad", 0.75));

        if (enabled_) {
            drive_command_pub_ = create_publisher<sdu_apex_msgs::msg::DriveCommand>(
                drive_command_topic_, rclcpp::QoS(rclcpp::KeepLast(2)));
        }
        // State is time-sensitive: if executor/DDS scheduling falls behind,
        // drop old samples instead of replaying them as current control input.
        control_callback_group_ = create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive, false);
        const auto latest_state_qos = rclcpp::SensorDataQoS().keep_last(1);
        pose_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
            pose_topic_, latest_state_qos,
            std::bind(&MpcControllerNode::pose_callback, this, std::placeholders::_1));
        odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            odom_topic_, latest_state_qos,
            std::bind(&MpcControllerNode::odom_callback, this, std::placeholders::_1));
        unity_plant_state_sub_ =
            create_subscription<sdu_apex_msgs::msg::UnityPlantState>(
                unity_plant_state_topic_, latest_state_qos,
                std::bind(&MpcControllerNode::unity_plant_state_callback, this,
                          std::placeholders::_1));
        bridge_request_command_sub_ =
            create_subscription<sdu_apex_msgs::msg::DriveCommand>(
                "/odom/bridge_request_command", rclcpp::QoS(100),
                [this](sdu_apex_msgs::msg::DriveCommand::ConstSharedPtr message) {
                    const rclcpp::Time stamp(message->header.stamp,
                        get_clock()->get_clock_type());
                    std::lock_guard<std::mutex> lock(command_history_mutex_);
                    command_history_.push({stamp.nanoseconds(),
                        message->steering_angle_rad,
                        message->throttle_normalized, true});
                });
        auto declare_weight = [this](const char * name, float fallback) {
            return static_cast<float>(declare_parameter<double>(name, fallback));
        };
        /* Keep parameter defaults identical to the canonical competition
         * YAML. A missing/renamed config must not silently select a different
         * steering/yaw objective than saved-state replay and production. */
        cycle_config_.model.weight_e_y = declare_weight("weight_e_y", 4000.0f);
        cycle_config_.model.weight_e_psi = declare_weight("weight_e_psi", 1500.0f);
        cycle_config_.model.weight_u = declare_weight("weight_u", 35.0f);
        cycle_config_.model.weight_u_overspeed = declare_weight(
            "weight_u_overspeed", 20.0f);
        cycle_config_.model.overspeed_curvature_gain_m = declare_weight(
            "overspeed_curvature_gain_m", 0.5f);
        cycle_config_.model.underspeed_curvature_gain_m = declare_weight(
            "underspeed_curvature_gain_m", 0.0f);
        cycle_config_.model.lateral_curvature_gain_m = declare_weight(
            "lateral_curvature_gain_m", 0.0f);
        cycle_config_.model.heading_curvature_gain_m = declare_weight(
            "heading_curvature_gain_m", 0.0f);
        cycle_config_.model.weight_grip_loss = declare_weight(
            "weight_grip_loss", 200.0f);
        cycle_config_.model.grip_loss_tolerance = declare_weight(
            "grip_loss_tolerance", 0.2f);
        cycle_config_.model.weight_v = declare_weight("weight_v", 5.0f);
        cycle_config_.model.weight_r = declare_weight("weight_r", 7.8125f);
        cycle_config_.model.weight_steering_command = declare_weight(
            "weight_steering_command", 3.0f);
        cycle_config_.model.weight_steering_target = declare_weight(
            "weight_steering_target", 5.0f);
        cycle_config_.model.weight_throttle_command = declare_weight(
            "weight_throttle_command", 0.1f);
        cycle_config_.model.weight_steering_slew = declare_weight(
            "weight_steering_slew", 2000.0f);
        cycle_config_.model.weight_throttle_slew = declare_weight(
            "weight_throttle_slew", 50.0f);
        cycle_config_.model.startup_nominal_throttle_seed = static_cast<float>(
            declare_parameter<double>("startup_nominal_throttle_seed", 0.25));
        cycle_config_.model.terminal_multiplier = declare_weight(
            "terminal_multiplier", 3.0f);
        cycle_config_.sqp_iterations = std::clamp<int>(
            declare_parameter<int>("sqp_iterations", 4), 1, 16);
        cycle_config_.derivative_force_substeps =
            declare_parameter<int>("derivative_force_substeps", 0);
        if (cycle_config_.derivative_force_substeps < 0 ||
            cycle_config_.derivative_force_substeps > 5)
            throw std::runtime_error("derivative_force_substeps must be in [0,5]");
        cycle_config_.sqp_violation_penalty = static_cast<float>(
            declare_parameter<double>("sqp_violation_penalty", 1.e6));
        if (!std::isfinite(cycle_config_.sqp_violation_penalty) ||
            cycle_config_.sqp_violation_penalty <= 0.f ||
            cycle_config_.sqp_violation_penalty > 1.e9f)
            throw std::runtime_error("sqp_violation_penalty must be in (0,1e9]");
        cycle_config_.sqp_accuracy_tolerance = static_cast<float>(
            declare_parameter<double>("sqp_accuracy_tolerance", 0.05));
        if (!std::isfinite(cycle_config_.sqp_accuracy_tolerance) ||
            cycle_config_.sqp_accuracy_tolerance <= 0.f ||
            cycle_config_.sqp_accuracy_tolerance > 1.f)
            throw std::runtime_error("sqp_accuracy_tolerance must be in (0,1]");
        cycle_config_.publication_far_tolerance_m = static_cast<float>(
            declare_parameter<double>("publication_far_tolerance_m", 0.0));
        cycle_config_.publication_tolerance_start_stage = static_cast<int>(
            declare_parameter<int64_t>("publication_tolerance_start_stage", 12));
        if (!std::isfinite(cycle_config_.publication_far_tolerance_m) ||
            cycle_config_.publication_far_tolerance_m < 0.f ||
            cycle_config_.publication_tolerance_start_stage < 0 ||
            cycle_config_.publication_tolerance_start_stage >= PREDICTION_HORIZON)
            throw std::runtime_error(
                "publication tolerance must be >= 0 with a start stage inside the horizon");
        actuator_steering_limit_rad_ = declare_parameter<double>(
            "max_steering_rad", SOURCE_MAX_STEERING_RAD);
        cycle_config_.model.max_steering_rad = static_cast<float>(
            actuator_steering_limit_rad_);
        cycle_config_.model.corridor_margin_m = static_cast<float>(
            declare_parameter<double>("corridor_margin_m",
                                      MPC_DEFAULT_WALL_CLEARANCE_M));
        cycle_config_.model.corridor_preview_halfwidth_m = static_cast<float>(
            declare_parameter<double>("corridor_preview_halfwidth_m", 0.10));
        cycle_config_.model.jacobian_threads = static_cast<int>(std::clamp<long>(
            declare_parameter<int>("jacobian_threads", 8), 0L,
            MPC_CYCLE_MAX_JACOBIAN_THREADS));
        const double cycle_budget_ms = declare_parameter<double>(
            "cycle_budget_ms", 22.0);
        if (!std::isfinite(cycle_budget_ms) || cycle_budget_ms < 0.0) {
            throw std::runtime_error(
                "cycle_budget_ms must be finite and nonnegative");
        }
        cycle_config_.max_cycle_time_us = cycle_budget_ms * 1000.0;
        end_to_end_cycle_budget_ms_ = declare_parameter<double>(
            "end_to_end_cycle_budget_ms", 22.0);
        if (!mpc_publication_budget_valid(end_to_end_cycle_budget_ms_))
            throw std::runtime_error("end-to-end budget must be positive and at most 22 ms");
        RCLCPP_INFO(get_logger(),
            "Source SQP: max_iterations=%d violation_penalty=%.3g budget=%.1f/%.1fms",
            cycle_config_.sqp_iterations,cycle_config_.sqp_violation_penalty,
            cycle_config_.max_cycle_time_us/1000.,end_to_end_cycle_budget_ms_);
        mpc_cycle_memory_reset(&cycle_memory_);
        trajectory_loaded_ = load_trajectory(trajectory_file_);
        if (!trajectory_loaded_) {
            RCLCPP_ERROR(get_logger(),
                "MPC has no valid trajectory; controller remains inhibited");
        }
        if (!enabled_) {
            RCLCPP_WARN(get_logger(),
                "MPC is inactive; no command publisher is created");
        } else {
            /* A persistent control thread reuses one OpenMP worker team.
             * Migration across four executor threads creates four separate
             * eight-worker teams. Sensors use the component executor. */
            control_timer_ = create_wall_timer(
                std::chrono::milliseconds(5),
                std::bind(&MpcControllerNode::control_timer_callback, this),
                control_callback_group_);
            rclcpp::ExecutorOptions options;
            options.context = get_node_base_interface()->get_context();
            control_executor_ =
                std::make_unique<rclcpp::executors::SingleThreadedExecutor>(options);
            control_executor_->add_callback_group(
                control_callback_group_, get_node_base_interface());
            control_thread_ = std::thread([this] {
                control_executor_->spin();
            });
        }
    }

    ~MpcControllerNode() override
    {
        if (control_timer_) control_timer_->cancel();
        if (control_executor_) control_executor_->cancel();
        if (control_thread_.joinable()) control_thread_.join();
    }

private:
    bool load_trajectory(const std::string & path)
    {
        if (path.empty()) {
            return false;
        }
        std::ifstream input(path);
        if (!input.is_open()) {
            RCLCPP_ERROR(get_logger(), "Cannot open MPC trajectory: %s", path.c_str());
            return false;
        }

        try {
            trajectory_ = read_mpc_trajectory(input, &track_length_m_);
        } catch (const std::exception &error) {
            RCLCPP_ERROR(get_logger(), "Invalid MPC trajectory '%s': %s",
                         path.c_str(), error.what());
            trajectory_.clear();
            track_length_m_ = 0.0;
            return false;
        }
        RCLCPP_INFO(get_logger(),
            "Loaded MPC trajectory from '%s' with %zu points (%.2f m)",
            trajectory_file_.c_str(), trajectory_.size(), track_length_m_);
        return true;
    }

    void update_progress(const MpcPathProjection_t & projection)
    {
        if (!progress_initialized_) {
            progress_initialized_ = true;
            last_closest_index_ = projection.segment;
            last_projected_s_ = projection.s;
            return;
        }
        double unwrapped_s = projection.s;
        while (unwrapped_s - last_projected_s_ < -0.5 * track_length_m_)
            unwrapped_s += track_length_m_;
        while (unwrapped_s - last_projected_s_ > 0.5 * track_length_m_)
            unwrapped_s -= track_length_m_;
        last_projected_s_ = unwrapped_s;
        last_closest_index_ = projection.segment;
    }

    int64_t publish_command(
        const MpcCycleCycleResult_t &result, int64_t epoch_ns, int64_t callback_steady_ns)
    {
        sdu_apex_msgs::msg::DriveCommand command;
        const rclcpp::Time command_time = now();
        command.header.stamp = command_time;
        command.header.frame_id = command_frame_;
        command.plan_start_ns = epoch_ns;
        if (command_time.nanoseconds() >= epoch_ns) return 0;
        for (int k = 0; k < result.candidate_control_count; ++k) {
            const auto &control = result.candidate_controls[k];
            MpcDriveCommand bounded{};
            if (!bound_mpc_drive_command(control.steering_target_rad, control.throttle_command,
                    actuator_steering_limit_rad_, &bounded)) return 0;
            if (k == 0) {
                command.steering_angle_rad = bounded.steering_target_rad;
                command.throttle_normalized = bounded.throttle_normalized;
            } else {
                command.steering_tail_rad.push_back(bounded.steering_target_rad);
                command.throttle_tail_normalized.push_back(bounded.throttle_normalized);
            }
        }
        if (!mpc_publish_before_deadline(callback_steady_ns, end_to_end_cycle_budget_ms_,
                nullptr, [] { return steady_time_ns(); },
                [&] { drive_command_pub_->publish(command); })) return 0;

        const auto start = issued_schedule_.lower_bound(epoch_ns - kBridgeControlPeriodNs / 2);
        issued_schedule_.erase(start, issued_schedule_.end());
        issued_schedule_[epoch_ns] = {epoch_ns, command.steering_angle_rad,
            command.throttle_normalized, true};
        for (std::size_t k = 0; k < command.steering_tail_rad.size(); ++k) {
            const int64_t stamp = epoch_ns + static_cast<int64_t>(k + 1) * kBridgeControlPeriodNs;
            issued_schedule_[stamp] = {stamp, command.steering_tail_rad[k],
                command.throttle_tail_normalized[k], true};
        }
        last_published_command_stamp_ns_ = command_time.nanoseconds();
        return last_published_command_stamp_ns_;
    }

    void report_control_fault(const char *reason)
    {
        RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),1000,"%s",reason);
    }

    bool actuator_subscription_matched() const
    {
        if (!drive_command_pub_) return false;
        const auto endpoints = get_subscriptions_info_by_topic(
            drive_command_topic_);
        return std::any_of(
            endpoints.begin(), endpoints.end(), [](const auto & endpoint) {
                return endpoint.endpoint_type() ==
                        rclcpp::EndpointType::Subscription &&
                    endpoint.node_name() == "autodrive_actuator_interface";
            });
    }

    static const char * cycle_status_name(MpcCycleCycleStatus_t status)
    {
        switch (status) {
        case MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE: return "accepted_feasible";
        case MPC_CYCLE_CYCLE_REJECTED_INPUT: return "rejected_input";
        case MPC_CYCLE_CYCLE_REJECTED_SOLVER: return "rejected_solver";
        case MPC_CYCLE_CYCLE_REJECTED_NONLINEAR_ROLLOUT:
            return "rejected_nonlinear_rollout";
        case MPC_CYCLE_CYCLE_WAITING_FOR_SOLVER_BUDGET:
            return "waiting_for_solver_budget";
        }
        return "unknown";
    }

    void pose_callback(const geometry_msgs::msg::PoseStamped::SharedPtr message)
    {
        if (!message->header.frame_id.empty() && message->header.frame_id != path_frame_) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                "Rejected MPC pose frame '%s'; expected '%s'",
                message->header.frame_id.c_str(), path_frame_.c_str());
            return;
        }
        const auto & q = message->pose.orientation;
        const double yaw = std::atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        if (!std::isfinite(message->pose.position.x) ||
            !std::isfinite(message->pose.position.y) || !std::isfinite(yaw)) {
            return;
        }
        rclcpp::Time stamp(message->header.stamp, get_clock()->get_clock_type());
        if (stamp.nanoseconds() <= 0) stamp = now();
        std::lock_guard<std::mutex> lock(state_mutex_);
        const auto status = state_synchronizer_.set_map_pose({
            stamp.nanoseconds(), message->pose.position.x,
            message->pose.position.y, yaw});
        if (status != MpcSyncStatus::kOk) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "MPC map-pose handoff rejected: %s",
                MpcStateSynchronizer::status_name(status));
        }
    }

    void unity_plant_state_callback(
        const sdu_apex_msgs::msg::UnityPlantState::SharedPtr message)
    {
        if (message->state_schema_version != kUnityPlantStateSchemaVersion ||
            message->state_origin != 1 ||
            message->header.stamp.sec < 0 ||
            (message->header.stamp.sec == 0 && message->header.stamp.nanosec == 0)) {
            return;
        }
        const auto finite_array = [](const auto & values) {
            return std::all_of(values.begin(), values.end(),
                [](double value) { return std::isfinite(value); });
        };
        if (!finite_array(message->wheel_omega_radps) ||
            !finite_array(message->suspension_jounce_m) ||
            !finite_array(message->low_forward_speed_time_s) ||
            !finite_array(message->low_side_speed_time_s) ||
            !std::isfinite(message->body_height_m) ||
            !std::isfinite(message->body_height_rate_mps) ||
            !std::isfinite(message->roll_rad) ||
            !std::isfinite(message->roll_rate_radps) ||
            !std::isfinite(message->pitch_rad) ||
            !std::isfinite(message->pitch_rate_radps) ||
            !std::isfinite(message->physical_steering_rad) ||
            !std::isfinite(message->longitudinal_velocity_mps) ||
            !std::isfinite(message->lateral_velocity_rear_axle_mps) ||
            !std::isfinite(message->yaw_rate_radps) ||
            !std::isfinite(message->delayed_steering_command_1_normalized) ||
            !std::isfinite(message->delayed_steering_command_2_normalized) ||
            !std::isfinite(message->delayed_throttle_command_1_normalized) ||
            !std::isfinite(message->delayed_throttle_command_2_normalized)) {
            return;
        }
        if (message->delayed_steering_command_1_normalized < -1.0 ||
            message->delayed_steering_command_1_normalized > 1.0 ||
            message->delayed_steering_command_2_normalized < -1.0 ||
            message->delayed_steering_command_2_normalized > 1.0 ||
            message->throttle_command_normalized < 0.0 ||
            message->throttle_command_normalized > 1.0 ||
            message->delayed_throttle_command_1_normalized < 0.0 ||
            message->delayed_throttle_command_1_normalized > 1.0 ||
            message->delayed_throttle_command_2_normalized < 0.0 ||
            message->delayed_throttle_command_2_normalized > 1.0) {
            return;
        }
        const int64_t stamp_ns = rclcpp::Time(
            message->header.stamp, get_clock()->get_clock_type()).nanoseconds();
        if (stamp_ns <= 0) return;
        std::lock_guard<std::mutex> lock(unity_plant_state_mutex_);
        if (stamp_ns < unity_plant_state_stamp_ns_) {
            return;
        }
        latest_unity_plant_state_ = *message;
        unity_plant_state_stamp_ns_ = stamp_ns;
    }

    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr message)
    {
        const auto & odom_pose = message->pose.pose;
        const auto & q = odom_pose.orientation;
        const double odom_yaw = std::atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        rclcpp::Time odom_stamp(
            message->header.stamp, get_clock()->get_clock_type());
        if (!std::isfinite(odom_pose.position.x) ||
            !std::isfinite(odom_pose.position.y) || !std::isfinite(odom_yaw) ||
            !std::isfinite(message->twist.twist.linear.x) ||
            !std::isfinite(message->twist.twist.linear.y) ||
            !std::isfinite(message->twist.twist.angular.z)) {
            std::lock_guard<std::mutex> lock(state_mutex_);
            latest_odom_ingest_status_ = MpcSyncStatus::kInvalidInput;
            ++odom_generation_;
            return;
        }
        if (odom_stamp.nanoseconds() <= 0) odom_stamp = now();

        if (!enabled_) return;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            latest_odom_ingest_status_ = state_synchronizer_.push_odometry({
                odom_stamp.nanoseconds(), odom_pose.position.x,
                odom_pose.position.y, odom_yaw,
                message->twist.twist.linear.x,
                message->twist.twist.linear.y,
                message->twist.twist.angular.z});
            ++odom_generation_;
        }
    }

    void control_timer_callback()
    {
        const double callback_start_monotonic_us =
            mpc_cycle_monotonic_time_us();
        const int64_t callback_steady_ns = steady_time_ns();
        double cycle_budget_us = end_to_end_cycle_budget_ms_ * 1000.0;
        if (cycle_config_.max_cycle_time_us > 0.0)
            cycle_budget_us = std::min(
                cycle_budget_us, cycle_config_.max_cycle_time_us);
        const double callback_deadline_us =
            callback_start_monotonic_us + cycle_budget_us;
        if (!enabled_) return;
        // Only this control thread writes the snapshot. The map subscription
        // atomically publishes a new immutable grid, which will become
        // authoritative on the next control cycle. This pins every sweep
        // of one two-pass SQP to the identical map and removes repeated
        // shared_ptr atomics from the nonlinear simulation inner loop.

        const auto handle_stale_state = [this](
            const MpcSynchronizedState &stale_state,
            int64_t control_steady_stamp_ns) {
            const MpcFreshnessDecision decision = state_freshness_guard_.observe(
                MpcSyncStatus::kStateTooOld, control_steady_stamp_ns);
            if (decision == MpcFreshnessDecision::kWaitForFreshState) {
                const double stale_wait_s =
                    state_freshness_guard_.stale_duration_s(
                        control_steady_stamp_ns);
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 250,
                    "MPC waiting for fresh legal state after transport delay "
                    "(sample_age=%.1f ms, wait=%.1f/%.1f ms)",
                    stale_state.source_age_s * 1000.0,
                    stale_wait_s * 1000.0,
                    state_stale_fault_grace_s_ * 1000.0);
                return;
            }
            report_control_fault(
                "legal vehicle state remained stale beyond configured grace");
        };

        const auto handle_epoch_wait = [&](MpcSyncStatus status) {
            const auto decision = state_freshness_guard_.observe(
                status, steady_time_ns());
            if (decision == MpcFreshnessDecision::kFault) {
                report_control_fault("odometry/localization epoch bracket unavailable beyond grace");
                return;
            }
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "MPC waiting for matching odometry/localization epochs: %s",
                MpcStateSynchronizer::status_name(status));
        };

        /* The development recorder also subscribes to drive_command, so a
         * publisher subscriber-count check is not sufficient. Wait for the
         * actuator endpoint itself before spending a solve or publishing a
         * plan that cannot reach Unity. DDS discovery can complete after the
         * component's first timer callbacks. */
        if (!actuator_subscription_matched()) {
            if (!waiting_for_actuator_) {
                RCLCPP_WARN(get_logger(),
                    "MPC waiting for the actuator command subscription to match");
                waiting_for_actuator_ = true;
            }
            return;
        }
        if (waiting_for_actuator_) {
            RCLCPP_INFO(get_logger(),
                "MPC actuator command subscription is matched; enabling solves");
            waiting_for_actuator_ = false;
        }

        std::uint64_t odom_generation = 0;
        MpcSyncStatus odom_status = MpcSyncStatus::kMissingOdom;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            odom_generation = odom_generation_;
            odom_status = latest_odom_ingest_status_;
        }
        if (odom_generation == last_control_odom_generation_) {
            if (state_initialized_) {
                const int64_t freshness_ros_ns = now().nanoseconds();
                const int64_t freshness_steady_ns = steady_time_ns();
                MpcSynchronizedState freshness_state;
                MpcSyncStatus freshness_status;
                {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    freshness_status = state_synchronizer_.synchronize(
                        freshness_ros_ns, &freshness_state);
                }
                if (freshness_status == MpcSyncStatus::kStateTooOld) {
                    handle_stale_state(freshness_state, freshness_steady_ns);
                } else if (freshness_status == MpcSyncStatus::kOk) {
                    state_freshness_guard_.observe(
                        MpcSyncStatus::kOk, freshness_steady_ns);
                } else if (freshness_status == MpcSyncStatus::kMapPoseFutureOfOdom ||
                           freshness_status == MpcSyncStatus::kNoOdomBracket) {
                    handle_epoch_wait(freshness_status);
                } else {
                    report_control_fault(
                        "MPC legal state became unsynchronizable while waiting "
                        "for a new odometry sample");
                }
            }
            return;
        }

        if (!trajectory_loaded_) {
            report_control_fault("MPC requires a valid trajectory");
            return;
        }
        if (odom_status != MpcSyncStatus::kOk) {
            report_control_fault(
                "MPC rejected uncertain legal odometry sample");
            return;
        }

        MpcSynchronizedState coherent_state;
        MpcSyncStatus sync_status;
        const rclcpp::Time control_ros_time = now();
        const int64_t control_stamp_ns = control_ros_time.nanoseconds();
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            odom_generation = odom_generation_;
            sync_status = latest_odom_ingest_status_;
            if (sync_status == MpcSyncStatus::kOk)
                sync_status = state_synchronizer_.synchronize(control_stamp_ns, &coherent_state);
        }
        if (sync_status != MpcSyncStatus::kOk) {
            if (sync_status == MpcSyncStatus::kMapPoseFutureOfOdom ||
                sync_status == MpcSyncStatus::kNoOdomBracket) {
                // Retry this odometry generation when its independent pose
                // callback arrives. No solve may use nearest-epoch data.
                handle_epoch_wait(sync_status);
                return;
            }
            if (!state_initialized_ &&
                sync_status == MpcSyncStatus::kMissingMapPose) {
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                    "MPC waiting for its first localized map pose");
                return;
            }
            if (sync_status == MpcSyncStatus::kStateTooOld) {
                handle_stale_state(coherent_state, steady_time_ns());
                return;
            }
            state_freshness_guard_.reset();
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "MPC waiting for legal state input: %s",
                MpcStateSynchronizer::status_name(sync_status));
            // Do not keep racing on stale odometry/localization. The direct
            // controller-fault path below publishes no replacement command.
            const std::string reason = std::string(
                "MPC rejected unsynchronized legal state: ") +
                MpcStateSynchronizer::status_name(sync_status);
            report_control_fault(reason.c_str());
            return;
        }
        state_initialized_ = true;
        MpcPathProjection_t projection{};
        const std::size_t previous_segment = progress_initialized_ ?
            last_closest_index_ : std::numeric_limits<std::size_t>::max();
        if (!mpc_trajectory_project(trajectory_.data(), trajectory_.size(),
                track_length_m_, coherent_state.map_x, coherent_state.map_y,
                coherent_state.map_yaw, previous_segment, 160, &projection)) {
            report_control_fault("MPC could not project uncertain pose");
            return;
        }
        if (!startup_path_validated_) {
            if (projection.distance > startup_path_max_distance_m_ ||
                std::abs(projection.heading_error) > startup_path_heading_tolerance_rad_) {
                report_control_fault("MPC startup pose is not yet aligned");
                return;
            }
            startup_path_validated_ = true;
        }
        MpcCommandHistory command_history_snapshot;
        {
            std::lock_guard<std::mutex> lock(command_history_mutex_);
            command_history_snapshot = command_history_;
        }
        MpcCommandHistoryEntry source_request_command{};
        if (!command_history_snapshot.latest_at_or_before(
                coherent_state.source_stamp_ns, &source_request_command) ||
            source_request_command.stamp_ns != coherent_state.source_stamp_ns) {
            // Reliable DDS topics still have independent callback ordering.
            // Retry the same source epoch; publication is not application.
            handle_epoch_wait(MpcSyncStatus::kNoOdomBracket);
            return;
        }
        MpcCommandHistoryEntry latest_request{};
        if (!command_history_snapshot.at(command_history_snapshot.size() - 1, &latest_request))
            return;
        constexpr int64_t half_period_ns = kBridgeControlPeriodNs / 2;
        const int64_t scheduling_lead_ns = static_cast<int64_t>(cycle_budget_us * 1000.) + 2'000'000;
        const bool startup = last_published_command_stamp_ns_ == 0;
        auto candidate_command_stamp_ns = startup ? coherent_state.source_stamp_ns :
            mpc_next_bridge_request_epoch(latest_request.stamp_ns,
                std::max(first_command_epoch_ns_ + half_period_ns, control_stamp_ns + scheduling_lead_ns),
                kBridgeControlPeriodNs);
        if (candidate_command_stamp_ns <= 0) return;
        issued_schedule_.erase(issued_schedule_.begin(),
            issued_schedule_.upper_bound(latest_request.stamp_ns + half_period_ns));
        for (int64_t stamp = latest_request.stamp_ns + kBridgeControlPeriodNs;
                stamp < candidate_command_stamp_ns; stamp += kBridgeControlPeriodNs) {
            auto stage = issued_schedule_.upper_bound(stamp + half_period_ns);
            MpcCommandHistoryEntry command{stamp, 0., 0., true};
            if (stage != issued_schedule_.begin() && stamp - (--stage)->first < half_period_ns)
                command = stage->second;
            command.stamp_ns = stamp;
            command_history_snapshot.push(command);
        }
        state_freshness_guard_.observe(MpcSyncStatus::kOk, steady_time_ns());
        sdu_apex_msgs::msg::UnityPlantState unity_plant_snapshot;
        {
            std::lock_guard<std::mutex> lock(unity_plant_state_mutex_);
            if (unity_plant_state_stamp_ns_ == coherent_state.source_stamp_ns)
                unity_plant_snapshot = latest_unity_plant_state_;
        }
        if (!unity_plant_snapshot.state_schema_version) return;
        const bool corrected_state = unity_plant_snapshot.sensor_corrected_state_mask != 0;
        if (!corrected_state && !startup) {
            // Keep the current schedule's expiration tied to sensed motion.
            last_control_odom_generation_ = odom_generation;
            return;
        }
        MpcControlTimePrediction control_time_prediction{};
        MpcModelState_t source_time_plant{};
        seed_odometry_plant_snapshot(unity_plant_snapshot,
            cycle_config_.model.max_steering_rad, source_time_plant);
        auto prediction_status = MpcControlTimeStatus::kOk;
        if (startup) {
            // Freeze the stationary observation until the first plan is ready.
            control_time_prediction.state = coherent_state;
            control_time_prediction.projection = projection;
            control_time_prediction.plant_state = source_time_plant;
        } else {
            prediction_status = predict_to_control_time(
                MpcControlTimeMode::kAcceptedModelCommandHistory,
                coherent_state, candidate_command_stamp_ns, command_history_snapshot,
                trajectory_.data(), trajectory_.size(), track_length_m_, projection.segment,
                &projection, &source_time_plant, coherent_state.source_stamp_ns, projection.s,
                control_time_predictor_config_, &control_time_prediction);
        }
        if (prediction_status != MpcControlTimeStatus::kOk) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "MPC command-time prediction rejected state: %s",
                control_time_status_name(prediction_status));
            report_control_fault("MPC command-time state prediction is uncertain");
            return;
        }
        last_control_odom_generation_ = odom_generation;
        const MpcSynchronizedState &command_time_state =
            control_time_prediction.state;
        const MpcPathProjection_t &command_time_projection =
            control_time_prediction.projection;
        update_progress(command_time_projection);

        MpcCycleState_t state{};
        state.plant = control_time_prediction.plant_state;
        state.plant.e_y = static_cast<float>(command_time_projection.lateral_error);
        state.plant.e_psi = static_cast<float>(command_time_projection.heading_error);
        state.plant.u = static_cast<float>(std::max(0.0, command_time_state.u));
        state.plant.v = static_cast<float>(command_time_state.v);
        state.plant.r = static_cast<float>(command_time_state.yaw_rate);

        const bool use_warm_start = mpc_observation_uses_warm_start(corrected_state,
            coherent_state.source_stamp_ns, warm_source_ns_);
        MpcCycleMemory_t candidate_memory = use_warm_start ? cycle_memory_ : MpcCycleMemory_t{};
        MpcCycleConfiguration_t cycle_configuration = cycle_config_;
        cycle_configuration.command_epoch_ns = candidate_command_stamp_ns;
        cycle_configuration.solve_to_stationarity = startup;
        cycle_configuration.absolute_deadline_monotonic_us = callback_deadline_us;
        MpcCycleCycleResult_t result{};
        const auto status = mpc_cycle_solve(&state, last_projected_s_, trajectory_.data(),
            trajectory_.size(), track_length_m_, TIME_STEP_SECONDS, PREDICTION_HORIZON,
            &cycle_configuration, &candidate_memory, &result);
        int64_t publication_start_ns = callback_steady_ns;
        if (startup && status == MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE) {
            publication_start_ns = steady_time_ns();
            const int64_t ready_ns = now().nanoseconds();
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                MpcSynchronizedState fresh;
                if (latest_odom_ingest_status_ != MpcSyncStatus::kOk ||
                    state_synchronizer_.synchronize(ready_ns, &fresh) != MpcSyncStatus::kOk)
                    return;
            }
            {
                std::lock_guard<std::mutex> lock(command_history_mutex_);
                if (!command_history_.at(command_history_.size() - 1, &latest_request))
                    return;
            }
            candidate_command_stamp_ns = mpc_next_bridge_request_epoch(latest_request.stamp_ns,
                std::max(ready_ns, latest_request.stamp_ns) + scheduling_lead_ns,
                kBridgeControlPeriodNs);
            candidate_memory.command_epoch_ns = candidate_command_stamp_ns;
        }
        if (status == MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE &&
            publish_command(result, candidate_command_stamp_ns, publication_start_ns)) {
            if (startup) first_command_epoch_ns_ = candidate_command_stamp_ns;
            cycle_memory_ = candidate_memory;
            warm_source_ns_ = corrected_state ? coherent_state.source_stamp_ns : 0;
        } else {
            const bool budget_miss = status == MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE ||
                status == MPC_CYCLE_CYCLE_WAITING_FOR_SOLVER_BUDGET;
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "Source SQP could not publish: status=%s, clearance=%.4f m",
                cycle_status_name(budget_miss ? MPC_CYCLE_CYCLE_WAITING_FOR_SOLVER_BUDGET
                                              : result.status),
                result.source_exact_nlp_final_original_margin_m);
        }
    }

    bool enabled_{};
    bool trajectory_loaded_{};
    bool startup_path_validated_{};
    bool progress_initialized_{};
    bool state_initialized_{};
    bool waiting_for_actuator_{};
    std::string odom_topic_;
    std::string pose_topic_;
    std::string path_frame_;
    std::string command_frame_;
    std::string trajectory_file_;
    std::string drive_command_topic_;
    MpcControlTimePredictorConfig control_time_predictor_config_{};
    double state_extrapolation_max_s_{};
    double state_stale_fault_grace_s_{0.5};
    double pose_odom_max_skew_s_{};
    double startup_path_max_distance_m_{};
    double startup_path_heading_tolerance_rad_{};
    double actuator_steering_limit_rad_{SOURCE_MAX_STEERING_RAD};
    double end_to_end_cycle_budget_ms_{20.0};
    int64_t last_published_command_stamp_ns_{};
    int64_t first_command_epoch_ns_{};
    double track_length_m_{};
    double last_projected_s_{};
    std::string unity_plant_state_topic_;

    std::size_t last_closest_index_{};
    MpcCycleConfiguration_t cycle_config_{};
    MpcCycleMemory_t cycle_memory_{};
    int64_t warm_source_ns_{};
    std::map<int64_t, MpcCommandHistoryEntry> issued_schedule_;
    std::vector<Waypoint> trajectory_;
    MpcStateSynchronizer state_synchronizer_;
    MpcStateFreshnessGuard state_freshness_guard_{};
    MpcSyncStatus latest_odom_ingest_status_{MpcSyncStatus::kMissingOdom};
    std::uint64_t odom_generation_{};
    std::uint64_t last_control_odom_generation_{};
    MpcCommandHistory command_history_;
    std::mutex state_mutex_;
    std::mutex command_history_mutex_;
    std::mutex unity_plant_state_mutex_;
    sdu_apex_msgs::msg::UnityPlantState latest_unity_plant_state_{};
    int64_t unity_plant_state_stamp_ns_{};
    rclcpp::Publisher<sdu_apex_msgs::msg::DriveCommand>::SharedPtr
        drive_command_pub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<sdu_apex_msgs::msg::UnityPlantState>::SharedPtr
        unity_plant_state_sub_;
    rclcpp::Subscription<sdu_apex_msgs::msg::DriveCommand>::SharedPtr
        bridge_request_command_sub_;
    rclcpp::CallbackGroup::SharedPtr control_callback_group_;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> control_executor_;
    std::thread control_thread_;
    rclcpp::TimerBase::SharedPtr control_timer_;
};

}  // namespace f1tenth_mpc
