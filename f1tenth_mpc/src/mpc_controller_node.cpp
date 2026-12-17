// ROS component implementation. Numerical MPC and replay remain separate.
#include "mpc_cycle.h"
#include "mpc_control_time_predictor.hpp"
#include "mpc_publication_deadline.hpp"
#include "mpc_state_synchronizer.hpp"
#include "mpc_trajectory_preparation.hpp"
#include "unity_source_plant.hpp"
#include "vehicle_model.h"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sdu_apex_msgs/msg/drive_command.hpp>
#include <sdu_apex_msgs/msg/unity_plant_state.hpp>
#include <std_msgs/msg/string.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <map>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace f1tenth_mpc {
namespace controller_detail {

constexpr std::uint32_t kUnityPlantStateSchemaVersion = 11;
constexpr int64_t kBridgeControlPeriodNs = 25'000'000;
inline double clamp(double value, double lower, double upper)
{
    return std::min(std::max(value, lower), upper);
}

using Waypoint = MpcTrajectorySample_t;

// Capture the host clock used by the publication gate and the diagnostic queue.
inline int64_t steady_time_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

class DiagnosticPublisherWorker
{
public:
    using Frame = std::variant<std::string, std::ostringstream>;

    explicit DiagnosticPublisherWorker(
        rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher);
    ~DiagnosticPublisherWorker();

    void enqueue(Frame frame);

private:
    void run();

    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::optional<Frame> pending_;
    bool stopping_{};
    std::thread worker_;
};

// Validate the command packet before the publication gate.
struct MpcDriveCommand {
    double steering_target_rad{};
    double throttle_normalized{};
};

/* Accept only the same 1e-6 numeric-roundoff tolerance used by the live
 * publisher, then clamp that representational overrun before publication. */
inline bool bound_mpc_drive_command(
    double steering_target_rad, double throttle_normalized,
    double steering_limit_rad, MpcDriveCommand * bounded)
{
    constexpr double kRoundoffTolerance = 1.0e-6;
    if (bounded == nullptr || !std::isfinite(steering_target_rad) ||
        !std::isfinite(throttle_normalized) ||
        !std::isfinite(steering_limit_rad) || steering_limit_rad <= 0.0 ||
        std::abs(steering_target_rad) >
            steering_limit_rad + kRoundoffTolerance ||
        throttle_normalized <
            static_cast<double>(MPC_THROTTLE_MIN_DRIVE) - kRoundoffTolerance ||
        throttle_normalized > 1.0 + kRoundoffTolerance) {
        return false;
    }
    bounded->steering_target_rad = std::clamp(
        steering_target_rad, -steering_limit_rad, steering_limit_rad);
    bounded->throttle_normalized = std::clamp(
        throttle_normalized,
        static_cast<double>(MPC_THROTTLE_MIN_DRIVE), 1.0);
    return true;
}

// Copy the odometry estimate at its snapshot epoch, including prediction-only rates.
inline void seed_odometry_plant_snapshot(
    const sdu_apex_msgs::msg::UnityPlantState & unity_plant_snapshot,
    double max_steering_rad, MpcModelState_t & source_time_plant)
{
    auto * const plant_state =
        source_time_plant.source_plant_internal_state;
    std::copy(unity_plant_snapshot.wheel_omega_radps.begin(),
        unity_plant_snapshot.wheel_omega_radps.end(),
        plant_state + MPC_PLANT_STATE_WHEEL_OMEGA_FL);
    plant_state[MPC_PLANT_STATE_BODY_HEIGHT] =
        unity_plant_snapshot.body_height_m;
    plant_state[MPC_PLANT_STATE_BODY_HEIGHT_RATE] =
        unity_plant_snapshot.body_height_rate_mps;
    plant_state[MPC_PLANT_STATE_ROLL] = unity_plant_snapshot.roll_rad;
    plant_state[MPC_PLANT_STATE_ROLL_RATE] =
        unity_plant_snapshot.roll_rate_radps;
    plant_state[MPC_PLANT_STATE_PITCH] = unity_plant_snapshot.pitch_rad;
    plant_state[MPC_PLANT_STATE_PITCH_RATE] =
        unity_plant_snapshot.pitch_rate_radps;
    std::copy(unity_plant_snapshot.suspension_jounce_m.begin(),
        unity_plant_snapshot.suspension_jounce_m.end(),
        plant_state + MPC_PLANT_STATE_SUSPENSION_JOUNCE_FL);
    std::copy(unity_plant_snapshot.low_forward_speed_time_s.begin(),
        unity_plant_snapshot.low_forward_speed_time_s.end(),
        plant_state + MPC_PLANT_STATE_LOW_FORWARD_SPEED_TIME_FL);
    std::copy(unity_plant_snapshot.low_side_speed_time_s.begin(),
        unity_plant_snapshot.low_side_speed_time_s.end(),
        plant_state + MPC_PLANT_STATE_LOW_SIDE_SPEED_TIME_FL);
    source_time_plant.source_plant_initialized = 1;
    source_time_plant.source_suspension_history_initialized =
        unity_plant_snapshot.suspension_history_initialized ? 1 : 0;
    source_time_plant.source_imu_state_initialized = 1;
    source_time_plant.u = static_cast<float>(
        unity_plant_snapshot.longitudinal_velocity_mps);
    // The snapshot carries propagated yaw rate on prediction-only epochs.
    source_time_plant.r = static_cast<float>(
        unity_plant_snapshot.yaw_rate_radps);
    source_time_plant.v = static_cast<float>(
        unity_plant_snapshot.lateral_velocity_rear_axle_mps);
    source_time_plant.actual_steering_angle = static_cast<float>(
        unity_plant_snapshot.physical_steering_rad);
    source_time_plant.delayed_steering_command_1 = static_cast<float>(
        unity_steering_command_normalized_to_physical_rad(
            unity_plant_snapshot.delayed_steering_command_1_normalized,
            max_steering_rad));
    source_time_plant.delayed_steering_command_2 = static_cast<float>(
        unity_steering_command_normalized_to_physical_rad(
            unity_plant_snapshot.delayed_steering_command_2_normalized,
            max_steering_rad));
    source_time_plant.delayed_throttle_command_1 = static_cast<float>(
        unity_plant_snapshot.delayed_throttle_command_1_normalized);
    source_time_plant.delayed_throttle_command_2 = static_cast<float>(
        unity_plant_snapshot.delayed_throttle_command_2_normalized);
}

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
        diagnostics_topic_ = declare_parameter<std::string>(
            "diagnostics_topic", "/mpc/diagnostics");
        const bool publish_diagnostics = declare_parameter<bool>(
            "publish_diagnostics", false);
        // Optional load-time curvature/braking speed envelope. Zero disables;
        // this does not override any full-horizon physical collision limits.
        curvature_speed_envelope_lateral_accel_mps2_ =
            declare_parameter<double>("curvature_speed_envelope_lateral_accel_mps2", 0.0);
        curvature_speed_envelope_braking_mps2_ =
            declare_parameter<double>("curvature_speed_envelope_braking_mps2", 5.0);
        // Exit acceleration is limited separately: a corner exit asks for
        // traction at near-full lateral use, which braking into it does not.
        curvature_speed_envelope_acceleration_mps2_ = declare_parameter<double>(
            "curvature_speed_envelope_acceleration_mps2",
            curvature_speed_envelope_braking_mps2_);
        if (!std::isfinite(curvature_speed_envelope_acceleration_mps2_) ||
            curvature_speed_envelope_acceleration_mps2_ <= 0.0 ||
            curvature_speed_envelope_acceleration_mps2_ > 30.0 ||
            !std::isfinite(curvature_speed_envelope_lateral_accel_mps2_) ||
            curvature_speed_envelope_lateral_accel_mps2_ < 0.0 ||
            curvature_speed_envelope_lateral_accel_mps2_ > 40.0 ||
            !std::isfinite(curvature_speed_envelope_braking_mps2_) ||
            curvature_speed_envelope_braking_mps2_ <= 0.0 ||
            curvature_speed_envelope_braking_mps2_ > 30.0)
            throw std::runtime_error("invalid curvature speed envelope limits");
        path_frame_ = declare_parameter<std::string>("path_frame", "map");
        command_frame_ = declare_parameter<std::string>("command_frame", "base_link");
        trajectory_file_ = declare_parameter<std::string>("trajectory_file", "");
        max_speed_mps_ = clamp(declare_parameter<double>("max_speed_mps", 16.0), 0.0, 16.0);
        startup_speed_mps_ = clamp(
            declare_parameter<double>("startup_speed_mps", 1.5), 0.0, max_speed_mps_);
        startup_ramp_laps_ = std::max(
            0.0, declare_parameter<double>("startup_ramp_laps", 1.0));
        state_extrapolation_max_s_ = std::clamp(
            declare_parameter<double>("state_extrapolation_max_s", 0.12),
            0.0, 0.5);
        state_stale_fault_grace_s_ = std::clamp(
            declare_parameter<double>("state_stale_fault_grace_s", 0.5),
            0.0, 2.0);
        state_freshness_guard_ = MpcStateFreshnessGuard(
            state_stale_fault_grace_s_);
        const double command_actuation_delay_s = std::clamp(
            declare_parameter<double>("command_actuation_delay_s", 0.0),
            0.0, 1.0);
        unity_plant_state_topic_ = declare_parameter<std::string>(
            "unity_plant_state_topic", "/odom/unity_plant_state");
        control_time_predictor_config_.maximum_state_age_s =
            state_extrapolation_max_s_;
        control_time_predictor_config_.maximum_prediction_lead_s =
            std::clamp(declare_parameter<double>(
                "maximum_command_publication_lead_s", 0.500), 0.0, 0.750);
        control_time_predictor_config_.model_integration_step_s =
            TIME_STEP_SECONDS;
        control_time_predictor_config_.command_actuation_delay_s =
            command_actuation_delay_s;
        pose_odom_max_skew_s_ = std::clamp(
            declare_parameter<double>("pose_odom_max_skew_s", 0.12),
            0.0, 0.5);
        MpcSyncConfig sync_config;
        sync_config.max_pose_odom_skew_s = pose_odom_max_skew_s_;
        sync_config.max_state_age_s = state_extrapolation_max_s_;
        sync_config.map_pose_gain = declare_parameter<double>("map_pose_gain", sync_config.map_pose_gain);
        if (!(sync_config.map_pose_gain > 0.0 && sync_config.map_pose_gain <= 1.0))
            throw std::invalid_argument("map_pose_gain must be in (0, 1]");
        state_synchronizer_ = MpcStateSynchronizer(sync_config);
        startup_path_max_distance_m_ = std::max(
            0.0, declare_parameter<double>("startup_path_max_distance_m", 0.80));
        startup_path_heading_tolerance_rad_ = std::max(
            0.0, declare_parameter<double>("startup_path_heading_tolerance_rad", 0.75));

        if (enabled_) {
            drive_command_pub_ = create_publisher<sdu_apex_msgs::msg::DriveCommand>(
                drive_command_topic_, rclcpp::QoS(rclcpp::KeepLast(2)));
        }
        if (enabled_ && publish_diagnostics) {
            diagnostics_pub_ = create_publisher<std_msgs::msg::String>(
                diagnostics_topic_, rclcpp::QoS(rclcpp::KeepLast(10)));
            diagnostics_worker_ =
                std::make_unique<DiagnosticPublisherWorker>(diagnostics_pub_);
        }
        // State is time-sensitive: if executor/DDS scheduling falls behind,
        // drop old samples instead of replaying them as current control input.
        control_callback_group_ = create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive, false);
        const auto latest_state_qos = rclcpp::SensorDataQoS().keep_last(1);
        pose_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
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
        cycle_config_.capture_source_benchmark =
            declare_parameter<bool>("capture_source_benchmark", false) ? 1 : 0;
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
        cycle_config_.model.max_speed_mps = static_cast<float>(max_speed_mps_);
        cycle_config_.model.active_speed_ceiling_mps =
            static_cast<float>(max_speed_mps_);
        actuator_steering_limit_rad_ = declare_parameter<double>(
            "max_steering_rad", SOURCE_MAX_STEERING_RAD);
        cycle_config_.model.max_steering_rad = static_cast<float>(
            actuator_steering_limit_rad_);
        cycle_config_.model.corridor_margin_m = static_cast<float>(
            declare_parameter<double>("corridor_margin_m",
                                      MPC_DEFAULT_WALL_CLEARANCE_M));
        cycle_config_.model.first_prediction_corridor_margin_m =
            static_cast<float>(declare_parameter<double>(
                "first_prediction_corridor_margin_m",
                cycle_config_.model.corridor_margin_m));
        cycle_config_.model.corridor_preview_halfwidth_m = static_cast<float>(
            declare_parameter<double>("corridor_preview_halfwidth_m", 0.10));
        cycle_config_.model.nonlinear_corridor_tolerance_m = static_cast<float>(
            declare_parameter<double>("nonlinear_corridor_tolerance_m", 0.005));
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
            // The source dual plant costs ~7 ms on a P-core but ~14 ms on
            // an E-core on the benchmark i5-13400F. Explicit affinity
            // binds only this persistent control executor thread, never
            // the sensor callbacks or all ROS/Unity worker processes.
            const int cpu_affinity=
                declare_parameter<int>("control_thread_cpu_affinity",-1);
#if defined(__linux__)
            if(cpu_affinity>=0) {
                cpu_set_t allowed{};
                if(cpu_affinity>=CPU_SETSIZE ||
                   sched_getaffinity(0,sizeof(allowed),&allowed)!=0 ||
                   !CPU_ISSET(cpu_affinity,&allowed))
                    throw std::runtime_error(
                        "control_thread_cpu_affinity must be an allowed Linux CPU");
            }
#else
            if(cpu_affinity>=0)
                throw std::runtime_error(
                    "control_thread_cpu_affinity requires Linux");
#endif
            control_thread_ = std::thread([this,cpu_affinity] {
#if defined(__linux__)
                if(cpu_affinity>=0) {
                    cpu_set_t selected{};
                    CPU_ZERO(&selected);
                    CPU_SET(cpu_affinity,&selected);
                    const int rc=pthread_setaffinity_np(
                        pthread_self(),sizeof(selected),&selected);
                    if(rc!=0)
                        RCLCPP_ERROR(get_logger(),
                            "Failed to pin the control executor thread to CPU %d: error %d",
                            cpu_affinity,rc);
                    else
                        RCLCPP_INFO(get_logger(),
                            "Dedicated MPC control thread pinned to CPU %d",
                            cpu_affinity);
                }
#endif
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
            trajectory_ = read_mpc_controller_trajectory(input, &track_length_m_);
            if (curvature_speed_envelope_lateral_accel_mps2_ > 0.0) {
                const auto summary = apply_curvature_speed_envelope(
                    trajectory_, track_length_m_,
                    curvature_speed_envelope_lateral_accel_mps2_,
                    curvature_speed_envelope_braking_mps2_,
                    curvature_speed_envelope_acceleration_mps2_);
                RCLCPP_INFO(get_logger(),
                    "Curvature speed envelope ay=%.2f m/s2 brake=%.2f m/s2 "
                    "accel=%.2f m/s2: "
                    "reduced %zu/%zu knots; range [%.2f, %.2f] m/s; "
                    "source witness invalidated=%s",
                    curvature_speed_envelope_lateral_accel_mps2_,
                    curvature_speed_envelope_braking_mps2_,
                    curvature_speed_envelope_acceleration_mps2_,
                    summary.reduced_points, trajectory_.size(),
                    summary.minimum_speed_mps, summary.maximum_speed_mps,
                    summary.witness_invalidated ? "true" : "false");
            }
        } catch (const std::exception &error) {
            RCLCPP_ERROR(get_logger(), "Invalid MPC trajectory '%s': %s",
                         path.c_str(), error.what());
            trajectory_.clear();
            track_length_m_ = 0.0;
            return false;
        }
        RCLCPP_INFO(get_logger(),
            "Loaded MPC trajectory from '%s' with %zu points (%.2f m); "
            "controller geometry-only: IPOPT commands/state witness excluded",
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
        const double delta = unwrapped_s - last_projected_s_;
        if (delta > 0.0 && delta < 0.5 * track_length_m_)
            startup_progress_m_ += delta;
        last_projected_s_ = unwrapped_s;
        last_closest_index_ = projection.segment;
    }

    double active_speed_ceiling() const
    {
        if (startup_ramp_laps_ <= 1.0e-6 || track_length_m_ <= 1.0e-6) {
            return max_speed_mps_;
        }
        const double fraction = clamp(
            startup_progress_m_ / (startup_ramp_laps_ * track_length_m_), 0.0, 1.0);
        return startup_speed_mps_ + (max_speed_mps_ - startup_speed_mps_) * fraction;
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
                &last_publication_gate_elapsed_ms_, [] { return steady_time_ns(); }, [&] {
                    drive_command_pub_->publish(command);
                })) return 0;

        const auto start = issued_schedule_.lower_bound(epoch_ns - kBridgeControlPeriodNs / 2);
        issued_schedule_.erase(start, issued_schedule_.end());
        issued_schedule_[epoch_ns] = {epoch_ns, command.steering_angle_rad,
            command.throttle_normalized, true};
        for (std::size_t k = 0; k < command.steering_tail_rad.size(); ++k) {
            const int64_t stamp = epoch_ns + static_cast<int64_t>(k + 1) * kBridgeControlPeriodNs;
            issued_schedule_[stamp] = {stamp, command.steering_tail_rad[k],
                command.throttle_tail_normalized[k], true};
        }
        command_published_this_cycle_ = true;
        consecutive_no_publication_cycles_ = 0;
        last_published_command_stamp_ns_ = command_time.nanoseconds();
        return last_published_command_stamp_ns_;
    }

    void report_control_fault(const char *reason,
                              bool emit_diagnostic=true)
    {
        RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),1000,"%s",reason);
        if(emit_diagnostic && diagnostics_pub_)
            publish_cycle_failure(reason);
    }

    void publish_cycle_failure(const char * reason)
    {
        if (!diagnostics_pub_) return;
        std::ostringstream json;
        json << "{\"status\":\"rejected\",\"reason\":\"" << reason
             << "\",\"source_stamp_ns\":" << last_source_stamp_.nanoseconds()
             << '}';
        enqueue_diagnostic_stream(std::move(json));
    }

    void publish_waiting_for_localization()
    {
        if (!diagnostics_pub_) return;
        enqueue_diagnostic_text("{\"status\":\"waiting_for_localization\","
            "\"reason\":\"initial_map_pose_not_received\"}");
    }

    void publish_waiting_for_plant_state()
    {
        if (!diagnostics_pub_) return;
        enqueue_diagnostic_text("{\"status\":\"waiting_for_plant_state\","
            "\"reason\":\"initial_causal_plant_snapshot_not_received\"}");
    }

    void enqueue_diagnostic_stream(std::ostringstream && json)
    {
        if (diagnostics_worker_)
            diagnostics_worker_->enqueue(std::move(json));
    }

    void enqueue_diagnostic_text(std::string message)
    {
        if (diagnostics_worker_)
            diagnostics_worker_->enqueue(std::move(message));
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

    void publish_waiting_for_actuator()
    {
        if (!diagnostics_pub_) return;
        enqueue_diagnostic_text("{\"status\":\"waiting_for_actuator\","
            "\"reason\":\"drive_command_subscription_not_matched\"}");
    }

    void record_no_publication()
    {
        ++consecutive_no_publication_cycles_;
        maximum_no_publication_cycles_=std::max(maximum_no_publication_cycles_,
            consecutive_no_publication_cycles_);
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

    void publish_cycle_diagnostics(const MpcCycleState_t &state,
        const MpcSynchronizedState &synchronized,
        const MpcControlTimePrediction &control_prediction,
        double control_prediction_us, double progress,
        double source_dt_s, const MpcCycleCycleResult_t &result,
        double solve_us, int64_t control_ros_stamp_ns,
        int64_t candidate_command_stamp_ns,
        int64_t callback_steady_ns, int64_t synchronize_steady_ns);

    void pose_callback(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr message)
    {
        if (!message->header.frame_id.empty() && message->header.frame_id != path_frame_) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                "Rejected MPC pose frame '%s'; expected '%s'",
                message->header.frame_id.c_str(), path_frame_.c_str());
            return;
        }
        const auto & q = message->pose.pose.orientation;
        const double yaw = std::atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        if (!std::isfinite(message->pose.pose.position.x) ||
            !std::isfinite(message->pose.pose.position.y) || !std::isfinite(yaw)) {
            return;
        }
        rclcpp::Time stamp(message->header.stamp, get_clock()->get_clock_type());
        if (stamp.nanoseconds() <= 0) stamp = now();
        std::lock_guard<std::mutex> lock(state_mutex_);
        const auto status = state_synchronizer_.set_map_pose({
            stamp.nanoseconds(), message->pose.pose.position.x,
            message->pose.pose.position.y, yaw});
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
        last_publication_gate_elapsed_ms_ = -1.0;
        command_published_this_cycle_ = false;
        if (!enabled_) return;

        const auto handle_stale_state = [this](
            const MpcSynchronizedState &stale_state,
            int64_t control_ros_stamp_ns,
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
                constexpr int64_t kStaleDiagnosticPeriodNs = 100'000'000;
                if (diagnostics_worker_ &&
                    (last_stale_wait_diagnostic_steady_ns_ <= 0 ||
                     control_steady_stamp_ns -
                         last_stale_wait_diagnostic_steady_ns_ >=
                             kStaleDiagnosticPeriodNs)) {
                    std::ostringstream json;
                    json << "{\"status\":\"state_stale_wait\","
                         << "\"sync_status\":\"state_too_old\","
                         << "\"source_stamp_ns\":"
                         << stale_state.source_stamp_ns << ','
                         << "\"odom_source_stamp_ns\":"
                         << stale_state.odom_source_stamp_ns << ','
                         << "\"map_pose_source_stamp_ns\":"
                         << stale_state.map_pose_source_stamp_ns << ','
                         << "\"control_ros_stamp_ns\":"
                         << control_ros_stamp_ns << ','
                         << "\"source_age_s\":"
                         << stale_state.source_age_s << ','
                         << "\"stale_wait_s\":" << stale_wait_s << ','
                         << "\"stale_fault_grace_s\":"
                         << state_stale_fault_grace_s_ << '}';
                    enqueue_diagnostic_stream(std::move(json));
                    last_stale_wait_diagnostic_steady_ns_ =
                        control_steady_stamp_ns;
                }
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
                publish_waiting_for_actuator();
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
                    handle_stale_state(freshness_state, freshness_ros_ns,
                                       freshness_steady_ns);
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
        const int64_t synchronize_steady_ns = steady_time_ns();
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
                publish_waiting_for_localization();
                return;
            }
            if (sync_status == MpcSyncStatus::kStateTooOld) {
                handle_stale_state(coherent_state,
                    control_ros_time.nanoseconds(), steady_time_ns());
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
        bridge_request_unchanged_command_age_ms_=double(source_request_command.stamp_ns-
            source_request_command.unchanged_since_ns)*1.e-6;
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
        if (!unity_plant_snapshot.state_schema_version) {
            publish_waiting_for_plant_state();
            return;
        }
        const bool corrected_state = unity_plant_snapshot.sensor_corrected_state_mask != 0;
        if (!corrected_state && !startup) {
            // Keep the current schedule's expiration tied to sensed motion.
            last_control_odom_generation_ = odom_generation;
            return;
        }
        const int64_t source_interval_ns =
            coherent_state.source_stamp_ns - last_source_stamp_.nanoseconds();
        const double source_dt = last_source_stamp_.nanoseconds() ? source_interval_ns * 1.e-9 : 0.;
        last_source_stamp_ = rclcpp::Time(coherent_state.source_stamp_ns, get_clock()->get_clock_type());

        MpcControlTimePrediction control_time_prediction{};
        MpcModelState_t source_time_plant{};
        seed_odometry_plant_snapshot(unity_plant_snapshot,
            cycle_config_.model.max_steering_rad, source_time_plant);
        const auto prediction_start = std::chrono::steady_clock::now();
        auto prediction_status = MpcControlTimeStatus::kOk;
        if (startup) {
            // Freeze the stationary observation until the first plan is ready.
            control_time_prediction.state = coherent_state;
            control_time_prediction.projection = projection;
            control_time_prediction.plant_state = source_time_plant;
            control_time_prediction.plant_source_stamp_ns = coherent_state.source_stamp_ns;
            control_time_prediction.plant_state_valid = true;
        } else {
            prediction_status = predict_to_control_time(
                MpcControlTimeMode::kAcceptedModelCommandHistory,
                coherent_state, candidate_command_stamp_ns, command_history_snapshot,
                trajectory_.data(), trajectory_.size(), track_length_m_, projection.segment,
                &projection, &source_time_plant, coherent_state.source_stamp_ns, projection.s,
                control_time_predictor_config_, &control_time_prediction);
        }
        const auto prediction_finish = std::chrono::steady_clock::now();
        const double control_prediction_us =
            std::chrono::duration<double, std::micro>(
                prediction_finish - prediction_start).count();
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
        const double speed_ceiling = active_speed_ceiling();
        cycle_config_.model.max_speed_mps = static_cast<float>(max_speed_mps_);
        cycle_config_.model.active_speed_ceiling_mps =
            static_cast<float>(speed_ceiling);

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
        if (candidate_command_stamp_ns < cycle_memory_.command_epoch_ns)
            ++same_stage_epoch_revisions_;
        const auto solve_begin = std::chrono::steady_clock::now();
        MpcCycleConfiguration_t cycle_configuration = cycle_config_;
        cycle_configuration.command_epoch_ns = candidate_command_stamp_ns;
        cycle_configuration.solve_to_stationarity = startup;
        cycle_configuration.absolute_deadline_monotonic_us = callback_deadline_us;
        MpcCycleCycleResult_t result{};
        const auto status = mpc_cycle_solve(&state, last_projected_s_, trajectory_.data(),
            trajectory_.size(), track_length_m_, TIME_STEP_SECONDS, PREDICTION_HORIZON,
            &cycle_configuration, &candidate_memory, &result);
        const double solve_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - solve_begin).count();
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
            record_no_publication();
            if (status == MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE ||
                status == MPC_CYCLE_CYCLE_WAITING_FOR_SOLVER_BUDGET) {
                result.status = MPC_CYCLE_CYCLE_WAITING_FOR_SOLVER_BUDGET;
                result.source_solver_status = MPC_SOURCE_DEADLINE_EXCEEDED;
            }
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "Source SQP could not publish: status=%s, clearance=%.4f m, wall=%.3f ms",
                cycle_status_name(result.status), result.source_exact_nlp_final_original_margin_m,
                solve_us / 1000.);
        }
        if(diagnostics_pub_)
            publish_cycle_diagnostics(state,coherent_state,
                control_time_prediction,control_prediction_us,
                last_projected_s_,source_dt,result,solve_us,
                control_ros_time.nanoseconds(),candidate_command_stamp_ns,
                callback_steady_ns,synchronize_steady_ns);
    }

    bool enabled_{};
    bool trajectory_loaded_{};
    bool startup_path_validated_{};
    bool progress_initialized_{};
    bool state_initialized_{};
    bool waiting_for_actuator_{};
    std::string odom_topic_;
    std::string pose_topic_;
    std::string diagnostics_topic_;
    std::string path_frame_;
    std::string command_frame_;
    std::string trajectory_file_;
    std::string drive_command_topic_;
    MpcControlTimePredictorConfig control_time_predictor_config_{};
    double max_speed_mps_{};
    double startup_speed_mps_{};
    double startup_ramp_laps_{};
    double state_extrapolation_max_s_{};
    double state_stale_fault_grace_s_{0.5};
    double pose_odom_max_skew_s_{};
    double startup_path_max_distance_m_{};
    double startup_path_heading_tolerance_rad_{};
    double actuator_steering_limit_rad_{SOURCE_MAX_STEERING_RAD};
    double end_to_end_cycle_budget_ms_{20.0};
    double last_publication_gate_elapsed_ms_{-1.0};
    int64_t last_stale_wait_diagnostic_steady_ns_{};
    int64_t last_published_command_stamp_ns_{};
    int64_t first_command_epoch_ns_{};
    uint64_t same_stage_epoch_revisions_{};
    uint64_t consecutive_no_publication_cycles_{};
    uint64_t maximum_no_publication_cycles_{};
    double bridge_request_unchanged_command_age_ms_{NAN};
    bool command_published_this_cycle_{};
    double track_length_m_{};
    double startup_progress_m_{};
    double last_projected_s_{};
    std::string unity_plant_state_topic_;

    double curvature_speed_envelope_lateral_accel_mps2_{0.0};
    double curvature_speed_envelope_braking_mps2_{5.0};
    double curvature_speed_envelope_acceleration_mps2_{5.0};
    std::size_t last_closest_index_{};
    rclcpp::Time last_source_stamp_{0, 0, RCL_ROS_TIME};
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
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<sdu_apex_msgs::msg::UnityPlantState>::SharedPtr
        unity_plant_state_sub_;
    rclcpp::Subscription<sdu_apex_msgs::msg::DriveCommand>::SharedPtr
        bridge_request_command_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr diagnostics_pub_;
    std::unique_ptr<DiagnosticPublisherWorker> diagnostics_worker_;
    rclcpp::CallbackGroup::SharedPtr control_callback_group_;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> control_executor_;
    std::thread control_thread_;
    rclcpp::TimerBase::SharedPtr control_timer_;
};

// Build the diagnostic frame after the drive-publication decision; the
// worker handles string extraction and ROS publish with a latest-frame queue.
void MpcControllerNode::publish_cycle_diagnostics(
    const MpcCycleState_t &state,
    const MpcSynchronizedState &synchronized,
    const MpcControlTimePrediction &control_prediction,
    double control_prediction_us,double progress,double source_dt_s,
    const MpcCycleCycleResult_t &result,double solve_us,
    int64_t control_ros_stamp_ns,int64_t candidate_command_stamp_ns,
    int64_t callback_steady_ns,int64_t synchronize_steady_ns)
{
    if(!diagnostics_pub_)return;
    const auto finite_json=[](std::ostringstream &os,double x){
        if(std::isfinite(x))os<<x;else os<<"null";
    };
    const auto &plant=state.plant;
    std::ostringstream json;
    json<<std::setprecision(17)
        <<"{\"status\":\""<<cycle_status_name(result.status)
        <<"\",\"solver\":{"
        <<"\"backend\":\"source_exact_full_step_sqp\"";
    const char *termination="invalid_model";
    switch(result.source_solver_status) {
    case MPC_SOURCE_DEADLINE_EXCEEDED:termination="deadline_exceeded";break;
    case MPC_SOURCE_PRIMAL_INFEASIBLE:termination="primal_infeasible";break;
    case MPC_SOURCE_KKT_NOT_CONVERGED:termination="KKT_not_converged";break;
    case MPC_SOURCE_INVALID_MODEL:break;
    case MPC_SOURCE_FEASIBLE_SOLUTION_AVAILABLE:termination="feasible_solution_available";break;
    }
    json<<",\"termination\":\""<<termination<<'"'
        <<",\"feasible_solution_available\":"<<(result.source_exact_nlp_final_source_feasible?"true":"false")
        <<",\"sqp_iterations_attempted\":"
        <<result.sqp_iterations_attempted
        <<",\"sqp_restarted\":"
        <<result.sqp_restarted
        <<",\"seed_failure\":"
        <<result.sqp_seed_failure
        <<",\"radius_collapsed\":"<<(result.sqp_radius_collapsed?"true":"false")
        <<",\"sqp_iterations_accepted\":"
        <<result.source_exact_nlp_accepted_iterations
        <<",\"source_exact_nlp_source_trials\":"
        <<result.source_exact_nlp_source_trial_evaluations
        <<",\"source_exact_nlp_deadline_exhausted\":"
        <<(result.source_exact_nlp_deadline_exhausted?"true":"false")
        <<",\"source_exact_nlp_initial_source_feasible\":"
        <<(result.source_exact_nlp_initial_source_feasible?"true":"false")
        <<",\"source_exact_nlp_final_source_feasible\":"
        <<(result.source_exact_nlp_final_source_feasible?"true":"false")
        <<",\"source_exact_nlp_kkt_converged\":"
        <<(result.source_exact_nlp_kkt_converged?"true":"false")
        <<",\"source_exact_nlp_original_cost_initial\":";
    finite_json(json,result.source_exact_nlp_initial_source_cost);
    json<<",\"source_exact_nlp_original_cost_final\":";
    finite_json(json,result.source_exact_nlp_final_source_cost);
    json<<",\"source_exact_nlp_original_minimum_corner_margin_m\":";
    finite_json(json,result.source_exact_nlp_final_original_margin_m);
    json<<",\"source_exact_nlp_original_constraint_violation\":";
    finite_json(json,result.source_exact_nlp_final_original_violation);
    json<<",\"desired_clearance_reserve_satisfied\":"
        <<(result.source_exact_nlp_final_reserve_satisfied?"true":"false");
    json<<",\"physical_minimum_corner_clearance_m\":";
    finite_json(json,result.source_exact_nlp_final_physical_margin_m);
    json<<",\"source_iterations\":[";
    for(int i=0;i<result.source_iteration_metrics_count;++i) {
        if(i)json<<',';
        const auto &in=result.source_iteration_metrics[i];
        json<<"{\"iteration\":"<<i
            <<",\"feasible_before\":"<<(in.feasible_before?"true":"false")
            <<",\"accurate\":"<<(in.accurate?"true":"false")
            <<",\"accepted\":"<<(in.accepted?"true":"false")
            <<",\"full_step_evaluated\":"<<(in.trial_evaluated?"true":"false")
            <<",\"rejected_trials\":"<<in.rejected_trials
            <<",\"radius_active\":"<<(in.radius_active?"true":"false")
            <<",\"qp_iterations\":"<<in.qp_iterations
            <<",\"qp_rounds\":"<<in.qp_rounds
            <<",\"newly_activated_grip_wheels\":"<<in.newly_activated_grip_wheels;
        const auto field=[&](const char *name,double value) {
            json<<",\""<<name<<"\":";finite_json(json,value);
        };
        field("radius",in.radius);
        field("linearization_ms",in.linearization_ms);
        field("qp_ms",in.qp_ms);
        field("rollout_ms",in.rollout_ms);
        field("total_ms",in.total_ms);
        field("cost_before",in.cost_before);
        field("cost_after",in.cost_after);
        // Predicted and achieved reductions are in the iteration's own merit
        // (racing cost plus the configured L1 penalty during restoration).
        field("predicted_cost_change",-in.predicted_reduction);
        field("full_step_cost",in.trial_evaluated?in.cost_trial:NAN);
        field("full_step_cost_prediction_error",in.trial_evaluated?
            in.predicted_reduction*(1.-in.actual_over_predicted):NAN);
        field("actual_over_predicted",in.trial_evaluated?in.actual_over_predicted:NAN);
        field("grip_cost_before",in.grip_cost_before);
        field("grip_cost_trial",in.trial_evaluated?in.grip_cost_trial:NAN);
        json<<'}';
    }
    json<<']';
    const char *validation = "ok";
    switch (result.nonlinear_rollout_status) {
    case MPC_CYCLE_ROLLOUT_OK: break;
    case MPC_CYCLE_ROLLOUT_INVALID_INPUT: validation = "invalid_input"; break;
    case MPC_CYCLE_ROLLOUT_INVALID_MODEL: validation = "invalid_model"; break;
    case MPC_CYCLE_ROLLOUT_COMMAND_LIMIT: validation = "command_limit"; break;
    case MPC_CYCLE_ROLLOUT_STATE_LIMIT: validation = "state_limit"; break;
    case MPC_CYCLE_ROLLOUT_CORRIDOR: validation = "corridor"; break;
    }
    json << "},\"nonlinear_failure_reason\":\"" << validation
         << "\",\"nonlinear_failure_stage\":" << result.nonlinear_failure_stage;
    json<<",\"source_stamp_ns\":"<<synchronized.source_stamp_ns
        <<",\"odom_source_stamp_ns\":"<<synchronized.odom_source_stamp_ns
        <<",\"map_pose_source_stamp_ns\":"
        <<synchronized.map_pose_source_stamp_ns
        <<",\"control_ros_stamp_ns\":"<<control_ros_stamp_ns
        <<",\"candidate_command_stamp_ns\":"
        <<candidate_command_stamp_ns
        <<",\"issued_command_stamp_ns\":"
        <<(command_published_this_cycle_?
               last_published_command_stamp_ns_:0)
        <<",\"command_published\":"
        <<(command_published_this_cycle_?"true":"false")
        <<",\"consecutive_no_publication_cycles\":"<<consecutive_no_publication_cycles_
        <<",\"maximum_no_publication_cycles\":"<<maximum_no_publication_cycles_
        <<",\"same_stage_epoch_revisions\":"<<same_stage_epoch_revisions_
        <<",\"last_issued_command_age_ms\":";
    finite_json(json,last_published_command_stamp_ns_>0?
        std::max(0.,double(control_ros_stamp_ns-last_published_command_stamp_ns_)*1.e-6):NAN);
    json<<",\"bridge_request_unchanged_command_age_ms\":";
    finite_json(json,bridge_request_unchanged_command_age_ms_);
    json
        <<",\"source_dt_s\":";
    finite_json(json,source_dt_s);
    json<<",\"progress_m\":";
    finite_json(json,progress);
    json<<",\"state\":[";
    const double state_values[]={
        plant.e_y,plant.e_psi,plant.u,plant.v,plant.r,
        plant.delayed_steering_command_1,plant.delayed_steering_command_2,
        plant.actual_steering_angle,
        plant.delayed_throttle_command_1,plant.delayed_throttle_command_2};
    for(size_t k=0;k<std::size(state_values);++k) {
        if(k)json<<',';
        finite_json(json,state_values[k]);
    }
    json<<"],\"plant_state_flags\":["<<plant.source_plant_initialized<<','
        <<plant.source_suspension_history_initialized<<','<<plant.source_imu_state_initialized
        <<"],\"plant_internal_state\":[";
    for(int k=0;k<MPC_PLANT_INTERNAL_STATE_COUNT;++k){
        if(k)json<<',';
        finite_json(json,plant.source_plant_internal_state[k]);
    }
    json<<"],\"first_action\":[";
    finite_json(json,result.published_steering_command);
    json<<',';
    finite_json(json,result.published_throttle);
    json<<"],\"nominal_first_action\":[";
    finite_json(json,result.nominal_first_control.steering_target_rad);
    json<<',';
    finite_json(json,result.nominal_first_control.throttle_command);
    json<<"],\"nominal_controls\":[";
    for(int k=0;k<result.nominal_control_count;++k){
        if(k)json<<',';
        json<<'[';
        finite_json(json,result.nominal_controls[k].steering_target_rad);
        json<<',';
        finite_json(json,result.nominal_controls[k].throttle_command);
        json<<']';
    }
    json<<"],\"candidate_controls\":[";
    for(int k=0;k<result.candidate_control_count;++k){
        if(k)json<<',';
        json<<'[';
        finite_json(json,result.candidate_controls[k].steering_target_rad);
        json<<',';
        finite_json(json,result.candidate_controls[k].throttle_command);
        json<<']';
    }
    json<<"],\"source_optimized_controls\":[";
    for(int k=0;k<result.source_optimized_control_count;++k) {
        if(k)json<<',';
        json<<'[';finite_json(json,result.source_optimized_controls[k].steering_target_rad);
        json<<',';finite_json(json,result.source_optimized_controls[k].throttle_command);json<<']';
    }
    json<<']';
    if(cycle_config_.capture_source_benchmark) {
        // Same-build POD capture retains every frozen reference/weight and
        // constraint setting bit exactly. Pointer callbacks cannot be replayed.
        const auto model=cycle_config_.model;
        const auto hex=[&](const void *object,size_t size) {
            constexpr char digits[]="0123456789abcdef";
            const auto *bytes=static_cast<const unsigned char *>(object);
            json<<'"';
            for(size_t i=0;i<size;++i)json<<digits[bytes[i]>>4]<<digits[bytes[i]&15];
            json<<'"';
        };
        json<<",\"frozen_source_problem\":{\"schema\":\"source-pod/v4\",\"model_size\":"<<sizeof(model)
            <<",\"objective_size\":"<<sizeof(result.comparison_objective)
            <<",\"model_pod_hex\":";
        hex(&model,sizeof(model));
        json<<",\"objective_pod_hex\":";
        hex(&result.comparison_objective,sizeof(result.comparison_objective));
        json<<'}';
    }
    json<<",\"control_time_prediction\":{"
        <<"\"mode\":\"unity_plant\",\"age_s\":";
    finite_json(json,control_prediction.age_s);
    json<<",\"elapsed_us\":";
    finite_json(json,control_prediction_us);
    json<<",\"plant_source_stamp_ns\":"
        <<control_prediction.plant_source_stamp_ns
        <<",\"plant_state_propagated\":"
        <<(control_prediction.plant_state_valid?"true":"false")
        <<"},\"host_timing_ns\":{"
        <<"\"callback\":"<<callback_steady_ns
        <<",\"synchronize\":"<<synchronize_steady_ns<<"}"
        <<",\"solve_us\":";
    finite_json(json,solve_us);
    json<<",\"nominal_build_us\":";
    finite_json(json,result.nominal_build_us);
    json<<",\"sqp_us\":";
    finite_json(json,result.total_solve_us);
    json<<",\"validation_us\":";
    finite_json(json,result.validation_us);
    json<<",\"end_to_end_control_ms\":";
    finite_json(json,
        std::max(0.,double(steady_time_ns()-callback_steady_ns)*1.e-6));
    json<<",\"publication_gate_elapsed_ms\":";
    finite_json(json,last_publication_gate_elapsed_ms_);
    json<<",\"end_to_end_cycle_budget_ms\":";
    finite_json(json,end_to_end_cycle_budget_ms_);
    json<<",\"reference\":{\"speed_reference_mps\":";
    MpcTrajectorySample_t sample{};
    if(mpc_trajectory_sample(
        trajectory_.data(),trajectory_.size(),track_length_m_,progress,
        &sample))finite_json(json,sample.speed);
    else json<<"null";
    json<<"},\"reason\":\""
        <<(result.status==MPC_CYCLE_CYCLE_ACCEPTED_FEASIBLE?
          "source_publishable":"source_sqp_unqualified")
        <<"\"}";
    enqueue_diagnostic_stream(std::move(json));
}

controller_detail::DiagnosticPublisherWorker::DiagnosticPublisherWorker(
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher)
    : publisher_(std::move(publisher)), worker_([this] { run(); })
{
}

controller_detail::DiagnosticPublisherWorker::~DiagnosticPublisherWorker()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    condition_.notify_one();
    worker_.join();
}

void controller_detail::DiagnosticPublisherWorker::enqueue(Frame frame)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) return;
        pending_.emplace(std::move(frame));
    }
    condition_.notify_one();
}

void controller_detail::DiagnosticPublisherWorker::run()
{
#if defined(__linux__)
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 5);
#endif
    for (;;) {
        std::optional<Frame> frame;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_.wait(lock, [this] { return stopping_ || pending_; });
            if (!pending_) return;
            frame.swap(pending_);
        }

        try {
            std_msgs::msg::String message;
            if (auto *text = std::get_if<std::string>(&*frame)) {
                message.data = std::move(*text);
            } else {
                message.data = std::move(std::get<std::ostringstream>(*frame)).str();
            }
            publisher_->publish(message);
        } catch (...) {
            // Drop this telemetry frame and continue serving later updates.
        }
    }
}

}  // namespace f1tenth_mpc

RCLCPP_COMPONENTS_REGISTER_NODE(f1tenth_mpc::MpcControllerNode)
