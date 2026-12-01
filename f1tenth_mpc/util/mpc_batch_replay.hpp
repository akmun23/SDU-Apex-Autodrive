#pragma once

#include "f1tenth_localization/odometry_pipeline.hpp"
#include "mpc_plant_snapshot.hpp"
#include "mpc_state_synchronizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace sdu_apex::mpc_util
{

// Generate the bridge IMU, rear encoder and rack readings as the plant moves.
// The pipeline consumes these readings at request epochs.
struct BatchDriveSensors
{
    f1tenth_localization::OdometryPipeline odometry{
        f1tenth_localization::deployment_observer_config()};
    std::array<f1tenth_localization::detail::UnityWheelEncoderPrediction, 2> encoders{};
    double ax{}, ay{}, rack{};

    void start_tick(const MpcModelState_t &state)
    {
        for (int wheel = 0; wheel < 2; ++wheel) {
            const auto omega = state.source_plant_internal_state[MPC_PLANT_STATE_WHEEL_OMEGA_RL + wheel];
            const auto rpm = static_cast<float>(omega * (60. / (2. * std::numbers::pi)));
            encoders[wheel].sample_pre_solve_rpm(rpm, .001f);
        }
        rack = state.actual_steering_angle;
    }

    void end_tick(const MpcModelState_t &before, const MpcModelState_t &after)
    {
        constexpr double rear_axle_offset =
            f1tenth_localization::OdometryObserverConfig{}.imu_reference_forward_m;
        const double v_com = after.v + rear_axle_offset * after.r;
        ax = (after.u - before.u) * 1000. - after.r * v_com;
        ay = (v_com - before.v - rear_axle_offset * before.r) * 1000. + after.r * after.u;
    }

    bool observe(int64_t stamp, const f1tenth_mpc::MpcOdomSample &truth, const MpcModelState_t &plant,
                 const MpcModelControl_t &command, bool observed,
                 f1tenth_mpc::MpcOdomSample &odom, MpcModelState_t &snapshot)
    {
        f1tenth_localization::SensorPacket packet;
        packet.stamp_ns = stamp;
        packet.have_left = packet.have_right = packet.have_imu = observed;
        packet.left_angle_rad = encoders[0].angle_rad;
        packet.right_angle_rad = encoders[1].angle_rad;
        packet.ax_mps2 = ax;
        packet.ay_mps2 = ay;
        packet.yaw_rate_radps = truth.yaw_rate;
        packet.imu_yaw_rad = truth.yaw;
        packet.quaternion_z = std::sin(.5 * truth.yaw);
        packet.quaternion_w = std::cos(.5 * truth.yaw);
        const auto *state = plant.source_plant_internal_state;
        packet.roll_rad = state[MPC_PLANT_STATE_ROLL];
        packet.pitch_rad = state[MPC_PLANT_STATE_PITCH];
        packet.roll_rate_radps = state[MPC_PLANT_STATE_ROLL_RATE];
        packet.pitch_rate_radps = state[MPC_PLANT_STATE_PITCH_RATE];
        const auto step = odometry.step(packet, command.steering_target_rad / SOURCE_MAX_STEERING_RAD,
            command.throttle_command, rack, plant.delayed_throttle_command_2);
        const auto &estimate = step.estimate;
        const auto &p = odometry.plant();
        odom = {stamp, estimate.x_m, estimate.y_m, estimate.yaw_rad, estimate.body_u_mps,
            estimate.body_v_mps, estimate.yaw_rate_radps};
        sdu_apex_msgs::msg::UnityPlantState message;
        message.longitudinal_velocity_mps = estimate.body_u_mps;
        message.lateral_velocity_rear_axle_mps = estimate.body_v_mps;
        message.yaw_rate_radps = estimate.yaw_rate_radps;
        message.body_height_m = p.state[UNITY_SOURCE_BODY_HEIGHT];
        message.body_height_rate_mps = p.state[UNITY_SOURCE_BODY_HEIGHT_RATE];
        message.roll_rad = p.state[UNITY_SOURCE_ROLL];
        message.roll_rate_radps = p.state[UNITY_SOURCE_ROLL_RATE];
        message.pitch_rad = p.state[UNITY_SOURCE_PITCH];
        message.pitch_rate_radps = p.state[UNITY_SOURCE_PITCH_RATE];
        message.physical_steering_rad = p.state[UNITY_SOURCE_PHYSICAL_STEERING];
        std::copy_n(p.state.begin() + UNITY_SOURCE_WHEEL_OMEGA_FL, 4, message.wheel_omega_radps.begin());
        std::copy_n(p.state.begin() + UNITY_SOURCE_SUSPENSION_JOUNCE_FL, 4, message.suspension_jounce_m.begin());
        std::copy_n(p.state.begin() + UNITY_SOURCE_LOW_FORWARD_SPEED_TIME_FL, 4,
            message.low_forward_speed_time_s.begin());
        std::copy_n(p.state.begin() + UNITY_SOURCE_LOW_SIDE_SPEED_TIME_FL, 4,
            message.low_side_speed_time_s.begin());
        message.suspension_history_initialized = p.suspension_history_initialized;
        message.delayed_steering_command_1_normalized = p.delayed_steering_commands_normalized[0];
        message.delayed_steering_command_2_normalized = p.delayed_steering_commands_normalized[1];
        message.delayed_throttle_command_1_normalized = p.delayed_throttle_commands_normalized[0];
        message.delayed_throttle_command_2_normalized = p.delayed_throttle_commands_normalized[1];
        f1tenth_mpc::seed_odometry_plant_snapshot(message, SOURCE_MAX_STEERING_RAD, snapshot);
        return step.freshness == f1tenth_localization::MotionFreshness::Fresh && estimate.valid;
    }
};

} // namespace sdu_apex::mpc_util
