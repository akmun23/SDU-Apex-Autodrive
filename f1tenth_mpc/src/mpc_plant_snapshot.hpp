#pragma once

#include "unity_source_plant.hpp"
#include "vehicle_model.h"

#include <sdu_apex_msgs/msg/unity_plant_state.hpp>
#include <algorithm>

namespace f1tenth_mpc {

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

}  // namespace f1tenth_mpc
