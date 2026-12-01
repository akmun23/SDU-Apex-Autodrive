#include "mpc_plant_snapshot.hpp"
#include "mpc_control_time_predictor.hpp"

#include <gtest/gtest.h>
#include <array>

namespace f1tenth_mpc {
namespace {

TEST(MpcPlantSnapshot, DelayedPredictionOnlySnapshotUsesEstimatedYawRate)
{
    constexpr int64_t snapshot_stamp_ns = 1000000000;
    constexpr int64_t odom_stamp_ns = snapshot_stamp_ns + 25000000;
    sdu_apex_msgs::msg::UnityPlantState snapshot;
    snapshot.sensor_corrected_state_mask = 0;
    snapshot.longitudinal_velocity_mps = 2.0;
    snapshot.yaw_rate_radps = 0.25;
    snapshot.gyro_yaw_rate_radps = 1.25;
    snapshot.delayed_throttle_command_1_normalized = 0.5;
    snapshot.delayed_throttle_command_2_normalized = 0.5;
    snapshot.body_height_m = 0.00464804098;
    snapshot.wheel_omega_radps.fill(2.0 / 0.059);
    MpcModelState_t seeded{};
    seed_odometry_plant_snapshot(snapshot, UNITY_SOURCE_MAX_STEERING_RAD, seeded);
    EXPECT_FLOAT_EQ(seeded.r, 0.25f);

    std::array<MpcTrajectorySample_t, 4> trajectory{{
        {0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.5, 0.5, 0.0},
        {1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.5, 0.5, 0.0},
        {2.0, 1.0, 1.0, 1.5707963267948966, 0.0, 2.0, 0.5, 0.5, 0.0},
        {3.0, 0.0, 1.0, 3.1415926535897932, 0.0, 2.0, 0.5, 0.5, 0.0}}};
    std::size_t count = trajectory.size();
    double lap_length = 0.0;
    ASSERT_TRUE(mpc_trajectory_prepare(trajectory.data(), &count, &lap_length));
    MpcSynchronizedState odom{};
    odom.source_stamp_ns = odom_stamp_ns;
    odom.map_x = 0.05;
    odom.u = 2.0;
    odom.yaw_rate = 0.25;
    MpcPathProjection_t projection{};
    projection.s = 0.05;
    MpcCommandHistory commands;
    ASSERT_TRUE(commands.push({snapshot_stamp_ns, 0.0, 0.5, true}));
    const auto predict = [&](const MpcModelState_t & plant, MpcControlTimePrediction * out) {
        return predict_to_control_time(MpcControlTimeMode::kAcceptedModelCommandHistory,
            odom, odom_stamp_ns + 10000000, commands, trajectory.data(), count,
            lap_length, 0, &projection, &plant, snapshot_stamp_ns, 0.0,
            MpcControlTimePredictorConfig{}, out);
    };
    MpcControlTimePrediction prediction{};
    ASSERT_EQ(predict(seeded, &prediction), MpcControlTimeStatus::kOk);
    EXPECT_DOUBLE_EQ(prediction.plant_to_sensor_s, 0.025);
    EXPECT_EQ(prediction.plant_handoff_stamp_ns, odom_stamp_ns);
    EXPECT_FLOAT_EQ(prediction.plant_handoff_state.r, 0.25f);

    // The delayed interval changes hidden wheel state before the odometry reanchor.
    auto raw_gyro_seed = seeded;
    raw_gyro_seed.r = static_cast<float>(snapshot.gyro_yaw_rate_radps);
    MpcControlTimePrediction raw_gyro_prediction{};
    ASSERT_EQ(predict(raw_gyro_seed, &raw_gyro_prediction), MpcControlTimeStatus::kOk);
    EXPECT_NE(prediction.plant_handoff_state.source_plant_internal_state[
        MPC_PLANT_STATE_WHEEL_OMEGA_RL],
        raw_gyro_prediction.plant_handoff_state.source_plant_internal_state[
        MPC_PLANT_STATE_WHEEL_OMEGA_RL]);
}

}  // namespace
}  // namespace f1tenth_mpc
