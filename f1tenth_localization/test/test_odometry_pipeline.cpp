#include "f1tenth_localization/odometry_pipeline.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <gtest/gtest.h>

namespace f1tenth_localization
{
namespace
{
TEST(OdometryPipeline, NonRepeatingSequenceIsAlwaysFreshAndCorrected)
{
  OdometryPipeline pipeline(deployment_observer_config());
  for (int i = 0; i < 12; ++i) {
    SensorPacket packet;
    packet.stamp_ns = 1000000000 + i * 25000001;
    packet.have_left = packet.have_right = packet.have_imu = true;
    packet.left_angle_rad = 0.03 * i * i;
    packet.right_angle_rad = 0.031 * i * i;
    packet.ax_mps2 = 0.1 + 0.02 * i;
    packet.ay_mps2 = -0.03 * i;
    packet.yaw_rate_radps = 0.02 * i;
    packet.imu_yaw_rad = 0.00025 * i * i;
    packet.roll_rad = 0.0001 * i;
    packet.pitch_rad = -0.0002 * i;
    packet.roll_rate_radps = 0.001 * i;
    packet.pitch_rate_radps = -0.002 * i;
    const auto step = pipeline.step(packet, 0.01 * i, 0.15 + 0.01 * i,
      -0.002 * i, 0.15 + 0.01 * i);
    EXPECT_EQ(step.freshness, MotionFreshness::Fresh) << "packet " << i;
    EXPECT_TRUE(step.estimate.valid) << "packet " << i;
  }
}

SensorPacket moving_packet()
{
  SensorPacket packet;
  packet.stamp_ns = 1'000'000'000;
  packet.have_left = packet.have_right = packet.have_imu = true;
  packet.left_angle_rad = 0.3;
  packet.right_angle_rad = 0.31;
  packet.yaw_rate_radps = 0.4;
  packet.imu_yaw_rad = 0.2;
  packet.quaternion_z = std::sin(0.1);
  packet.quaternion_w = std::cos(0.1);
  return packet;
}

TEST(OdometryPipeline, HeldPayloadAdvancesPlantWithoutCorrection)
{
  OdometryPipeline pipeline(deployment_observer_config());
  auto packet = moving_packet();
  ASSERT_EQ(pipeline.step(packet, 0.4, 0.6, 0.1, 0.6).freshness, MotionFreshness::Fresh);
  auto expected_runtime = pipeline.runtime();
  expected_runtime.invalidate_measurement_history();
  const auto expected = expected_runtime.advance(0.5, 0.7, false, 0.1, true, 0.7);
  packet.stamp_ns += 25'000'000;
  const auto held = pipeline.step(packet, 0.5, 0.7, 0.1, 0.7);
  EXPECT_EQ(held.freshness, MotionFreshness::Held);
  EXPECT_EQ(held.raw_plant.state, expected.state);
  EXPECT_EQ(pipeline.plant().state, expected.state);
  EXPECT_EQ(held.estimate.unity_state, expected.state);
  EXPECT_DOUBLE_EQ(held.estimate.body_u_mps, expected.state[0]);
  EXPECT_DOUBLE_EQ(held.estimate.yaw_rate_radps, expected.state[2]);
  EXPECT_DOUBLE_EQ(held.estimate.yaw_rad, std::atan2(std::sin(expected.yaw_rad),
    std::cos(expected.yaw_rad)));
  EXPECT_DOUBLE_EQ(held.estimate.longitudinal_acceleration_mps2,
    expected.longitudinal_acceleration_mps2);
  EXPECT_DOUBLE_EQ(held.estimate.dt_s, 0.025);
  EXPECT_EQ(held.plant_correction_us, 0.0);
  EXPECT_FALSE(pipeline.runtime().yaw_rate_prediction_residual_valid());
  EXPECT_NE(held.estimate.yaw_rate_radps, packet.yaw_rate_radps);
}

TEST(OdometryPipeline, RequestGapIntegratesHeldCommandAndRepeatWithoutCorrection)
{
  OdometryPipeline pipeline(deployment_observer_config());
  auto packet = moving_packet();
  ASSERT_TRUE(pipeline.step(packet, .3, .6, .1, .6).estimate.valid);

  auto expected_runtime = pipeline.runtime();
  expected_runtime.invalidate_measurement_history();
  const auto expected = expected_runtime.advance(-.2, .4, false, 0., false, 0., 101);
  packet.stamp_ns += 101'000'000;
  const auto repeat = pipeline.step(packet, -.2, .4, .1, .6);
  EXPECT_EQ(repeat.freshness, MotionFreshness::Held);
  EXPECT_DOUBLE_EQ(repeat.estimate.dt_s, .101);
  EXPECT_EQ(repeat.estimate.unity_state, expected.state);

  packet.stamp_ns += 25'000'000;
  packet.yaw_rate_radps += .01;
  const auto recovered = pipeline.step(packet, -.2, .4, .09, .4);
  EXPECT_EQ(recovered.freshness, MotionFreshness::Fresh);
  EXPECT_DOUBLE_EQ(recovered.estimate.yaw_rate_radps, packet.yaw_rate_radps);
  EXPECT_NEAR(recovered.estimate.dt_s, .025, 1e-12);
}

TEST(OdometryPipeline, FreshPacketAfterLongRequestIntervalClearsGyroHistory)
{
  OdometryPipeline pipeline(deployment_observer_config());
  auto packet = moving_packet();
  ASSERT_TRUE(pipeline.step(packet, .3, .6, .1, .6).estimate.valid);
  packet.stamp_ns += 37'000'000;
  packet.yaw_rate_radps += .1;
  const auto adjacent = pipeline.step(packet, .3, .6, .1, .6);
  ASSERT_EQ(adjacent.freshness, MotionFreshness::Fresh);
  ASSERT_EQ(adjacent.raw_plant.yaw_rate_prediction_mode, 1);
  packet.stamp_ns += 38'000'000;
  packet.yaw_rate_radps += .1;
  const auto delayed = pipeline.step(packet, .3, .6, .1, .6);
  EXPECT_EQ(delayed.freshness, MotionFreshness::Fresh);
  EXPECT_EQ(delayed.raw_plant.yaw_rate_prediction_mode, 0);
  EXPECT_NEAR(delayed.estimate.dt_s, .038, 1e-12);
}

TEST(OdometryPipeline, HeldPayloadStillConsumesCommandEpoch)
{
  OdometryPipeline pipeline(deployment_observer_config());
  auto packet = moving_packet();
  pipeline.step(packet, 0.2, 0.3, 0.0, 0.3);
  packet.stamp_ns += 25'000'000;
  const auto held = pipeline.step(packet, 0.7, 0.8, 0.0, 0.8);
  EXPECT_EQ(held.freshness, MotionFreshness::Held);
  EXPECT_EQ(pipeline.plant().delayed_steering_commands_normalized,
    (std::array<double, 2>{0.2, 0.7}));
  EXPECT_EQ(pipeline.plant().delayed_throttle_commands_normalized,
    (std::array<double, 2>{0.3, 0.8}));
  auto expected_runtime = pipeline.runtime();
  expected_runtime.invalidate_measurement_history();
  const auto expected = expected_runtime.advance(-0.4, 0.1, false, 0.0, true, 0.1);
  packet.stamp_ns += 25'000'000;
  pipeline.step(packet, -0.4, 0.1, 0.0, 0.1);
  EXPECT_EQ(pipeline.plant().state, expected.state);
  EXPECT_EQ(pipeline.plant().delayed_steering_commands_normalized,
    (std::array<double, 2>{0.7, -0.4}));
  EXPECT_EQ(pipeline.plant().delayed_throttle_commands_normalized,
    (std::array<double, 2>{0.8, 0.1}));
}

TEST(OdometryPipeline, HeldSteeringFeedbackDoesNotResetRack)
{
  OdometryPipeline pipeline(deployment_observer_config());
  auto packet = moving_packet();
  pipeline.step(packet, 0.8, 0.5, 0.1, 0.5);
  auto predicted_runtime = pipeline.runtime();
  auto reset_runtime = pipeline.runtime();
  const auto predicted = predicted_runtime.advance(0.8, 0.5, false, 0.1);
  const auto reset = reset_runtime.advance(0.8, 0.5, true, 0.1);
  packet.stamp_ns += 25'000'000;
  pipeline.step(packet, 0.8, 0.5, 0.1, 0.5);
  EXPECT_DOUBLE_EQ(pipeline.plant().state[13], predicted.state[13]);
  EXPECT_NE(pipeline.plant().state[13], reset.state[13]);
}

const std::array<double SensorPacket::*, 12> motion_channels{{
  &SensorPacket::left_angle_rad, &SensorPacket::right_angle_rad,
  &SensorPacket::quaternion_x, &SensorPacket::quaternion_y,
  &SensorPacket::quaternion_z, &SensorPacket::quaternion_w,
  &SensorPacket::roll_rate_radps, &SensorPacket::pitch_rate_radps,
  &SensorPacket::yaw_rate_radps, &SensorPacket::ax_mps2,
  &SensorPacket::ay_mps2, &SensorPacket::az_mps2}};

TEST(OdometryPipeline, FreshnessIncludesEveryMeasurementChannel)
{
  OdometryPipeline pipeline(deployment_observer_config());
  auto packet = moving_packet();
  EXPECT_EQ(pipeline.step(packet, 0.0, 0.0, 0.0, 0.0).freshness, MotionFreshness::Fresh);
  for (const auto channel : motion_channels) {
    // The smallest representable change is distinct; there is no epsilon gate.
    packet.stamp_ns += 25'000'000;
    packet.*channel = std::nextafter(packet.*channel, 1.0);
    EXPECT_EQ(pipeline.step(packet, 0.0, 0.0, 0.0, 0.0).freshness, MotionFreshness::Fresh);
    packet.stamp_ns += 25'000'000;
    EXPECT_EQ(pipeline.step(packet, 0.1, 0.2, 0.05, 0.3).freshness, MotionFreshness::Held);
  }
}

TEST(OdometryPipeline, NonfinitePayloadNeverBecomesAcceptedBaseline)
{
  for (const auto channel : motion_channels) {
    OdometryPipeline pipeline(deployment_observer_config());
    auto packet = moving_packet();
    auto invalid = packet;
    invalid.*channel = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(pipeline.step(invalid, 0.0, 0.0, 0.0, 0.0).freshness, MotionFreshness::Invalid);
    packet.stamp_ns += 25'000'000;
    EXPECT_EQ(pipeline.step(packet, 0.0, 0.0, 0.0, 0.0).freshness, MotionFreshness::Fresh);
    invalid.stamp_ns = packet.stamp_ns + 25'000'000;
    invalid.*channel = std::numeric_limits<double>::infinity();
    const auto rejected = pipeline.step(invalid, 0.0, 0.0, 0.0, 0.0);
    EXPECT_EQ(rejected.freshness, MotionFreshness::Invalid);
    EXPECT_TRUE(rejected.estimate.valid);
    EXPECT_TRUE(std::isfinite(rejected.estimate.yaw_rate_radps));
    packet.stamp_ns = invalid.stamp_ns + 25'000'000;
    EXPECT_EQ(pipeline.step(packet, 0.0, 0.0, 0.0, 0.0).freshness, MotionFreshness::Held);
  }
}

TEST(OdometryPipeline, ConstantStandstillRemainsFiniteAndCanStart)
{
  OdometryPipeline pipeline(deployment_observer_config());
  SensorPacket packet;
  packet.stamp_ns = 1'000'000'000;
  packet.have_left = packet.have_right = packet.have_imu = true;
  pipeline.step(packet, 0.0, 0.0, 0.0, 0.0);
  for (int i = 0; i < 200; ++i) {
    packet.stamp_ns += 25000000;
    const auto held = pipeline.step(packet, 0.0, 0.0, 0.0, 0.0);
    EXPECT_EQ(held.freshness, MotionFreshness::Held);
    EXPECT_TRUE(held.estimate.valid);
    EXPECT_TRUE(std::isfinite(held.estimate.x_m));
    for (const auto value : held.estimate.unity_state) EXPECT_TRUE(std::isfinite(value));
  }
  for (int i = 0; i < 10; ++i) {
    packet.stamp_ns += 25'000'000;
    EXPECT_EQ(pipeline.step(packet, 0.0, 0.7, 0.0, 0.0).freshness, MotionFreshness::Held);
  }
  EXPECT_GT(pipeline.plant().state[0], 0.0);
  packet.stamp_ns += 25'000'000;
  packet.az_mps2 = 0.01;
  EXPECT_EQ(pipeline.step(packet, 0.0, 0.7, 0.0, 0.7).freshness, MotionFreshness::Fresh);
  EXPECT_TRUE(pipeline.runtime().yaw_rate_prediction_residual_valid());
}

}  // namespace
}  // namespace f1tenth_localization
