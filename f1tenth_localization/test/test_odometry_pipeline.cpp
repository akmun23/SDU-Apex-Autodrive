#include "f1tenth_localization/bridge_epoch_assembler.hpp"
#include "f1tenth_localization/odometry_pipeline.hpp"
#include <cmath>
#include <gtest/gtest.h>

namespace f1tenth_localization
{
namespace
{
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

TEST(OdometryPipeline, ConstantStandstillRemainsFiniteAndCanStart)
{
  OdometryPipeline pipeline(deployment_observer_config());
  SensorPacket packet;
  packet.stamp_ns = 1'000'000'000;
  packet.have_left = packet.have_right = packet.have_imu = true;
  pipeline.step(packet, 0.0, 0.0, 0.0, 0.0);
  // One sustained static run; repeated packets are held, not fused as observations.
  for (int i = 0; i < 199; ++i) {
    packet.stamp_ns += 25'000'000;
    pipeline.step(packet, 0., 0., 0., 0.);
  }
  packet.stamp_ns += 25'000'000;
  const auto held = pipeline.step(packet, 0., 0., 0., 0.);
  EXPECT_EQ(held.freshness, MotionFreshness::Held);
  EXPECT_TRUE(held.estimate.valid);
  EXPECT_TRUE(std::isfinite(held.estimate.x_m));
  for (const auto value : held.estimate.unity_state) EXPECT_TRUE(std::isfinite(value));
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

using f1tenth_localization::BridgeEpochAssembler;
using f1tenth_localization::SensorPacket;

TEST(BridgeEpochAssembler, LateCallbacksPreserveIssuedCommandTimeline)
{
  BridgeEpochAssembler join;
  SensorPacket input{};
  input.stamp_ns = 1'000'000'000;
  input.have_left = input.have_right = input.have_imu = true;
  auto packet = input;
  BridgeEpochAssembler::Command command{}, feedback{};
  ASSERT_TRUE(join.push_feedback(input.stamp_ns, -.1, .3));
  join.push_packet(input);
  ASSERT_FALSE(join.pop_ready(&packet, &command, &feedback));
  ASSERT_TRUE(join.push_command(input.stamp_ns, .1, .2));
  ASSERT_TRUE(join.pop_ready(&packet, &command, &feedback));
  EXPECT_EQ(command.stamp_ns, packet.stamp_ns);
  EXPECT_DOUBLE_EQ(command.steering_normalized, .1);
  EXPECT_DOUBLE_EQ(feedback.steering_normalized, -.1);

  for (int i = 1; i <= 3; ++i) {
    input.stamp_ns += 25'000'000;
    ASSERT_TRUE(join.push_command(input.stamp_ns, .1 * i, .2 * i));
    if (i != 1) join.push_packet(input);
    EXPECT_FALSE(join.pop_ready(&packet, &command, &feedback));
  }
  ASSERT_TRUE(join.push_feedback(input.stamp_ns, .2, .6));
  for (int i = 1; i <= 3; ++i) {
    ASSERT_TRUE(join.pop_ready(&packet, &command, &feedback));
    EXPECT_EQ(packet.stamp_ns, 1'000'000'000 + i * 25'000'000);
    EXPECT_DOUBLE_EQ(command.throttle_normalized, .2 * i);
    EXPECT_EQ(packet.complete(), i == 3);
    EXPECT_EQ(feedback.stamp_ns != 0, i == 3);
  }
  EXPECT_FALSE(join.pop_ready(&packet, &command, &feedback));
}
