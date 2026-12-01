#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "f1tenth_localization/sensor_packet_assembler.hpp"

namespace f1tenth_localization
{
namespace
{

void add_complete_packet(SensorPacketAssembler & assembler, int64_t stamp_ns)
{
  assembler.add_encoder_sample(stamp_ns, 0.1, true);
  assembler.add_encoder_sample(stamp_ns, 0.2, false);
  assembler.add_imu_sample(stamp_ns, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0, 0.0);
}

TEST(SensorPacketAssembler, RecordsNormalSourceGapWithoutReordering)
{
  SensorPacketAssembler assembler;
  std::vector<int64_t> emitted;
  assembler.set_packet_callback([&emitted](const SensorPacket & packet) {
    emitted.push_back(packet.stamp_ns);
  });

  add_complete_packet(assembler, 1'000'000'000);
  add_complete_packet(assembler, 1'100'000'000);

  EXPECT_EQ(emitted, (std::vector<int64_t>{1'000'000'000, 1'100'000'000}));
  EXPECT_EQ(assembler.diagnostics().source_reversal_count, 0U);
  EXPECT_EQ(assembler.diagnostics().duplicate_source_count, 0U);
  EXPECT_EQ(assembler.diagnostics().late_completed_packet_count, 0U);
  EXPECT_EQ(assembler.diagnostics().maximum_reorder_depth, 0U);
}

TEST(SensorPacketAssembler, ACompleteEpochSupersedesIncompleteMotion)
{
  SensorPacketAssembler assembler;
  std::vector<int64_t> emitted;
  assembler.set_packet_callback([&emitted](const SensorPacket & packet) {
    emitted.push_back(packet.stamp_ns);
  });

  constexpr int64_t earlier = 1'025'000'000;
  constexpr int64_t later = 1'050'000'000;
  assembler.add_encoder_sample(earlier, 0.1, true);
  add_complete_packet(assembler, later);

  EXPECT_EQ(emitted, (std::vector<int64_t>{later}));
  EXPECT_EQ(assembler.diagnostics().maximum_reorder_depth, 1U);
  EXPECT_EQ(assembler.diagnostics().maximum_reorder_time_ns, 25'000'000);

  assembler.add_encoder_sample(earlier, 0.1, true);
  assembler.add_encoder_sample(earlier, 0.2, false);
  assembler.add_imu_sample(earlier, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0, 0.0);

  EXPECT_EQ(emitted, (std::vector<int64_t>{later}));
  EXPECT_EQ(assembler.diagnostics().source_reversal_count, 1U);
  EXPECT_EQ(assembler.diagnostics().late_completed_packet_count, 1U);
  EXPECT_EQ(assembler.diagnostics().incomplete_packet_drop_count, 1U);
  EXPECT_EQ(assembler.diagnostics().last_emitted_source_stamp_ns, later);
}

TEST(SensorPacketAssembler, DropsConsecutiveDuplicateCompletedSourceStamp)
{
  SensorPacketAssembler assembler;
  std::size_t emitted = 0;
  assembler.set_packet_callback([&emitted](const SensorPacket &) {++emitted;});

  add_complete_packet(assembler, 1'050'000'000);
  add_complete_packet(assembler, 1'050'000'000);

  EXPECT_EQ(emitted, 1U);
  EXPECT_EQ(assembler.diagnostics().duplicate_source_count, 1U);
  EXPECT_EQ(assembler.diagnostics().source_reversal_count, 0U);
}

TEST(SensorPacketAssembler, EqualPayloadAtNewStampStillEmits)
{
  SensorPacketAssembler assembler;
  std::vector<SensorPacket> emitted;
  assembler.set_packet_callback([&](const SensorPacket & packet) {emitted.push_back(packet);});
  for (const auto stamp : {1000000000LL, 1025000000LL}) {
    assembler.add_encoder_sample(stamp, 1.0, true);
    assembler.add_encoder_sample(stamp, 2.0, false);
    assembler.add_imu_sample(stamp, 3.0, 4.0, 5.0, 0.1, 0.2, 0.3, 6.0, 7.0,
      0.11, 0.22, 0.33, 0.88, 8.0);
  }
  ASSERT_EQ(emitted.size(), 2U);
  for (const auto & packet : emitted) {
    EXPECT_DOUBLE_EQ(packet.left_angle_rad, 1.0);
    EXPECT_DOUBLE_EQ(packet.right_angle_rad, 2.0);
    EXPECT_DOUBLE_EQ(packet.ax_mps2, 3.0);
    EXPECT_DOUBLE_EQ(packet.ay_mps2, 4.0);
    EXPECT_DOUBLE_EQ(packet.az_mps2, 8.0);
    EXPECT_DOUBLE_EQ(packet.yaw_rate_radps, 5.0);
    EXPECT_DOUBLE_EQ(packet.roll_rate_radps, 6.0);
    EXPECT_DOUBLE_EQ(packet.pitch_rate_radps, 7.0);
    EXPECT_DOUBLE_EQ(packet.quaternion_x, 0.11);
    EXPECT_DOUBLE_EQ(packet.quaternion_y, 0.22);
    EXPECT_DOUBLE_EQ(packet.quaternion_z, 0.33);
    EXPECT_DOUBLE_EQ(packet.quaternion_w, 0.88);
  }
}

}  // namespace
}  // namespace f1tenth_localization
