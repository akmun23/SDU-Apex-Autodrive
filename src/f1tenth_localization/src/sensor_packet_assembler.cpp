#include "f1tenth_localization/sensor_packet_assembler.hpp"

#include <algorithm>
#include <iterator>

namespace f1tenth_localization
{

void SensorPacketAssembler::set_packet_callback(PacketCallback callback)
{
  packet_callback_ = std::move(callback);
}

void SensorPacketAssembler::reset()
{
  pending_.clear();
  last_emitted_stamp_ns_ = 0;
}

template<typename Update>
void SensorPacketAssembler::update_packet(int64_t source_stamp_ns, Update && update)
{
  if (source_stamp_ns <= 0) {
    return;
  }
  auto & packet = pending_[source_stamp_ns];
  packet.stamp_ns = source_stamp_ns;
  update(packet);

  process_ready_packets();
  if (pending_.size() > kMaximumPendingPackets) {
    pending_.erase(pending_.begin());
  }
}

void SensorPacketAssembler::add_encoder_sample(
  int64_t source_stamp_ns, double angle, bool left)
{
  update_packet(source_stamp_ns, [angle, left](SensorPacket & packet) {
    if (left) {
      packet.left_angle_rad = angle;
      packet.have_left = true;
    } else {
      packet.right_angle_rad = angle;
      packet.have_right = true;
    }
  });
}

void SensorPacketAssembler::add_imu_sample(
  int64_t source_stamp_ns, double ax, double ay, double yaw_rate, double yaw,
  double roll, double pitch, double roll_rate, double pitch_rate,
  double quaternion_x, double quaternion_y, double quaternion_z, double quaternion_w,
  double az)
{
  update_packet(source_stamp_ns, [=](SensorPacket & packet) {
    packet.quaternion_x = quaternion_x;
    packet.quaternion_y = quaternion_y;
    packet.quaternion_z = quaternion_z;
    packet.quaternion_w = quaternion_w;
    packet.az_mps2 = az;
    packet.ax_mps2 = ax;
    packet.ay_mps2 = ay;
    packet.yaw_rate_radps = yaw_rate;
    packet.imu_yaw_rad = yaw;
    packet.roll_rad = roll;
    packet.pitch_rad = pitch;
    packet.roll_rate_radps = roll_rate;
    packet.pitch_rate_radps = pitch_rate;
    packet.have_imu = true;
  });
}

void SensorPacketAssembler::process_ready_packets()
{
  const auto ready = std::find_if(pending_.begin(), pending_.end(),
      [](const auto & entry) {return entry.second.complete();});
  if (ready == pending_.end()) return;

  const SensorPacket packet = ready->second;
  pending_.erase(pending_.begin(), std::next(ready));
  if (packet.stamp_ns <= last_emitted_stamp_ns_) return;
  last_emitted_stamp_ns_ = packet.stamp_ns;
  if (packet_callback_) packet_callback_(packet);
}

}  // namespace f1tenth_localization
