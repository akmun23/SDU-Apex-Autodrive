#ifndef F1TENTH_LOCALIZATION__SENSOR_PACKET_ASSEMBLER_HPP_
#define F1TENTH_LOCALIZATION__SENSOR_PACKET_ASSEMBLER_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <utility>

namespace f1tenth_localization
{

struct SensorPacket
{
  int64_t stamp_ns{0};
  double left_angle_rad{0.0};
  double right_angle_rad{0.0};
  double quaternion_x{0.0};
  double quaternion_y{0.0};
  double quaternion_z{0.0};
  double quaternion_w{1.0};
  double az_mps2{0.0};
  double ax_mps2{0.0};
  double ay_mps2{0.0};
  double yaw_rate_radps{0.0};
  double imu_yaw_rad{0.0};
  double roll_rad{0.0};
  double pitch_rad{0.0};
  double roll_rate_radps{0.0};
  double pitch_rate_radps{0.0};
  bool have_left{false};
  bool have_right{false};
  bool have_imu{false};

  bool complete() const noexcept
  {
    return have_left && have_right && have_imu;
  }
};

class SensorPacketAssembler final
{
public:
  using PacketCallback = std::function<void(const SensorPacket &)>;

  SensorPacketAssembler() = default;
  void set_packet_callback(PacketCallback callback);

  void add_encoder_sample(int64_t source_stamp_ns, double angle, bool left);
  void add_imu_sample(
    int64_t source_stamp_ns, double ax, double ay, double yaw_rate, double yaw,
    double roll, double pitch, double roll_rate, double pitch_rate,
    double quaternion_x, double quaternion_y, double quaternion_z, double quaternion_w,
    double az);

  std::uint64_t packet_drop_count() const noexcept;
  std::uint64_t packet_coherence_fault_count() const noexcept;

private:
  void emit_ready_packet(std::map<int64_t, SensorPacket>::iterator ready);

  template<typename Update>
  void update_packet(int64_t source_stamp_ns, Update && update);

  std::map<int64_t, SensorPacket> pending_;
  static constexpr std::size_t kMaximumPendingPackets = 64;
  std::uint64_t packet_drop_count_{0};
  std::uint64_t packet_coherence_fault_count_{0};
  int64_t last_emitted_source_stamp_ns_{0};
  PacketCallback packet_callback_;
};

}  // namespace f1tenth_localization

#endif  // F1TENTH_LOCALIZATION__SENSOR_PACKET_ASSEMBLER_HPP_
