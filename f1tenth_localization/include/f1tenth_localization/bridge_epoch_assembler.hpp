#pragma once

#include "f1tenth_localization/bridge_request_command_history.hpp"
#include "f1tenth_localization/sensor_packet_assembler.hpp"

#include <algorithm>
#include <deque>
#include <stdexcept>

namespace f1tenth_localization
{

// DDS topics may arrive in any order. Never replace a missing epoch with the
// most recently received actuator sample. The caller serializes all methods.
class BridgeEpochAssembler
{
public:
  using Command = BridgeRequestCommandHistory::Command;

  bool push_command(int64_t stamp, double steering, double throttle)
  {
    return throttle >= 0.0 && commands_.push(stamp, steering, throttle);
  }

  bool push_feedback(int64_t stamp, double steering, double throttle)
  {
    return throttle >= 0.0 && feedback_.push(stamp, steering, throttle);
  }

  void push_packet(const SensorPacket & packet)
  {
    if (!packet.complete() || packet.stamp_ns <= last_packet_stamp_)
      throw std::runtime_error("non-increasing or incomplete Bridge sensor epoch");
    if (packets_.size() == BridgeRequestCommandHistory::kCapacity) packets_.pop_front();
    last_packet_stamp_ = packet.stamp_ns;
    packets_.push_back(packet);
  }

  bool pop_ready(SensorPacket * packet, Command * command, Command * feedback)
  {
    if (!packet || !command || !feedback || packets_.empty()) return false;
    const auto ready = std::find_if(packets_.begin(), packets_.end(), [&](const auto & p) {
        return commands_.find_exact(p.stamp_ns, command) &&
               feedback_.find_exact(p.stamp_ns, feedback);
      });
    if (ready == packets_.end()) return false;

    // A later complete epoch bounds the gap. Advance any known intervening
    // commands without inventing missing sensor or actuator feedback.
    Command missing{};
    if (last_output_stamp_ && commands_.find_next(last_output_stamp_, ready->stamp_ns, &missing)) {
      *packet = SensorPacket{};
      packet->stamp_ns = missing.stamp_ns;
      *command = missing;
      *feedback = {};
    } else {
      *packet = *ready;
      packets_.erase(packets_.begin(), std::next(ready));
    }
    last_output_stamp_ = packet->stamp_ns;
    return true;
  }

private:
  BridgeRequestCommandHistory commands_;
  BridgeRequestCommandHistory feedback_;
  std::deque<SensorPacket> packets_;
  int64_t last_packet_stamp_{};
  int64_t last_output_stamp_{};
};

}  // namespace f1tenth_localization
