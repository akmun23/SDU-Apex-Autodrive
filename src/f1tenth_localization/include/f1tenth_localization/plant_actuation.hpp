#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace f1tenth_localization::detail
{

inline constexpr std::size_t kPhysicsStepsPerPacket = 25;
inline constexpr float kSteeringRateDegPerS = 183.346f;
inline constexpr float kSteeringLimitDeg = 30.0f;
inline constexpr float kPi = 3.14159265358979323846f;

struct PhysxPacketActuation
{
  float throttle_normalized{};
  std::array<float, kPhysicsStepsPerPacket> steering_angles_deg{};
};

inline float unity_steering_step(float angle_deg, float command_norm)
{
  const float command = std::clamp(command_norm, -1.0f, 1.0f);
  const float threshold = angle_deg / kSteeringLimitDeg;
  const float increment = kSteeringRateDegPerS * 0.001f;
  const float target = -command * kSteeringLimitDeg;
  if (command > threshold) {
    angle_deg -= increment;
    if (angle_deg <= target) angle_deg = target;
  } else {
    angle_deg += increment;
    if (angle_deg >= target) angle_deg = target;
  }
  return angle_deg;
}

}  // namespace f1tenth_localization::detail
