#include "f1tenth_localization/odometry_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace f1tenth_localization
{
namespace
{

bool finite_motion_payload(const SensorPacket & p)
{
  return std::isfinite(p.left_angle_rad) && std::isfinite(p.right_angle_rad) &&
    std::isfinite(p.quaternion_x) && std::isfinite(p.quaternion_y) &&
    std::isfinite(p.quaternion_z) && std::isfinite(p.quaternion_w) &&
    std::isfinite(p.roll_rate_radps) && std::isfinite(p.pitch_rate_radps) &&
    std::isfinite(p.yaw_rate_radps) && std::isfinite(p.ax_mps2) &&
    std::isfinite(p.ay_mps2) && std::isfinite(p.az_mps2) &&
    std::isfinite(p.imu_yaw_rad) && std::isfinite(p.roll_rad) &&
    std::isfinite(p.pitch_rad) &&
    std::abs(std::cos(p.pitch_rad) * std::cos(p.roll_rad)) >= 1.0e-8;
}

bool equal_motion_payload(const SensorPacket & a, const SensorPacket & b)
{
  return a.left_angle_rad == b.left_angle_rad && a.right_angle_rad == b.right_angle_rad &&
    a.quaternion_x == b.quaternion_x && a.quaternion_y == b.quaternion_y &&
    a.quaternion_z == b.quaternion_z && a.quaternion_w == b.quaternion_w &&
    a.roll_rate_radps == b.roll_rate_radps && a.pitch_rate_radps == b.pitch_rate_radps &&
    a.yaw_rate_radps == b.yaw_rate_radps && a.ax_mps2 == b.ax_mps2 &&
    a.ay_mps2 == b.ay_mps2 && a.az_mps2 == b.az_mps2;
}

double microseconds_since(std::chrono::steady_clock::time_point start)
{
  return std::chrono::duration<double, std::micro>(
    std::chrono::steady_clock::now() - start).count();
}

}  // namespace

OdometryPipeline::OdometryPipeline(const OdometryObserverConfig & config)
: observer_(config), runtime_(config.imu_reference_forward_m)
{
}

OdometryPipelineStep OdometryPipeline::step(
  const SensorPacket & packet,
  double steering_command_norm, double throttle_command_norm,
  double steering_feedback_rad, double throttle_feedback_norm)
{
  if (packet.stamp_ns <= 0) throw std::invalid_argument("missing odometry epoch stamp");
  if (!origin_ns_) {
    origin_ns_ = packet.stamp_ns;
    elapsed_ticks_ = -25;
  }
  const auto elapsed_ticks = std::llround((packet.stamp_ns - origin_ns_) * 1.e-6);
  const auto ticks = elapsed_ticks - elapsed_ticks_;
  if (ticks <= 0) throw std::invalid_argument("non-increasing odometry epoch stamp");
  elapsed_ticks_ = elapsed_ticks;
  const double stamp_s = elapsed_ticks * 0.001;

  OdometryPipelineStep result;
  result.freshness = !packet.complete() || !finite_motion_payload(packet) ?
    MotionFreshness::Invalid : (have_accepted_packet_ &&
    equal_motion_payload(packet, accepted_packet_) ? MotionFreshness::Held : MotionFreshness::Fresh);
  const bool fresh = result.freshness == MotionFreshness::Fresh;
  if (!fresh || ticks >= 38) runtime_.invalidate_measurement_history();
  auto start = std::chrono::steady_clock::now();
  plant_ = runtime_.advance(
    steering_command_norm, throttle_command_norm, fresh, steering_feedback_rad,
    fresh, throttle_feedback_norm, ticks);
  result.plant_advance_us = microseconds_since(start);
  result.raw_plant = plant_;

  OdometryObservation observation;
  observation.stamp_s = stamp_s;
  observation.left_angle_rad = packet.left_angle_rad;
  observation.right_angle_rad = packet.right_angle_rad;
  observation.ax_mps2 = packet.ax_mps2;
  observation.ay_mps2 = packet.ay_mps2;
  observation.yaw_rate_radps = packet.yaw_rate_radps;
  observation.yaw_rad = packet.imu_yaw_rad;
  observation.roll_rad = packet.roll_rad;
  observation.pitch_rad = packet.pitch_rad;
  observation.roll_rate_radps = packet.roll_rate_radps;
  observation.pitch_rate_radps = packet.pitch_rate_radps;
  observation.steering_feedback_rad = steering_feedback_rad;
  observation.throttle_feedback = throttle_feedback_norm;
  observation.actuator_feedback_valid = true;
  observation.steering_command_normalized = steering_command_norm;
  observation.throttle_command_normalized = throttle_command_norm;
  observation.actuator_command_valid = true;
  observation.physx_forward_velocity_mps = plant_.state[0];
  observation.physx_lateral_velocity_com_mps = plant_.state[1];
  observation.physx_yaw_rate_radps = plant_.state[2];
  observation.physx_yaw_rad = plant_.yaw_rad;
  observation.physx_longitudinal_acceleration_mps2 = plant_.longitudinal_acceleration_mps2;
  observation.physx_lateral_acceleration_mps2 = plant_.lateral_acceleration_mps2;
  observation.physx_rear_axle_x_m = plant_.rear_axle_x_m;
  observation.physx_rear_axle_y_m = plant_.rear_axle_y_m;
  observation.physx_pose_valid = true;
  std::copy(plant_.state.begin() + 3, plant_.state.begin() + 7,
    observation.physx_wheel_omega_radps.begin());
  observation.physx_wheel_rotation_angle_rad = plant_.wheel_rotation_angle_rad;
  observation.physx_wheel_encoder_angle_prediction_rad =
    plant_.wheel_encoder_angle_prediction_rad;
  observation.physx_state = plant_.state;
  observation.physx_longitudinal_slip = plant_.longitudinal_slip;
  observation.physx_lateral_slip = plant_.lateral_slip;
  observation.physx_normal_load_n = plant_.normal_load_n;
  observation.physx_state_valid = true;

  start = std::chrono::steady_clock::now();
  result.estimate = observer_.update(observation, result.freshness);
  result.observer_update_us = microseconds_since(start);

  if (!fresh || !result.estimate.valid || result.estimate.stamp_s != stamp_s) return result;
  accepted_packet_ = packet;
  have_accepted_packet_ = true;
  const auto & estimate = result.estimate;
  start = std::chrono::steady_clock::now();
  plant_.state = runtime_.correct(
    estimate.body_u_mps, estimate.body_v_com_mps,
    estimate.yaw_rate_radps, estimate.yaw_rad,
    estimate.roll_rad, estimate.pitch_rad,
    estimate.unity_state[8],
    estimate.roll_rate_radps, estimate.pitch_rate_radps,
    estimate.wheel_omega_radps);
  result.plant_correction_us = microseconds_since(start);
  plant_.yaw_rad = estimate.yaw_rad;
  plant_.longitudinal_acceleration_mps2 = estimate.longitudinal_acceleration_mps2;
  plant_.lateral_acceleration_mps2 = estimate.lateral_acceleration_mps2;
  return result;
}

}  // namespace f1tenth_localization
