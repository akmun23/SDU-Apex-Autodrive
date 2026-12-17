#include "gpu_amcl_cpp/helpers/math_utils.hpp"
#include "gpu_amcl_cpp/helpers/localization_math.hpp"

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_with_covariance.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

namespace gpu_amcl_cpp {
namespace {

/** Local odometry trust filter for rear encoders and IMU.
 * `sensor_odometry_node` owns the motion estimate; this node rejects impossible
 * source jumps and supplies covariance to AMCL. Neither AMCL output nor
 * simulator truth enters this filter. Frozen encoders during braking do not
 * trigger a reset. */
class OdometryTrustFilter final : public rclcpp::Node
{
public:
  explicit OdometryTrustFilter(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  void odom_callback(nav_msgs::msg::Odometry::ConstSharedPtr msg);

  void declare_all_parameters();
  void load_parameters();
  Eigen::Matrix3d odom_process_covariance(
    const nav_msgs::msg::Odometry & msg) const;

  void predict(const Eigen::Vector3d & delta, const Eigen::Matrix3d & q, double dt);
  void publish_pose(const rclcpp::Time & stamp);
  void publish_odom(const rclcpp::Time & stamp, const nav_msgs::msg::Odometry & source);

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

  Eigen::Vector3d state_{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d covariance_{Eigen::Matrix3d::Identity()};
  Eigen::Vector3d previous_odom_{Eigen::Vector3d::Zero()};
  rclcpp::Time previous_odom_stamp_{0, 0, RCL_ROS_TIME};

  bool initialized_{false};
  bool odom_received_{false};

  double process_noise_scale_{1.0};
  double process_noise_xy_m2_per_m_{0.0004};
  double process_noise_xy_m2_per_s_{0.0001};
  double process_noise_yaw2_per_rad_{0.0004};
  double process_noise_yaw2_per_m_{0.0001};
  double max_odom_delta_m_{20.0};
  bool publish_tf_{false};

  std::string odom_topic_{"/odom"};
  std::string output_topic_{"/ekf_pose"};
  std::string output_odom_topic_{"/ekf_odom"};
  std::string odom_frame_{"odom"};

  mutable std::mutex mutex_;
};

constexpr double kMinVariance = 1.0e-6;

double finite_or(double value, double fallback)
{
  return std::isfinite(value) ? value : fallback;
}

geometry_msgs::msg::PoseWithCovariance planar_pose(
  const Eigen::Vector3d & state, const Eigen::Matrix3d & covariance)
{
  geometry_msgs::msg::PoseWithCovariance result;
  result.pose = math_utils::vec_to_pose(state);
  auto & c = result.covariance;
  c.fill(0.0);
  constexpr int axes[]{0, 1, 5};  // ROS pose order: x, y, z, roll, pitch, yaw.
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      c[axes[i] * 6 + axes[j]] = covariance(i, j);
    }
  }
  return result;
}

OdometryTrustFilter::OdometryTrustFilter(const rclcpp::NodeOptions & options)
: Node("ekf_localization", options)
{
  declare_all_parameters();
  load_parameters();

  pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
    output_topic_, rclcpp::QoS(10).reliable());
  odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(
    output_odom_topic_, rclcpp::QoS(100).reliable());
  if (publish_tf_) {
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
  }
  const auto sensor_qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();
  odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
    odom_topic_, sensor_qos,
    std::bind(&OdometryTrustFilter::odom_callback, this, std::placeholders::_1));

  RCLCPP_INFO(
    get_logger(),
    "Local odometry trust filter ready: %s -> %s and %s in frame %s",
    odom_topic_.c_str(), output_odom_topic_.c_str(), output_topic_.c_str(), odom_frame_.c_str());
}

void OdometryTrustFilter::declare_all_parameters()
{
  declare_parameter("odom_topic", odom_topic_);
  declare_parameter("output_topic", output_topic_);
  declare_parameter("output_odom_topic", output_odom_topic_);
  declare_parameter("odom_frame", odom_frame_);
  declare_parameter("process_noise_scale", process_noise_scale_);
  declare_parameter("process_noise_xy_m2_per_m", process_noise_xy_m2_per_m_);
  declare_parameter("process_noise_xy_m2_per_s", process_noise_xy_m2_per_s_);
  declare_parameter("process_noise_yaw2_per_rad", process_noise_yaw2_per_rad_);
  declare_parameter("process_noise_yaw2_per_m", process_noise_yaw2_per_m_);
  declare_parameter("max_odom_delta_m", max_odom_delta_m_);
  declare_parameter("publish_tf", publish_tf_);
}

void OdometryTrustFilter::load_parameters()
{
  odom_topic_ = get_parameter("odom_topic").as_string();
  output_topic_ = get_parameter("output_topic").as_string();
  output_odom_topic_ = get_parameter("output_odom_topic").as_string();
  odom_frame_ = get_parameter("odom_frame").as_string();
  process_noise_scale_ = std::max(
    0.0, get_parameter("process_noise_scale").as_double());
  process_noise_xy_m2_per_m_ = std::max(
    0.0, get_parameter("process_noise_xy_m2_per_m").as_double());
  process_noise_xy_m2_per_s_ = std::max(
    0.0, get_parameter("process_noise_xy_m2_per_s").as_double());
  process_noise_yaw2_per_rad_ = std::max(
    0.0, get_parameter("process_noise_yaw2_per_rad").as_double());
  process_noise_yaw2_per_m_ = std::max(
    0.0, get_parameter("process_noise_yaw2_per_m").as_double());
  max_odom_delta_m_ = std::max(
    1.0, get_parameter("max_odom_delta_m").as_double());
  publish_tf_ = get_parameter("publish_tf").as_bool();
}

Eigen::Matrix3d OdometryTrustFilter::odom_process_covariance(
  const nav_msgs::msg::Odometry & msg) const
{
  Eigen::Matrix3d q = Eigen::Matrix3d::Zero();
  const auto & c = msg.pose.covariance;
  q(0, 0) = std::max(kMinVariance, finite_or(c[0], 0.01));
  q(0, 1) = finite_or(c[1], 0.0);
  q(1, 0) = finite_or(c[6], 0.0);
  q(1, 1) = std::max(kMinVariance, finite_or(c[7], 0.01));
  q(2, 2) = std::max(kMinVariance, finite_or(c[35], 0.01));
  return 0.5 * (q + q.transpose());
}

void OdometryTrustFilter::predict(
  const Eigen::Vector3d & delta, const Eigen::Matrix3d & q, double dt)
{
  const Eigen::Vector3d previous_state = state_;
  const double distance = std::hypot(delta[0], delta[1]);
  const double bounded_dt = std::clamp(dt, 0.0, 0.5);
  // The covariance on the raw /odom message describes the current absolute
  // observer uncertainty. It is not a per-sample process covariance; adding
  // it at every 20 Hz callback would inflate the reported variance by roughly
  // 20x per second. Use the configured motion-noise densities for propagation
  // and retain the raw covariance only as a conservative lower bound below.
  Eigen::Matrix3d motion_q = Eigen::Matrix3d::Zero();
  motion_q(0, 0) = process_noise_xy_m2_per_m_ * distance +
    process_noise_xy_m2_per_s_ * bounded_dt;
  motion_q(1, 1) = motion_q(0, 0);
  motion_q(2, 2) = process_noise_yaw2_per_rad_ * std::abs(delta[2]) +
    process_noise_yaw2_per_m_ * distance;
  covariance_ = localization_math::propagate_pose_covariance(
    covariance_, previous_state, delta, process_noise_scale_ * motion_q);
  state_ = math_utils::se2_compose(state_, delta);
  // The source covariance remains a floor on the propagated uncertainty. It
  // is never repeatedly injected as process noise.
  for (int i = 0; i < 3; ++i) {
    covariance_(i, i) = std::max(covariance_(i, i), q(i, i));
  }
  covariance_(0, 0) = std::max(kMinVariance, covariance_(0, 0));
  covariance_(1, 1) = std::max(kMinVariance, covariance_(1, 1));
  covariance_(2, 2) = std::max(kMinVariance, covariance_(2, 2));
}

void OdometryTrustFilter::odom_callback(nav_msgs::msg::Odometry::ConstSharedPtr msg)
{
  const rclcpp::Time stamp(msg->header.stamp, get_clock()->get_clock_type());
  const Eigen::Vector3d odom_pose = math_utils::pose_to_vec(msg->pose.pose);
  if (!odom_pose.allFinite()) {
    return;
  }

  bool publish = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (odom_received_ && stamp <= previous_odom_stamp_) {
      return;
    }

    if (!odom_received_) {
      // The conditioned odometry frame starts at the first valid sensor-odometry sample.
      // This is an origin choice, not a reset based on wheel motion.
      previous_odom_ = odom_pose;
      previous_odom_stamp_ = stamp;
      odom_received_ = true;
      initialized_ = true;
      state_.setZero();
      covariance_ = odom_process_covariance(*msg);
      publish = true;
    } else {
      const Eigen::Vector3d delta =
        math_utils::se2_relative(previous_odom_, odom_pose);
      const double dt = (stamp - previous_odom_stamp_).seconds();

      // Only reject an impossible pose discontinuity. Encoder standstill
      // during full braking is intentionally not a discontinuity condition;
      // the sensor odometry and IMU-derived motion remain the source data.
      if (std::hypot(delta[0], delta[1]) > max_odom_delta_m_ ||
        std::abs(delta[2]) > 3.141592653589793) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Ignoring impossible sensor-odometry jump: %.3f m, %.3f rad",
          std::hypot(delta[0], delta[1]), std::abs(delta[2]));
        previous_odom_ = odom_pose;
        previous_odom_stamp_ = stamp;
        return;
      } else {
        previous_odom_ = odom_pose;
        previous_odom_stamp_ = stamp;

        predict(delta, odom_process_covariance(*msg), dt);
        publish = true;
      }
    }
  }

  if (publish) {
    publish_pose(stamp);
    publish_odom(stamp, *msg);
  }
}

void OdometryTrustFilter::publish_pose(const rclcpp::Time & stamp)
{
  Eigen::Vector3d state;
  Eigen::Matrix3d covariance;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
      return;
    }
    state = state_;
    covariance = covariance_;
  }

  geometry_msgs::msg::PoseWithCovarianceStamped output;
  output.header.stamp = stamp;
  output.header.frame_id = odom_frame_;
  output.pose = planar_pose(state, covariance);
  pose_pub_->publish(output);
}

void OdometryTrustFilter::publish_odom(
  const rclcpp::Time & stamp, const nav_msgs::msg::Odometry & source)
{
  Eigen::Vector3d state;
  Eigen::Matrix3d covariance;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
      return;
    }
    state = state_;
    covariance = covariance_;
  }

  nav_msgs::msg::Odometry output;
  output.header.stamp = stamp;
  output.header.frame_id = odom_frame_;
  output.child_frame_id = source.child_frame_id.empty() ? "base_link" : source.child_frame_id;
  output.pose = planar_pose(state, covariance);
  output.twist = source.twist;
  output.twist.covariance[0] = std::max(output.twist.covariance[0], 1.0e-6);
  output.twist.covariance[7] = std::max(output.twist.covariance[7], 1.0e-6);
  output.twist.covariance[35] = std::max(output.twist.covariance[35], 1.0e-6);
  odom_pub_->publish(output);

  if (publish_tf_ && tf_broadcaster_) {
    geometry_msgs::msg::TransformStamped transform;
    transform.header = output.header;
    transform.child_frame_id = output.child_frame_id;
    transform.transform.translation.x = state[0];
    transform.transform.translation.y = state[1];
    transform.transform.rotation = output.pose.pose.orientation;
    tf_broadcaster_->sendTransform(transform);
  }

}

}  // namespace
}  // namespace gpu_amcl_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<gpu_amcl_cpp::OdometryTrustFilter>());
  rclcpp::shutdown();
  return 0;
}
