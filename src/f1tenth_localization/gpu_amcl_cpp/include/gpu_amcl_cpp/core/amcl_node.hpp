#pragma once

#include "gpu_amcl_cpp/core/particle_filter.hpp"
#include "gpu_amcl_cpp/helpers/map_utils.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <mutex>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <Eigen/Core>

namespace gpu_amcl_cpp {

/** GPU particle-filter localization from scans and odometry.
 * Publishes the odometry-propagated map pose from the map->odom correction of
 * the scan estimate. Odometry does not consume AMCL output. */
class AmclNode : public rclcpp::Node {
public:
    explicit AmclNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

private:
    // ── Callbacks ──────────────────────────────────────────────────
    void scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg);
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg);
    void map_callback(const nav_msgs::msg::OccupancyGrid::SharedPtr msg);
    void publish_current_map_pose(const rclcpp::Time& stamp,
                                  double odom_x,
                                  double odom_y,
                                  double odom_theta);
    void retry_pending_scans();

    // ── Helpers ────────────────────────────────────────────────────
    void declare_all_parameters();
    void load_parameters();
    void update_map_odom(const PoseEstimate& est, const rclcpp::Time& stamp);
    std::vector<ParticleFilter::TrackHeadingPoint> load_global_heading_points() const;
    double raceline_heading_near_pose(
        double x,
        double y,
        double fallback_yaw,
        const std::vector<ParticleFilter::TrackHeadingPoint>& heading_points) const;
    bool should_publish_pose_estimate(const PoseEstimate& est);
    void reset_pose_jump_gate();
    void push_odom_sample(const rclcpp::Time& stamp,
                          double x,
                          double y,
                          double theta);
    bool interpolate_odom_pose(const rclcpp::Time& stamp,
                               double& x,
                               double& y,
                               double& theta) const;
    double raceline_distance_to_pose(double x, double y) const;
    double raceline_heading_error_to_pose(double x, double y, double theta) const;

    // ── ROS I/O ────────────────────────────────────────────────────
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;

    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr current_map_pose_pub_;  // /current_map_pose
    rclcpp::TimerBase::SharedPtr scan_retry_timer_;
    
    // ── Core ───────────────────────────────────────────────────────
    ParticleFilter pf_;
    MapProcessor   map_;

    bool   odom_received_ = false;
    double prev_x_ = 0;
    double prev_y_ = 0;
    double prev_theta_ = 0;
    double update_min_d_ = 0.001;
    double update_min_a_ = 0.001;
    SensorModel::Config scan_model_;

    double slip_angular_threshold_ = 1.0;  // rad/s
    double slip_noise_multiplier_ = 2.0;
    rclcpp::Time last_scan_time_;

    // Prediction baseline (reset on reinit)
    bool prediction_baseline_ready_ = false;
    bool global_pose_published_ = false;
    bool global_localization_locked_ = false;
    bool local_odom_reference_ready_ = false;
    bool initial_scan_update_pending_ = true;
    bool localization_start_time_set_ = false;
    bool startup_scan_refinement_attempted_ = false;
    double pred_last_x_ = 0;
    double pred_last_y_ = 0;
    double pred_last_theta_ = 0;
    double local_odom_reference_x_ = 0.0;
    double local_odom_reference_y_ = 0.0;
    double local_odom_reference_theta_ = 0.0;
    PoseEstimate local_pose_reference_;
    double force_max_particles_initial_sec_ = 0.0;
    rclcpp::Time localization_start_time_;
    rclcpp::Time last_processed_scan_stamp_;
    sensor_msgs::msg::LaserScan::ConstSharedPtr last_distinct_scan_;
    rclcpp::Time last_current_map_pose_stamp_;
    bool map_odom_valid_ = false;
    Eigen::Vector3d map_odom_pose_{0.0, 0.0, 0.0};
    uint64_t consecutive_rejected_scans_ = 0;
    bool recovery_injection_configured_ = false;
    int local_tracking_recovery_after_rejected_scans_ = 3;
    int local_tracking_recovery_confirm_scans_ = 3;
    double local_tracking_recovery_min_cluster_weight_ = 0.80;
    double local_tracking_recovery_stability_distance_m_ = 0.35;
    double local_tracking_recovery_stability_yaw_rad_ = 0.25;
    bool have_recovery_candidate_ = false;
    int recovery_candidate_scans_ = 0;
    PoseEstimate recovery_candidate_pose_;
    // Last local scan innovation, exported only through diagnostics. The
    // controller still receives the normal map pose; these values make an
    // offline gain/observability test reproducible.
    double global_pose_covariance_xy_max_ = 0.25;
    double global_pose_covariance_yaw_max_ = 0.12;
    double global_pose_max_track_distance_m_ = 0.45;
    double global_pose_max_track_heading_error_rad_ = 0.45;
    double local_tracking_max_raceline_distance_m_ = 0.65;
    double local_tracking_max_raceline_heading_error_rad_ = 1.20;
    bool global_start_anchor_enabled_ = true;
    double global_start_anchor_radius_m_ = 0.90;
    double global_start_anchor_x_m_ = std::numeric_limits<double>::quiet_NaN();
    double global_start_anchor_y_m_ = std::numeric_limits<double>::quiet_NaN();
    double global_start_anchor_yaw_rad_ = std::numeric_limits<double>::quiet_NaN();
    double global_start_anchor_heading_tolerance_rad_ = 0.80;
    int global_lock_confirm_scans_ = 5;
    double global_lock_stability_distance_m_ = 0.35;
    double global_lock_stability_yaw_rad_ = 0.25;
    double global_lock_min_cluster_weight_ = 0.50;
    double global_lock_min_travel_m_ = 0.75;
    bool global_lock_use_odom_heading_ = true;
    bool global_lock_use_anchor_position_ = false;
    int global_lock_candidate_scans_ = 0;
    PoseEstimate global_lock_candidate_pose_;
    bool global_start_odom_ready_ = false;
    double global_start_odom_x_ = 0.0;
    double global_start_odom_y_ = 0.0;
    double global_start_odom_theta_ = 0.0;
    std::vector<ParticleFilter::TrackHeadingPoint> global_heading_points_;

    // A likelihood-field match can select a visually similar section of the
    // circuit. Once globally locked, reject scan corrections that are
    // implausibly large relative to the accepted pose plus this scan's odom
    // delta, then restart the local cloud around the odometry prediction.
    double local_cluster_association_max_distance_m_ = 0.80;
    double local_cluster_min_weight_ = 0.75;
    // Configure translation and yaw gains independently: wall orientation
    // can constrain yaw while along-corridor translation is ambiguous.
    // Attenuate only the raceline-tangent component of a local scan
    // innovation. This is not a lifetime correction cap: the component is
    // still applied on every accepted scan and can remain nonzero so AMCL
    // continues removing odometry scale drift.
    double local_scan_correction_along_track_gain_ = 1.0;
    // Fast-motion tangent gain is independent: a valid cluster can still
    // have poor tangent observability.
    double local_scan_correction_fast_speed_threshold_mps_ = 3.0;
    double local_scan_correction_fast_along_track_gain_ = 0.25;
    // Reinitialize the local particle cloud around an accepted tracking update.
    bool local_tracking_reinitialize_cloud_ = true;
    double local_tracking_cloud_covariance_xy_ = 0.01;
    double local_tracking_cloud_covariance_yaw_ = 0.01;

    struct OdomSample {
        rclcpp::Time stamp;
        double x;
        double y;
        double theta;
    };

    std::deque<OdomSample> odom_history_;
    double odom_history_duration_s_ = 0.2;
    std::int64_t scan_acquisition_delay_ns_ = 0;
    double odom_reset_distance_m_ = 2.0;
    double odom_reset_yaw_rad_ = 1.5;
    // During startup/first lap AMCL may apply a larger scan-supported
    // correction to finish global alignment. After the configured travel
    // distance, every local correction is limited to a small per-scan step;
    // repeated accepted scans can still remove the full accumulated drift.
    double local_large_correction_phase_distance_m_ = 51.7;
    double local_post_phase_correction_max_distance_m_ = 0.20;
    double accumulated_odom_travel_m_ = 0.0;

    // A scan can be delivered before the odometry sample carrying the same
    // source-time interval. Keep it briefly and retry once newer odometry is
    // available; never process it against the previous sample.
    std::deque<sensor_msgs::msg::LaserScan::SharedPtr> pending_scans_;
    std::mutex pending_scan_mutex_;
    std::atomic<size_t> pending_scan_drop_count_{0};

    // Pose-jump guard: prevents one-frame false global relocalization from
    // teleporting the controller.
    bool pose_jump_gate_enabled_ = true;
    double pose_jump_max_distance_m_ = 1.0;
    double pose_jump_max_yaw_rad_ = 1.2;
    double pose_jump_confirm_distance_m_ = 0.75;
    double pose_jump_confirm_yaw_rad_ = 0.6;
    int pose_jump_confirm_scans_ = 5;
    bool have_last_published_pose_ = false;
    PoseEstimate last_published_pose_;
    bool have_pending_jump_pose_ = false;
    PoseEstimate pending_jump_pose_;
    int pending_jump_pose_count_ = 0;

    std::mutex pf_mutex_;                       // Protects pf_ during GPU ops
    // Protects the accepted map->odom correction and the propagated pose
    // cache. Odom publication must not wait behind a multi-second scan/PF
    // update, otherwise a stale LiDAR burst starves the controller pose.
    std::mutex map_pose_mutex_;
    std::atomic<bool> processing_scan_{false};  // Drop scans during processing

    PoseEstimate cached_estimate_;
    std::mutex   estimate_mutex_;

    std::string base_frame_;
    std::string odom_frame_;
    std::string global_frame_;
    std::string scan_topic_;
    std::string odom_topic_;

    rclcpp::CallbackGroup::SharedPtr scan_cb_group_;
    rclcpp::CallbackGroup::SharedPtr odom_cb_group_;
};

}  // namespace gpu_amcl_cpp
