#ifndef MPC_STATE_SYNCHRONIZER_HPP
#define MPC_STATE_SYNCHRONIZER_HPP

#include <cstddef>
#include <cstdint>
#include <deque>

namespace f1tenth_mpc {

struct MpcOdomSample {
    int64_t stamp_ns{};
    double x{};
    double y{};
    double yaw{};
    double u{};
    double v{};
    double yaw_rate{};
};

struct MpcMapPoseAnchor {
    int64_t stamp_ns{};
    double x{};
    double y{};
    double yaw{};
};

struct MpcSynchronizedState {
    int64_t source_stamp_ns{};
    double map_x{};
    double map_y{};
    double map_yaw{};
    double u{};
    double v{};
    double yaw_rate{};
    double source_age_s{};
};

enum class MpcSyncStatus {
    kOk,
    kMissingOdom,
    kMissingMapPose,
    kInvalidInput,
    kNoOdomBracket,
    kMapPoseFutureOfOdom,
    kPoseOdomSkewExceeded,
    kStateTooOld,
    kCommandTimeBeforeState,
};

enum class MpcFreshnessDecision {
    kReady,
    kWaitForFreshState,
    kFault,
};

/* A brief transport backlog should not permanently latch the controller.
 * Stale samples remain unusable; this guard only allows time for a newer
 * sample to arrive while the node continues the validated command plan. */
class MpcStateFreshnessGuard {
public:
    explicit MpcStateFreshnessGuard(double stale_fault_grace_s = 0.5);

    MpcFreshnessDecision observe(MpcSyncStatus status, int64_t steady_now_ns);
    double stale_duration_s(int64_t steady_now_ns) const;
    void reset();

private:
    double stale_fault_grace_s_{};
    int64_t stale_since_steady_ns_{};
};

struct MpcSyncConfig {
    double max_pose_odom_skew_s{0.120};
    double max_state_age_s{0.120};
    std::size_t odom_buffer_capacity{64};
};

class MpcStateSynchronizer {
public:
    explicit MpcStateSynchronizer(const MpcSyncConfig &config = {});

    MpcSyncStatus push_odometry(const MpcOdomSample &sample);
    MpcSyncStatus set_map_pose(const MpcMapPoseAnchor &anchor);
    MpcSyncStatus synchronize(int64_t command_time_ns,
                              MpcSynchronizedState *state) const;
    // Apply the map/odom transform at an explicitly bracketed odometry epoch.
    MpcSyncStatus state_at_odometry_epoch(int64_t stamp_ns,
                                         MpcSynchronizedState *state) const;
    void reset();
    static const char *status_name(MpcSyncStatus status);

private:
    MpcSyncConfig config_;
    std::deque<MpcOdomSample> odometry_;
    MpcMapPoseAnchor map_pose_{};
    bool map_pose_valid_{false};
};

}  // namespace f1tenth_mpc

#endif
