#ifndef MPC_CONTROL_TIME_PREDICTOR_HPP
#define MPC_CONTROL_TIME_PREDICTOR_HPP

#include "mpc_reference.h"
#include "mpc_state_synchronizer.hpp"
#include "vehicle_model.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace f1tenth_mpc {

constexpr std::size_t kMpcCommandHistoryCapacity = 16;


// A sensor-corrected observation newer than the seed's source continues the
// seed. The cycle shifts the plan by the elapsed command stages and starts a
// new seed once the gap leaves the horizon.
inline bool mpc_observation_uses_warm_start(
    bool corrected, int64_t source_ns, int64_t seed_ns)
{
    return corrected && seed_ns > 0 && source_ns > seed_ns;
}

struct MpcCommandHistoryEntry {
    int64_t stamp_ns{};
    double steering_command_rad{};
    double throttle_normalized{};
    bool throttle_valid{};
    // Start of the host request payload, carried across overflow.
    // This is not a Unity FixedUpdate application timestamp.
    int64_t unchanged_since_ns{};
};

/* Fixed-capacity causal command history. Persistent runtime entries come from
 * exact /odom/bridge_request_command payloads, never publication receipts.
 * A prediction copy includes the issued schedule through the target epoch.
 * Entries must be ordered by request stamp; overflow replaces the oldest. */
class MpcCommandHistory {
public:
    bool push(const MpcCommandHistoryEntry &entry);
    void clear();
    std::size_t size() const;
    bool at(std::size_t chronological_index,
            MpcCommandHistoryEntry *entry) const;
    bool latest_at_or_before(int64_t stamp_ns,
                             MpcCommandHistoryEntry *entry) const;
    bool next_after(int64_t stamp_ns, int64_t target_stamp_ns,
                    MpcCommandHistoryEntry *entry) const;

private:
    std::array<MpcCommandHistoryEntry, kMpcCommandHistoryCapacity> entries_{};
    std::size_t oldest_index_{};
    std::size_t size_{};
};

enum class MpcControlTimeMode {
    kAcceptedModelCommandHistory,
};

enum class MpcControlTimeStatus {
    kOk,
    kInvalidInput,
    kTargetBeforeSource,
    kStateTooOld,
    kProjectionFailed,
    kInvalidModelStep,
};

struct MpcControlTimePredictorConfig {
    /* Maximum age of the synchronized sensor state at the control snapshot. */
    double maximum_state_age_s{0.120};
    /* The command-publication lead is a model prediction, not sensor age.
     * Bound it separately so solver latency does not consume the sensor-age
     * budget a second time. */
    double maximum_prediction_lead_s{0.500};
    double model_integration_step_s{0.025};
    /* Optional measured delay after the command-history event. Runtime uses
     * confirmed host Bridge-request epochs, with zero extra delay. A nonzero
     * value requires independent evidence of request-to-application lag. */
    double command_actuation_delay_s{0.0};
};

struct MpcControlTimePrediction {
    MpcSynchronizedState state{};
    MpcPathProjection_t projection{};
    MpcModelState_t plant_state{};
    bool plant_state_valid{};
    MpcModelState_t plant_handoff_state{};
    bool plant_handoff_state_valid{};
    int64_t plant_handoff_stamp_ns{};
    double plant_handoff_progress_m{};
    double progress_m{};
    double age_s{};
    int64_t plant_source_stamp_ns{};
    bool sensor_state_fused{};
    double plant_to_sensor_s{};
    std::size_t command_changes_used{};
    std::array<int64_t, kMpcCommandHistoryCapacity + 1>
        command_event_stamps_ns{};
    std::size_t command_event_stamp_count{};
};

MpcControlTimeStatus predict_to_control_time(
    MpcControlTimeMode mode,
    const MpcSynchronizedState &source_state,
    int64_t target_stamp_ns,
    const MpcCommandHistory &command_history,
    const MpcTrajectorySample_t *trajectory,
    std::size_t trajectory_count,
    double lap_length_m,
    std::size_t previous_segment,
    const MpcPathProjection_t *known_source_projection,
    const MpcModelState_t *source_plant_state,
    int64_t source_plant_stamp_ns,
    double source_plant_progress_m,
    const MpcControlTimePredictorConfig &config,
    MpcControlTimePrediction *prediction);

const char *control_time_status_name(MpcControlTimeStatus status);

}  // namespace f1tenth_mpc

#endif
