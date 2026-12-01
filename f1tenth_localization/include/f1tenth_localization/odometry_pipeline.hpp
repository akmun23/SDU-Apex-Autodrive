#pragma once

#include "f1tenth_localization/odometry_observer.hpp"
#include "f1tenth_localization/plant_odometry_runtime.hpp"
#include "f1tenth_localization/sensor_packet_assembler.hpp"

namespace f1tenth_localization
{

struct OdometryPipelineStep
{
  MotionFreshness freshness{MotionFreshness::Invalid};
  OdometryEstimate estimate;
  // Source-plant prediction before the observer correction.
  PredictedPlantState raw_plant;
  double plant_advance_us{0.0};
  double observer_update_us{0.0};
  double plant_correction_us{0.0};
};

// Each request advances elapsed 1 ms Unity ticks and consumes its command epoch.
// Only a changed finite motion payload corrects and reseeds the plant.
class OdometryPipeline final
{
public:
  explicit OdometryPipeline(const OdometryObserverConfig & config);

  OdometryPipelineStep step(
    const SensorPacket & packet,
    double steering_command_norm, double throttle_command_norm,
    double steering_feedback_rad, double throttle_feedback_norm);

  // Plant state after correction, as the next packet will consume it.
  const PredictedPlantState & plant() const noexcept {return plant_;}
  const SourceDerivedOdomRuntime & runtime() const noexcept {return runtime_;}

private:
  OdometryObserver observer_;
  SourceDerivedOdomRuntime runtime_;
  PredictedPlantState plant_{};
  SensorPacket accepted_packet_{};
  bool have_accepted_packet_{false};
  int64_t origin_ns_{0};
  int64_t elapsed_ticks_{0};
};

}  // namespace f1tenth_localization
