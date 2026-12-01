# Localization and state estimation

Localization estimates body motion from sensors, filters the odometry with an EKF and corrects the map pose with a CUDA particle filter.

## Source-derived odometry

[`sensor_odometry_node`](../f1tenth_localization/src/sensor_odometry_node.cpp)
assembles encoder/IMU packets with bridge request commands and associated
steering/throttle feedback. A complete epoch releases the join. Intervening
request commands without a complete observation advance the model alone.
`OdometryPipeline` rounds the bridge request epochs onto one 1 ms grid.
The plant and observer use that interval for propagation and integration.
The plant samples wheel speed before each physics step. The observer uses
the resulting wheel-angle integral to correct wheel motion.
Changed, finite IMU and encoder payloads correct and reseed the plant.
Identical payloads and missing components use model prediction. These
epochs and intervals of 38 ticks or more clear adjacent gyro history.
The node publishes body motion on `/odom` and the
typed `sdu_apex_msgs/UnityPlantState` on `/odom/unity_plant_state`.
The latter includes the observer's internal vehicle state and delayed commands.
Both outputs are estimates derived from sensors and the vehicle model.
The model propagation lives in `plant_odometry_runtime`; `plant_actuation`
handles the delayed actuator inputs.

[sensor_odometry.yaml](../f1tenth_localization/config/sensor_odometry.yaml)
defines the sensor topics and geometry. The wheel radius is 0.059 m with
1,920 encoder ticks per revolution; the LiDAR is 0.2733 m ahead of the rear axle.
The competition launch disables TF publication; mapping supplies its own
`odom → base_link → lidar` tree.

`odometry_replay` runs recorded packets through the same pipeline and compares
body velocity with Unity odometry offline.
[export_odometry_replay.py](../f1tenth_localization/util/export_odometry_replay.py)
extracts input from a full-profile bag. The reported replay reproduces the
logged estimate to `1e-13 m/s`. Configuration values are checked in.

Across the reported 16 recorded runs, normal-driving forward-speed RMS error
is 0.007–0.03 m/s.
Impulsive wall contact produces errors of 0.1–1.2 m/s: the IMU's final-sample
acceleration sees the impulse but cannot integrate it. Encoder innovation has
correlation `r = 0.02` with the 25 ms speed-prediction error over 11,851
pre-collision packets. Encoder-derived speed `r*omega / (1 + kappa_model)` has
RMS error 0.22–0.56 m/s, versus 0.014–0.075 m/s for the observer on that comparison.
The observer therefore does not apply that slip-based wheel-speed correction.
Planning grip reserve must absorb disturbances that the sensors cannot observe.

## EKF and GPU AMCL

`ekf_localization_node` propagates each `/odom` sample in the local odometry
frame and publishes `/ekf_odom` and `/ekf_pose`. Its
[configuration](../f1tenth_localization/config/ekf.yaml) supplies process-noise
densities. Raw covariance sets the initial uncertainty and its floor; the filter
does not add it again on every callback. The XY time density is `0.0003 m²/s`, fitted
from a 2 m/s recording (`2.95e-4 m²/s`, 99.7% chronological-holdout ellipse coverage).
Odometry jumps above 3 m are rejected as an epoch change or teleport.

`gpu_amcl_cpp_node` combines `/ekf_odom`, LiDAR and the occupancy map and publishes
`/current_map_pose`. CUDA kernels perform particle-filter work. The
[base parameters](../f1tenth_localization/config/gpu_amcl_cpp_params.yaml) cap
KLD sampling at 5,000 particles and use 270 beams for normal updates. The
base configuration subtracts 17.5 ms from the scan packet stamp to estimate
its acquisition epoch.
The [IROS overlay](../f1tenth_localization/config/amcl_iros.yaml) supplies track-specific settings.

AMCL propagates accepted map poses with odometry between scan corrections.
At startup, AMCL checks scan support, saved map-start priors and raceline
heading. In local tracking, the scan cluster supplies a track-normal
correction and an attenuated tangent correction. When the suppressed tangent
translation exceeds four likelihood-field hit sigmas, AMCL compares the same
range endpoints at the attenuated and full-correction poses. It uses the full
tangent correction when that pose puts a strict majority of endpoints within
one sigma and the attenuated pose puts fewer than half within two sigmas. A majority
of sampled beams must provide valid returns. The association, correction
limit, raceline and pose-jump checks still apply. Source-time odometry
supplies heading. Competition nodes use the permitted sensor and odometry
topics.
`BUILD_GPU_AMCL=OFF` omits the CUDA node while retaining odometry, EKF and replay;
see [development](development.md).

## MPC state consumption

`MpcStateSynchronizer` combines raw `/odom`, `/odom/unity_plant_state` and
`/current_map_pose` at compatible stamps. The raw odometry and plant snapshot share the source epoch. The MPC consumes the EKF indirectly
through AMCL, not as a replacement for the raw body-motion/plant state.
Bridge request epochs and command history support prediction to the command
epoch. [MPC](mpc.md) describes command execution during state gaps.

`MpcStateSynchronizer` transports the AMCL map pose to the raw odometry epoch.
The default `map_pose_gain = 1.0` takes the pose at full weight because AMCL
already propagates its scan corrections with odometry. With a fractional gain,
displacements above `map_pose_reset_distance_m = 0.3` replace the anchor in full.
A longitudinal map pose error changes both path progress and heading through
a bend. The [state-error replay](development.md#state-error-replay) scores
that coupling against offline Unity ground truth.
