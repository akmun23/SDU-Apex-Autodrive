# Runtime architecture

The stack estimates motion from Unity's permitted sensors, localizes on a LiDAR map and sends steering and throttle commands through a 40 Hz bridge.

## Packages and launch

| Package | Responsibility |
|---|---|
| [sdu_apex_autodrive](../sdu_apex_autodrive/) | Bridge adapter, actuator interface and ROS launch |
| [f1tenth_localization](../f1tenth_localization/) | Sensor odometry, typed plant state, EKF and CUDA AMCL |
| [f1tenth_mpc](../f1tenth_mpc/) | Steering/throttle MPC, source plant, reference parsing and publication checks |
| [f1tenth_planning](../f1tenth_planning/) | Maps and practice/competition reference trajectories |
| [f1tenth_control](../f1tenth_control/) | LiDAR follow-the-gap controller for mapping |
| [sdu_apex_msgs](../sdu_apex_msgs/) | Typed ROS interfaces, including `DriveCommand` and `UnityPlantState` |
| [raceline_optimizer](../raceline_optimizer/) | Offline source-model raceline optimization |

[docker/competition_entrypoint.sh](../docker/competition_entrypoint.sh) starts
[competition.launch.py](../sdu_apex_autodrive/launch/competition.launch.py).
[controller.launch.py](../sdu_apex_autodrive/launch/controller.launch.py) starts the
development controller/localization path with selectable maps, trajectories and overlays.
The competition launch disables reset inputs, development packet timing and MPC diagnostics.
It always loads `mpc_competition.yaml`; only the development launch selects
the MPC profile from the map filename. The [mapping launch](mapping.md)
uses follow-the-gap driving and SLAM. The development-only command
`csv_command_replay` feeds the recorded steering and throttle from a CSV
in simulation; the competition graph excludes it.

## Runtime data flow

```mermaid
flowchart LR
    Unity[Unity simulator] -->|Permitted sensor packets| Bridge[40 Hz bridge adapter]
    Bridge -->|Encoders, IMU, command epochs and feedback| Odom[Sensor odometry]
    Odom -->|/odom| EKF[EKF]
    EKF -->|/ekf_odom| AMCL[GPU AMCL]
    Bridge -->|LiDAR| AMCL
    Map[Map server] -->|/map| AMCL
    AMCL -->|/current_map_pose| MPC[Nonlinear MPC]
    Odom -->|/odom and /odom/unity_plant_state| MPC
    Bridge -->|/odom/bridge_request_command| MPC
    Reference[Raceline CSV] --> MPC
    MPC -->|/mpc/drive_command| Actuator[Actuator interface]
    Actuator -->|/actuators/drive_command| Bridge
    Bridge -->|Steering and throttle| Unity
```

| Node | Consumes | Publishes |
|---|---|---|
| `autodrive_bridge_40hz` | Unity packets; atomic `/actuators/drive_command`; permitted steering/throttle command endpoints | Sensor topics below; `/odom/bridge_request_command`; `/odom/bridge_actuator_feedback` |
| `sensor_odometry_node` | Encoders, IMU, request commands and associated actuator feedback | `/odom`; `/odom/unity_plant_state` |
| `ekf_localization_node` | `/odom` | `/ekf_odom`; `/ekf_pose` |
| `map_server` | Selected occupancy-map YAML/image | `/map` |
| `gpu_amcl_cpp_node` | LiDAR, `/ekf_odom`, `/map`, selected raceline for startup/direction gates | `/current_map_pose` |
| `MpcControllerNode` | `/odom`, `/odom/unity_plant_state`, `/current_map_pose`, `/odom/bridge_request_command`, raceline CSV | `/mpc/drive_command`; optional development `/mpc/diagnostics` |
| `actuator_interface` | `/mpc/drive_command` | Atomic `/actuators/drive_command`; `/autodrive/roboracer_1/steering_command`; `/autodrive/roboracer_1/throttle_command` |

The actuator interface validates the atomic `DriveCommand`, including the future
steering/throttle stages of an MPC plan. The bridge selects the stage for its
request timestamp and normalizes steering by the 0.5235987756 rad limit.
The request-command topic records the selected pair. When no command is valid,
the bridge sends straight steering and zero throttle, which selects Unity's
brake branch. Normal MPC commands use normalized throttle in `[0.001, 1]`.
See [localization](#localization) and [MPC](mpc.md) for state and solver details.

## Localization

### Source-derived odometry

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
The typed state includes the estimated vehicle state, a mask of sensor corrections,
and the command history used for prediction. `plant_odometry_runtime` integrates
the model and `plant_actuation` supplies the delayed inputs.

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

### EKF and GPU AMCL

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

### MPC state consumption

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

## Topic policy

Permitted sensor inputs used by the autonomous stack are:

- `/autodrive/roboracer_1/imu`
- `/autodrive/roboracer_1/left_encoder` and `/autodrive/roboracer_1/right_encoder`
- `/autodrive/roboracer_1/lidar`
- `/autodrive/roboracer_1/steering` and `/autodrive/roboracer_1/throttle`

Team-derived state includes `/odom`, `/odom/unity_plant_state`, `/ekf_odom` and
`/current_map_pose`. The typed plant state comes from team odometry, not Unity truth.
Autonomous nodes must not subscribe to simulator ground-truth pose/odometry,
collision or lap/result topics, reset commands, or transform topics and aliases.
The bridge wrapper disables the upstream reset subscription. Competition localization
uses direct state topics with TF publication disabled.

Development recorders and supervisors can observe restricted telemetry for stopping
and offline scoring. They do not feed it back into autonomous control. Run the guard
before launching; its `--live` option also audits a running competition graph:

```bash
python3 tools/verify_runtime_topic_policy.py
python3 tools/verify_runtime_topic_policy.py --live
```

## Bridge timing

The [bridge adapter](../sdu_apex_autodrive/sdu_apex_autodrive/bridge_40hz.py)
uses a 0.025 s request interval. A ROS publication timer alone does not
establish fresh sensor data or a Unity physics timestamp.

The adapter imports the installed upstream decoder without editing its files.
It paces outgoing `Bridge` requests, associates responses by FIFO, stamps packet
messages with the associated local request time, omits camera processing and
receives commands on a dedicated listener. Local request time is an association
convention; FIFO does not establish exact command application at each physics step.
Topic checks establish the permitted-input boundary, not organizer approval of
every adapter behavior.

The competition socket uses `TCP_NODELAY` and periodically re-arms
`TCP_QUICKACK` to reduce loopback stalls. Inspect the active WebSocket with
`ss -tinm 'sport = :4567'` while Unity is connected.

## Development tools

The [trial runner](trials.md) manages the simulator, recorder and collision/lap watcher.
Scripts in [tools/analysis](../tools/analysis/) decode bags, score runs and write manifests;
[tools/sim/watch_sim_run.sh](../tools/sim/watch_sim_run.sh) stops supervised runs.
[Development](development.md) covers frozen-problem diagnostics in
[f1tenth_mpc/util](../f1tenth_mpc/util/).
The [offline optimizer](raceline-native-practice.md) verifies laps by replaying
the source model at 1 ms. It saves NPZ witnesses for replay and continued search.
The [controller](trials.md#run-a-closed-loop-trial) reads a separate raceline CSV.
