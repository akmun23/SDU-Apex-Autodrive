# Runtime architecture

Unity supplies permitted sensor packets. The stack estimates motion, localizes
on a LiDAR map, and publishes steering and throttle through a 40 Hz bridge.

## Packages and launch

| Owner | Start reading here |
| --- | --- |
| Simulator bridge and actuator | [sdu_apex_autodrive/launch](../sdu_apex_autodrive/launch/) |
| Shared ROS wire types | [sdu_apex_msgs/msg](../sdu_apex_msgs/msg/) |
| Motion estimation and LiDAR localization | [f1tenth_localization](../f1tenth_localization/) |
| Controller and sample-exact plant | [f1tenth_mpc](../f1tenth_mpc/) |
| Track maps, racelines and offline map preparation | [f1tenth_planning](../f1tenth_planning/) |
| LiDAR gap follower for mapping | [f1tenth_control](../f1tenth_control/) |
| Offline raceline optimizer and independent replay | [raceline_optimizer](../raceline_optimizer/) |

The ROS interface package generates `DriveCommand` and `UnityPlantState` for
C++ and Python consumers. The bridge depends on the controller and localizer
at runtime; those depend only on the small interface package for type generation.
Keeping it separate avoids pulling bridge launch dependencies into those builds or
changing message identities in bags.

Competition starts at
[docker/competition_entrypoint.sh](../docker/competition_entrypoint.sh) and
[competition.launch.py](../sdu_apex_autodrive/launch/competition.launch.py).
The development [controller.launch.py](../sdu_apex_autodrive/launch/controller.launch.py)
allows custom parameters, diagnostic logging and trial inputs. The competition
launch forces its MPC profile and disables development timing and diagnostics.
See [workflows](workflows.md) for running either.

## Runtime data flow

```mermaid
flowchart LR
    Unity -->|Sensor packets| Bridge
    Bridge -->|Encoders, IMU, command epochs and feedback| Odometry
    Odometry --> Trust["Odometry trust filter"] --> AMCL
    Bridge -->|LiDAR| AMCL
    Map --> AMCL
    Odometry -->|Odometry and plant state| MPC
    AMCL -->|Map pose| MPC
    Bridge -->|Request epochs| MPC
    Raceline -->|CSV| MPC
    MPC -->|Atomic DriveCommand| Actuator --> Bridge --> Unity
```

### Localization

Sensor odometry propagates the source-derived plant state from IMU, encoders
and request/feedback epochs. It publishes raw `/odom` and
`/odom/unity_plant_state`. The [odometry trust filter](../f1tenth_localization/src/odometry_trust_filter_node.cpp)
re-expresses that motion in a local origin, propagates uncertainty and rejects
out-of-order stamps and impossible jumps. It does not fuse a second measurement
into the pose. CUDA AMCL uses the conditioned stream, still named `/ekf_odom`
for ROS/bag compatibility, with LiDAR and the map to publish `/current_map_pose`.
MPC synchronizes map pose with the **raw** odometry and plant snapshots, not the
conditioned body state. See [config](../f1tenth_localization/config/) for settings.

### Problem formulation

The nonlinear optimizer tracks the raceline and predicts vehicle motion.
Full-plant rollout and footprint constraints check a proposed plan before
publication; command history and request epochs keep prediction aligned.
The actuator interface validates the atomic plan. The bridge selects the stage
for the current request; when no stage is valid, straight steering and zero
throttle select the simulator's brake branch. Ordinary MPC throttle has a positive
lower bound. To change tuning use the [MPC profiles](../f1tenth_mpc/config/),
not the embedded source-plant constants. Curvature can increase the penalties
for overspeed, lateral error and heading error; set the corresponding gain to zero
to keep its weight uniform.

### Derivative cost and convergence

The local QP uses analytic plant derivatives and can use a reduced force
substep schedule for them. The exact rollout still decides acceptance. The
default horizon is 30 × 25 ms and the shipped cycle budget is 22 ms; this is a
limit, not a timing guarantee. See [frozen MPC benchmarks](development.md#frozen-mpc-benchmarks)
to compare variants.

## Topic policy

The autonomous graph may use Unity IMU, wheel encoders, LiDAR and steering/throttle
feedback. Ground truth, collision/lap counters, resets and restricted transforms
must not feed autonomy. Development recorders and supervisors can observe them
for offline analysis or stopping, not control. The typed plant state is generated
from team odometry, not ground truth.

```bash
python3 tools/verify_runtime_topic_policy.py
python3 tools/verify_runtime_topic_policy.py --live
```

## Bridge timing

The [bridge adapter](../sdu_apex_autodrive/sdu_apex_autodrive/bridge_40hz.py)
paces outgoing requests and associates incoming packets by FIFO. The associated
local request time is not an authoritative Unity physics timestamp. A regular ROS
publication timer does not imply fresh packets. Use [the transport tools](../simulation/transport/)
or [state-error replay](development.md#state-error-replay) to investigate lag.
