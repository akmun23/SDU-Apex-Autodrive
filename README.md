# SDU Apex Autodrive

Autonomous racing for the AutoDRIVE RoboRacer simulator: a 40 Hz nonlinear MPC,
CUDA AMCL localization and an offline raceline optimizer.

## Start here

```bash
./apex --check
./apex
```

[Workflows](docs/workflows.md#start-studio) covers setup, Studio, mapping, optimizer, Unity
trials and competition launch. [Architecture](docs/architecture.md#runtime-data-flow) explains
the runtime and topic boundaries. [Development](docs/development.md#build-and-test) covers
builds, tests and benchmark replay.

## Where to make changes

| I want to change… | Start in |
| --- | --- |
| MPC limits, weights or solver | [f1tenth_mpc/config](f1tenth_mpc/config/), [f1tenth_mpc](f1tenth_mpc/) |
| Odometry or LiDAR localization | [f1tenth_localization](f1tenth_localization/) |
| Track maps, reference CSVs or map preparation | [f1tenth_planning](f1tenth_planning/) |
| Mapping controller or simulator bridge | [f1tenth_control](f1tenth_control/), [sdu_apex_autodrive](sdu_apex_autodrive/) |
| ROS message contracts | [sdu_apex_msgs/msg](sdu_apex_msgs/msg/) |
| Search, resume or export a raceline | [raceline_optimizer](raceline_optimizer/) |
| Run a Unity trial or record a map | [simulation](simulation/) |
| Build, deploy or record the competition runtime | [docker](docker/) |
| Analyze a recorded run | [analysis/trials](analysis/trials/) |
| Studio pages or API | [apex_studio](apex_studio/) |
| End-to-end CLI checks | [tests/workflows](tests/workflows/) |
| Vendor model reference and provenance | [reference](reference/) |

Verified optimizer NPZs and controller raceline CSVs serve different purposes.
[Historical lap-time data](docs/data/lap_times.csv) are kept separately from the
instructions and tests.
