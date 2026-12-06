# SDU Apex Autodrive

Autonomous racing stack for the AutoDRIVE RoboRacer simulator. A nonlinear MPC
runs at 40 Hz, a GPU particle filter localizes the car from LiDAR, and an
offline optimizer generates minimum-time racelines using the source vehicle model.

![Practice and competition racelines with reference speed](docs/images/tracks.png)

## Start here

| Task | Entry point |
| --- | --- |
| Do everything from one desktop application: trials and their bags, optimizer, racelines and maps, controller parameters, repository, docs and tests | `./apex`. [Apex Studio](docs/studio.md) |
| Preview a map, optimize a raceline, or replay a bag | `./raceline-studio` on Ubuntu. [Setup and Studio workflow](docs/raceline-studio.md) |
| Run a Practice or Competition trial | `tools/sim/run_trial.sh practice RUN_ID`. [Simulator setup, options and results](docs/trials.md) |
| Build and run the competition stack | `tools/build_competition.sh`, then `tools/run_competition.sh`. [Competition runtime](docs/trials.md#competition-image) |
| Optimize from the terminal | `tools/raceline/run_raceline_campaign.sh MAP.yaml`. [Optimizer setup](docs/raceline-optimization.md#python-setup) |
| Tune the competition MPC in the graphical simulator | `tools/tuner/run_competition_tuner.sh`. [Tuner workflow](docs/gui-testing.md#launch-and-tune) |

Raceline Studio runs the offline optimizer and reads local recordings. Use the trial
runner for Unity execution and recording. The runtime and trial runner need
Docker with NVIDIA GPU support. The default x86-64 MPC build requires
x86-64-v3.

## Recorded Unity trials

| Track | Lap length | Reference lap | Mean scored lap | Best scored lap | Runs finished |
|---|---:|---:|---:|---:|---:|
| Practice | 26.6 m | 4.800 s | 4.856 s | 4.828 s | 4 of 5 |
| Competition | 42.8 m | 6.925 s | 7.020 s | 6.949 s | 5 of 8 |

Reference laps come from the offline optimizer. The recorded averages include
completed laps in runs that stopped early. See the [trial results and figures](docs/trials.md#measured-driving-results)
and [lap-time data](docs/data/lap_times.csv).

## Repository layout

| Path | Contents |
| --- | --- |
| [f1tenth_mpc](f1tenth_mpc/) | Real-time controller and solver benchmarks |
| [f1tenth_localization](f1tenth_localization/) | Odometry, EKF and CUDA AMCL |
| [f1tenth_control](f1tenth_control/), [f1tenth_planning](f1tenth_planning/) | Mapping controller, track maps and reference racelines |
| [sdu_apex_autodrive](sdu_apex_autodrive/), [sdu_apex_msgs](sdu_apex_msgs/) | Simulator bridge, launch files and ROS messages |
| [raceline_optimizer](raceline_optimizer/) | Offline trajectory search and source-model verification |
| [apex_studio](apex_studio/) | Apex Studio: server, application window and web front end |
| [tools/studio](tools/studio/) | Raceline Studio and its desktop tests |
| [tools/raceline](tools/raceline/) | Optimizer campaign and Unity validation tools |
| [tools/sim](tools/sim/), [tools/analysis](tools/analysis/), [tools/tuner](tools/tuner/) | Simulator trials, diagnostics and tuning |
| [docs](docs/) | Workflows, design notes, trial figures and data |
| [third_party](third_party/) | AutoDRIVE Unity sources used as the model reference |

## Technical guides

- [Architecture, localization and runtime topic policy](docs/architecture.md)
- [MPC design](docs/mpc.md)
- [Mapping a track](docs/mapping.md) and [raceline optimization](docs/raceline-optimization.md)
- [Development, benchmarks and tests](docs/development.md)
- [Graphical Unity tests, tuning and latency](docs/gui-testing.md)
