# SDU Apex Autodrive

Autonomous racing stack for the AutoDRIVE RoboRacer simulator. A nonlinear MPC
runs at 40 Hz, a GPU particle filter localizes the car from LiDAR, and an
offline optimizer searches for faster laps and verifies them against the source vehicle model.

![Practice and competition racelines with reference speed](docs/images/tracks.png)

## Start here

| Task | Entry point |
| --- | --- |
| Run trials, [search for faster laps from a map or witness](docs/studio.md#optimizer), inspect bags and racelines, edit parameters and run tests | `./apex`. [Apex Studio](docs/studio.md) |
| Run a Practice or Competition trial | `simulation/trials/run_closed_loop_trial.sh practice RUN_ID`. [Simulator setup and results](docs/trials.md) |
| Build and run the competition stack | `docker/competition/build_runtime_image.sh`, then `docker/competition/launch_competition_controller.sh`. [Competition runtime](docs/trials.md#competition-image) |
| Map a new track | `simulation/mapping/run_unity_mapping.sh icra`, then `f1tenth_planning/map_tools/clean_ros_occupancy_map.py`. [Mapping a track](docs/mapping.md) |
| Optimize from the terminal | [Set up Python](docs/raceline-native-practice.md#python-setup) and [run the optimizer](docs/raceline-native-practice.md#from-the-command-line) |
| Tune the competition MPC in the graphical simulator | `simulation/tuning/launch_competition_mpc_tuner.sh`. [Tuner workflow](docs/trials.md#graphical-unity) |

The optimizer saves NPZ witnesses for replay. Unity trials use separate controller
CSV references. The runtime and trial runner need
Docker with NVIDIA GPU support. The default x86-64 MPC build requires
x86-64-v3.

## Recorded Unity trials

| Track | Lap length | Reference lap | Mean scored lap | Best scored lap | Runs finished |
|---|---:|---:|---:|---:|---:|
| Practice | 26.6 m | 4.800 s | 4.856 s | 4.828 s | 4 of 5 |
| Competition | 42.8 m | 6.925 s | 7.020 s | 6.949 s | 5 of 8 |

Reference laps correspond to the [controller racelines](docs/trials.md#run-a-closed-loop-trial). The recorded averages include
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
| [docker](docker/) | Container entrypoints and host competition commands |
| [simulation](simulation/) | Unity trials, mapping runs, tuning and transport checks |
| [f1tenth_planning/map_tools](f1tenth_planning/map_tools/) | Clean maps, rebuild them from ROS bags and generate geometric racelines |
| [analysis/trials](analysis/trials/) | Read trial bags, compare recorded state and export performance reports |
| [tests/workflows](tests/workflows/) | Test the command-line workflows spanning multiple components |
| [tools](tools/) | Shared runtime topic-policy check |
| [docs](docs/) | Workflows, design notes, trial figures and data |
| [third_party](third_party/) | AutoDRIVE Unity sources used as the model reference |

## Technical guides

- [Architecture, localization and runtime topic policy](docs/architecture.md)
- [MPC design](docs/mpc.md)
- [Mapping a track](docs/mapping.md) and [raceline optimization](docs/raceline-native-practice.md)
- [Development, benchmarks and tests](docs/development.md)
