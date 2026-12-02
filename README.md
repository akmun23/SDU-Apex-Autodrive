# SDU Apex competition runtime

AutoDRIVE RoboRacer controller for the sim racing league: sensor odometry, CUDA AMCL
and a source-plant MPC, started by one fixed launch in a Docker image that extends the official
AutoDRIVE devkit container. Nothing else is in this folder.

```
Dockerfile, docker/entrypoint.sh   image on the official devkit container; the entrypoint is /home/autodrive_devkit.sh
build.sh, run.sh, docker_env.sh    build the image (after the rules check); start it; select the rootless Docker socket
check_rules.py                     static guard for the runtime input policy (run by build.sh; --live audits a running graph)
local/                             not part of the image: recorder, Foxglove conversion, readiness smoke test (run by build.sh)
src/                               ROS 2 packages: sdu_apex_msgs, sdu_apex_autodrive (bridge, actuator interface, launch),
                                   f1tenth_localization (odometry, GPU AMCL), f1tenth_mpc, f1tenth_planning (maps, racelines)
```

## Build and run

```bash
./build.sh                       # needs an NVIDIA GPU runtime; builds the MPC for this CPU (build on the machine that runs it)
./run.sh                         # SDU_APEX_TRACK=competition (default) or practice
```

Start the simulator as the organizers do (`-batchmode`, IP 127.0.0.1, port 4567); the bridge in the image
accepts its connection. The launch waits for fresh IMU/odometry samples before starting AMCL, and for valid
map poses before starting the MPC; a failed gate shuts it down. `run.sh` pins the MPC to CPUs
0,2,4,6,8,10 and the other ROS processes to 9 and 11 on the 6 P-core / 4 E-core host; elsewhere it runs unpinned
(`SDU_APEX_COMPETITION_CPU_ISOLATION=off` forces that). Run it on the host Performance power profile.

## Recording and Foxglove

```bash
local/record.sh                          # bags/competition_<time>/ (MCAP, zstd, message definitions embedded)
SDU_APEX_RECORD_SCORING=1 local/record.sh  # also the simulator's lap/collision counters (local analysis only)
local/foxglove_bag.sh bags/<name>        # any db3 or MCAP bag -> bags/<name>_foxglove/ with a /tf tree
```

Stopping `local/record.sh` with Ctrl-C finalizes the bag and, in the same container, rewrites it as
one MCAP that Foxglove opens directly; no manual step follows. Foxglove cannot read custom message types from
a `.db3` bag (no definitions inside), which is what the organizers' default recording and `ros2 bag record`
without `--storage mcap` produce. `foxglove_bag.sh` does the same rewrite for any such bag: every definition
is embedded and `/tf_static` and `/tf` (`map -> odom -> base_link -> lidar, imu`) are added so the 3D panel can
place the scan, odometry and pose. The stack itself publishes no `/tf`.

## Rules

Ruleset: https://autodrive-ecosystem.github.io/competitions/roboracer-sim-racing-rules-2026 and the technical
guide next to it. What the image does and does not do:

- Inputs at run time are only lidar, IMU, encoders and steering/throttle feedback of
  `/autodrive/roboracer_1/`; outputs only the steering and throttle commands. `ips`, the simulator `odom`,
  `reset_command`, collision and lap topics and `/tf` are never subscribed (`check_rules.py` fails the build otherwise).
- ROS 2 and the devkit's WebSocket link only; the simulator and devkit packages are not modified. Our
  `sdu_apex_autodrive` package replaces the devkit's bridge node with its own 40 Hz request timer and sets
  `TCP_NODELAY` plus a re-armed `TCP_QUICKACK` on the accepted socket to remove the 40 ms Nagle/delayed-ACK stall
  on loopback. The AutoDRIVE developers confirmed that own timer callbacks are fine; the rules text does not
  mention socket options, so keep this disclosed in the submission notes.
- Setup and launch live in the entrypoint script `/home/autodrive_devkit.sh`; nothing starts from `~/.bashrc`.
