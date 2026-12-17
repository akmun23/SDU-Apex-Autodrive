# Track mapping

Follow the Gap (FTG) drives a slow mapping lap while SLAM records LiDAR against sensor-derived odometry to build an occupancy grid.

## Mapping design

[simulation/trials/launch_unity_player.sh](../simulation/trials/launch_unity_player.sh) pins each track's
simulator image: `iros` for the IROS 2026 competition and `icra` for the ICRA 2026
compete circuit. Mapping uses LiDAR and production sensor odometry.
Official world-pose transforms are remapped outside the mapper's
`odom → base_link → lidar` tree, under `/autodrive_ground_truth/tf*`.
FTG consumes LiDAR without a map, ground-truth pose, AMCL or MPC output.

FTG selects a connected gap and checks Ackermann arcs against the rear-axle
footprint: 0.510 × 0.273 m, with LiDAR 0.2733 m ahead. Its ROS adapter publishes
direct-throttle `DriveCommand` messages. The mapping schedule scales a requested
0.12–0.40 m/s into at most 0.020 normalized throttle. This is a slow mapping
policy, not a calibrated speed controller. A stopped or no-path request
publishes zero throttle, which selects Unity's
brake branch if delivered. The shared actuator interface rejects throttle below
0.001, including this stop command; the mapping supervisor stops the run on
its collision, stall, timeout or lap-completion conditions.

[slam_mapping.yaml](../sdu_apex_autodrive/config/slam_mapping.yaml) disables
scan matching, scan barycenters and loop closure. The inspected sensor-odometry
grid is 238 × 903 cells at 0.025 m resolution, with image SHA-256
`e1538f05e9fb4d05cf3b6909151bb399915fefc629877bc1d057a1019b28f109`.
A completed lap alone does not verify geometry: inspect corridors and wall
alignment before using a grid for localization or optimization.

The two runs below each complete one official lap with zero collisions. The map
dimensions and image hash above can be checked directly.

| Run identifier | Sensor-odometry travel | Wall time |
|---|---:|---:|
| `iros_mapping_20261029_123431` | 42.531 m | 125.94 s |
| `iros_mapping_20261029_124417` | 42.533 m | 126.37 s |

The reported runs do not provide centimetric ground-truth certification of the
map. Bags include sensors/commands, odometry, plant state, TF, FTG
diagnostics and occupancy grids. Lap/collision counters belong to the
development supervisor only.

## Live mapping

Map a track with one command from the repository root. It builds the source,
starts that track's simulator in batchmode, drives one lap and stops Unity when
the result marker appears.

```bash
simulation/mapping/run_unity_mapping.sh icra   # or iros
```

The runner creates an ignored run directory under `live_runs/` and prints its
path. Every 5 s, the supervisor reports travel, speed, collisions, lap count and
map dimensions. It stops on collision, stall, timeout or lap completion. Failed
maps stay in the run directory. IROS saves its grid as the
[IROS map pair](../f1tenth_planning/maps/competition.yaml), subject to geometric
inspection. ICRA saves `map.pgm` and `map.yaml` in the run directory, so a new
lap never replaces the repository map. [Architecture](architecture.md#bridge-timing)
describes bridge timestamps and the permitted-input boundary.

The ICRA lap covered 54.7 m in 165 s with no collisions and produced a 350 × 876
cell grid at 0.025 m.

## Preparing a mapped grid

SLAM grids carry isolated wall, free and unknown pixels, and the mapper saves
`free_thresh: 0.25`, which counts the unknown outfield as free space. The optimizer
refuses such a grid because every stray wall pixel looks like a track island and the
outfield buries the real loop. Prepare the grid with the optimizer environment
active.

```bash
python f1tenth_planning/map_tools/clean_ros_occupancy_map.py --map live_runs/<run>/map.yaml --output-dir <new directory>
```

[clean_ros_occupancy_map.py](../f1tenth_planning/map_tools/clean_ros_occupancy_map.py) absorbs every region smaller than
`--max-area-m2` (default 0.01) into its neighbours, leaves real walls untouched, and
sets `free_thresh` to 0.196 so unknown cells stay out of free space. Its
`report.json` counts what changed. The result is a pair the optimizer accepts: copy it
to `f1tenth_planning/maps/`, or add it under **Maps & lines** in Studio. The
[ICRA map pair](../f1tenth_planning/maps/icra.yaml) came from this route.

## Replay and geometric reference

[f1tenth_planning/map_tools/rebuild_map_from_rosbag.py](../f1tenth_planning/map_tools/rebuild_map_from_rosbag.py) runs inside
the ROS mapping image. Mount the recorded bag, SLAM configuration and output
directory; consult its `--help` for arguments. Replay uses only LiDAR,
`odom → base_link` and static sensor transforms. It excludes recorded
`map → odom` corrections and actuator commands and never publishes commands.

To build a constant-speed geometric baseline, activate the
[optimizer environment](raceline-native-practice.md#python-setup). Choose a
separate output directory for each map. This example uses Practice.

```bash
python3 f1tenth_planning/map_tools/generate_geometric_raceline.py \
  --map f1tenth_planning/maps/practice.yaml \
  --output-dir "$(mktemp -d)"
```

Add `--driven-trace "$trace"` with the matching recording's `sensor_odom_trace.csv`
to infer travel direction. The builder extracts a closed loop, checks steering
demand and sweeps the rear-axle footprint with a 5 cm wall margin. It writes
`initial_raceline.csv`, `map.png` and `report.json` only if the geometry passes.

The raw Competition loop exceeds the steering limit. Use the checked-in
[Competition baseline](../f1tenth_planning/trajectories/competition/initial_raceline.csv)
for that track. Its [extraction report](../f1tenth_planning/trajectories/competition/map_report.json)
records 779 points, length 46.732 m, peak
equivalent steering 0.444 rad and requested speed 1.2 m/s. The reported
two-lap comparison at this speed gives forward-velocity RMSE of 0.0031 m/s,
lateral-velocity RMSE of 0.0003 m/s and maximum aligned odometry drift of
0.048 m.

Truth supplies offline scoring only.

## Dynamics optimization and driving

[Raceline optimization](raceline-native-practice.md) takes the map pair and
searches for periodic laps within a wall-clock budget. It independently replays
each candidate through the source model at 1 ms. The resulting NPZ witness can
seed another search. Unity trials require a separate controller CSV.

The development launch loads the controller base configuration before overlays.
[Trials](trials.md) lists both runtime profiles and references and describes
Unity validation with one warm-up lap plus ten scored laps. Map and Unity
world origins differ; raw position offsets do not measure localization error.
