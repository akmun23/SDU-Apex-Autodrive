# Workflows

## Start Studio

From the repository root, set up the Python environment:

```bash
python3.12 -m venv raceline_optimizer/.venv
source raceline_optimizer/.venv/bin/activate
python -m pip install -r raceline_optimizer/requirements.txt
./apex --check
./apex
```

Studio runs on loopback. WebKitGTK supplies the desktop window; use
`./apex --no-window` for the URL or `./apex --install-launcher` for a desktop entry.
The optimizer also needs a C++17 compiler and the GEOS C library. Unity trials
need Docker with NVIDIA GPU support, a local development image, and the selected
[Unity image](../simulation/unity_images.tsv). If Studio reports a missing Unity
image, pull the reference listed for that track. When Studio is started with
`SDU_APEX_SIM_IMAGE_OVERRIDE`, its trial and mapping checks use that image instead.
Build the development image once:

```bash
SDU_APEX_IMAGE=sdu-apex-autodrive:dev docker/competition/build_runtime_image.sh
```

| In Studio | Start here |
| --- | --- |
| **Run Unity** | Select track, raceline and laps. The trial saves its recording automatically. Set overrides under **Optional settings**. |
| **Mapping / Maps & lines** | Map IROS or ICRA, import a ROS map pair or a raceline CSV, and inspect them. |
| **Optimizer** | Start with **Map only** or a verified witness, then **Continue from best** or **Export raceline**. |
| **Recordings** | Replay the driven path, inspect bag topics and compare laps or runs. Open **Replay recording** directly from a finished Unity trial. |
| **Controller / Repository / Tests** | Edit an overlay, find the component that owns a file, or run its test suite. |

Default persistent data: `studio-data/` for imported maps, lines, overlays, optimizer
searches and jobs; `live_runs/` for trial recordings. Use `--workspace` to move Studio data, or `--runs-dir` to browse recordings
elsewhere. New Studio trials use the checkout's `live_runs/`. Studio protects shipped maps/racelines and
serializes jobs that need the simulator.

## Run a closed-loop trial

```bash
simulation/trials/run_closed_loop_trial.sh practice RUN_ID
SDU_APEX_TRIAL_TOTAL_LAPS=11 simulation/trials/run_closed_loop_trial.sh competition RUN_ID
```

Choose `practice`, `competition` (IROS) or `icra`, with a new run ID. The
host power profile must be **Performance**. The first lap is a warm-up (six
total laps by default). Studio exposes the same settings. From the CLI,
`SDU_APEX_TRIAL_TRAJECTORY_FILE` sets a repo-local raceline CSV;
`SDU_APEX_MPC_PARAMETER_OVERLAY` sets a repo-local overlay;
`SDU_APEX_TRIAL_WALL_TIMEOUT_S` sets the watcher timeout (default 240 s).
Practice uses its own MPC profile; Competition and ICRA use the competition
profile. `SDU_APEX_TRIAL_AMCL_OVERLAY` selects a complete AMCL overlay inside the repo.
On IROS and ICRA it must explicitly include all track-specific keys from the shipped
AMCL overlay. The controller reads the captured copy in the run folder, which
must be inside the repository when an AMCL overlay is used.
Maps and reference CSVs live in [Planning](../f1tenth_planning/).

The runner starts and supervises Unity, controller and recorder. Its
`live_runs/RUN_ID/` contains the bag, inputs, logs and sealed `run_manifest.json`.
The watcher separates lap completion from crash, MPC rejection, stall and
timeout. Use **Stop** in Studio for supervised runs.

## Analyze a trial

Open **Recordings → Recording** for the raceline, estimated path and Unity ground truth.
Raceline distance and localization error answer different questions. Ground truth in
the Unity world frame is shown separately unless there is an independently known
world-to-map transform. If you have those values, enter the translation in metres
and yaw in radians for that view only. Studio does not fit the transform from the
estimates or change the recording. Localization samples use ROS Header time,
not recorder arrival time. Raw streams are under **ROS topics and recording details**.

Use **Recordings → Analyze** in Studio, or source the matching ROS workspace and run:

```bash
run_dir=live_runs/RUN_ID
python3 apex_studio/analysis/summarize_trial.py "$run_dir" --keep-export "$run_dir/analysis"
python3 apex_studio/analysis/analyze_trial_rosbag.py "$run_dir/run"
```

Studio uses the exact local controller image in the run manifest. Analysis can
produce lap and tracking metrics, cycle timing and source-model replay from the
[trial recordings](#run-a-closed-loop-trial);
missing telemetry is unavailable, not zero. See [development](development.md)
for benchmark exports, state gaps and the estimator gate. The committed
[lap-time data](data/lap_times.csv) are historical evidence, not regression
thresholds. For example, the ICRA witness was 8.583 s in the model; the Unity
trial completed ten scored laps at 8.596–8.650 s (86.24 s total), without
collision. The archived closed-loop CSVs come from `sweep_final_config_2`
(Competition) and `sweep_pracfinal_config_0` (Practice).

## Map and prepare a track

```bash
simulation/mapping/run_unity_mapping.sh icra
python f1tenth_planning/map_tools/clean_ros_occupancy_map.py \
  --map live_runs/RUN_ID/map.yaml --output-dir /tmp/map-ready
```

Studio copies successful IROS/ICRA captures into its own workspace before
importing them. The terminal runner prints the run directory and saves
`map.yaml` and `map.pgm` there for either track, leaving reference maps untouched.
Set `SDU_APEX_MAPPING_OUTPUT` to choose a fresh run directory; the runner refuses
to reuse a directory with a previous run’s stop marker or report. To use the
new map, import that pair in Studio.
The map cleaner removes isolated cells and sets the free threshold so unknown
outfield stays outside the track. Use `mode: trinary`, `negate: 0`,
`occupied_thresh: 0.65`, and `free_thresh` in 0.05–0.25 (usually 0.196).
For offline work, the [map tools](../f1tenth_planning/map_tools/) can rebuild a grid
from a ROS bag or create a steering- and footprint-checked geometric seed. If
the extracted centerline exceeds the steering limit, the standalone seed tool
tries one curvature reshaping and checks it against the occupied map cells
(requires `libgeos_c`). This is not a signed optimizer witness.

## Optimizer

Open **Set up a search** to choose a map and optional verified NPZ.
Driving direction comes from the exact built-in map or a clockwise direction
confirmed when importing a custom map.
The overview compares the best line to the first verified line. **Recent
activity** shows the newest results first; replay details and raw output are
under **Technical details and logs**. For headless search:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m raceline_optimizer.search.literal_cold \
  --map f1tenth_planning/maps/practice.yaml --direction clockwise \
  --output-dir practice-native-run-01 --budget-s 600 --workers 4
```

Only independent 1 ms model replay makes an NPZ a verified witness. Reported
clearance is extra above 50 mm. The time budget includes build and proof;
a timeout does not establish a minimum. To continue, use a new output
directory and `--resume-witness` with the exact parent on the same map, route
and build. Keep `run.jsonl` and `pending/` beside it. Unfinished drafts are not
exportable witnesses.

## Controller raceline CSV

Use **Export raceline** in Studio, or reprove the [optimizer](#optimizer) NPZ from the command line:

```bash
python -m raceline_optimizer.export \
  --map f1tenth_planning/maps/practice.yaml --direction clockwise \
  --witness practice-native-run-01/actual-witness.npz \
  --native-cache practice-native-run-01/native-cache --output practice.csv
```

Replace the placeholder witness name with the logged file. A controller consumes
the CSV, not the NPZ. A Unity trial measures how it follows the exported line.

## Competition image

```bash
docker/competition/build_runtime_image.sh
docker/competition/launch_competition_controller.sh
```

Build on the controller host. To select a different pair, set
`AUTODRIVE_MAP_REL=maps/…` and `AUTODRIVE_TRAJECTORY_REL=trajectories/…/raceline.csv`
when running the build command; both paths are relative to Planning. In another
terminal, `docker/competition/record_competition_mcap.sh` records to `bags/`. For a desktop tuning session, build the image and run
`simulation/tuning/launch_competition_mpc_tuner.sh`; keep the car stopped when
applying new weights. For a graphical-only transport diagnostic, run
`simulation/transport/capture_unity_transport.sh LABEL [SECONDS]`, then press
**Connect** in Unity. It writes the bag, packet timing and host load under
`live_runs/gui_experiments/`. Use the normal Studio trial and replay workflow
for batchmode; similar packet timing does not establish equivalent driving behavior.
