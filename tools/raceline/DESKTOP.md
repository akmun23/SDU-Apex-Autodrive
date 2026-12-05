# Raceline Studio (native desktop)

On an Ubuntu graphical desktop, run from this Git checkout:

```sh
./raceline-studio
```

No archive, additional install step or web server is required. The Tk/ttk
launcher selects `raceline_optimizer/.venv` or `python3` on PATH. Use
`RACELINE_PYTHON=/absolute/path/to/python` to select the trusted Python
environment where this checkout's optimizer dependencies are installed. Ubuntu
needs the matching `python3-tk` package; `./raceline-studio --check` checks
the Tk display and map imports without loading a solver.

## Default Practice screen

Start the app normally without selecting a folder. **Start Practice** is deliberately disabled in this version: an isolated local Unity runtime and a trusted same-run result have not been connected. The 4.800 s accepted reference is a source-model figure, not a measured Unity lap. No simulator or recorder starts from the landing screen. **Avanceret** opens the existing offline optimizer, workspace, manual recording playback and offline trial previews.

## Optimize from one project folder

1. **Workspace → Choose workspace…**: select an existing project directory
   outside the Git checkout. Keep maps, reference lines and recordings in
   its subdirectories listed below. Opening the Workspace only lists files.
2. **Run → Open this workspace for optimization**: explicitly connect the
   existing checkout's private offline catalog, creating `optimizer-v3/`
   inside that workspace if absent. It keeps the prepared inputs, run
   archives and verified exports below `run-*/job/`. It does not import
   previous runs or modify the original inputs. For a known existing
   compatible catalog elsewhere, run `./raceline-studio --state-dir /absolute/path`
   instead. Neither case starts an optimizer automatically.
3. **Map & setup**: select a map pair in Workspace or open its ROS PGM and YAML
   manually. Preview, select a physical route and driving direction, and
   select an optional native command-witness NPZ seed. A raceline CSV is a
   playback reference, not an optimizer seed. **Prepare selected inputs**
   freezes that selection as the current revision; previous runs remain
   in the catalog.
4. **Run → Start** starts this prepared revision. **Pause** requests a
   checkpoint and **Resume** continues only the allowed paused revision.
   Status refresh shows the catalog's actual state and verified source-model
   lap (if any), not a Unity result or a global-optimum claim. Close the
   window to leave an active worker alone. Reopen the same catalog to
   inspect it. To switch active catalogs, close and reopen for the target
   project; switching the Workspace browser cannot switch the run.

For a **read-only session** use `./raceline-studio --preview`. It has no
catalog or optimizer controls. **Prepare**, **Start**, **Pause** and
**Resume** are blocked even if the widget callbacks are invoked directly.
`./raceline-studio --status` returns the static preview capabilities without
reading or creating a catalog. There are no CLI execution commands.

## Replay recorded data

Open the **Bag replay** tab and choose a finalized `.mcap` or `.db3` file, or
a ROS 2 bag folder. The app reads and never modifies the recording. It has no
ROS publishers, does not execute bag-provided content, and does not launch Unity,
ROS, Docker, the simulator or the optimizer. Play/Pause and the timeline change
only the local display. Each displayed value is the last available sample at or
before the selected **recorder** timestamp; the age is shown rather than
assuming it's current. There is no interpolation, lap estimation, frame
transformation, or joining distinct frame IDs.

The [MCAP container](https://mcap.dev/spec) reader handles uncompressed and
single-frame Zstandard chunks (the repository scoring recorder's
`zstd_fast` profile; Ubuntu's system `libzstd1` is needed for Zstandard).
It checks nonzero MCAP data-section, summary and chunk CRCs; a zero
value means that checksum is absent. CRCs do not establish authorship.
It does not load Python ROS packages, decode LZ4, or unwrap separately
file-compressed rosbag recordings. For SQLite use finalized, sidecar-free
SQLite3 `.db3` ROS 2 recordings with plain ROS 2 columns and SQLite >=3.37. Split folders support up to 16 homogeneous
files. If `metadata.yaml` exists the reader uses its bounded direct part names,
not arbitrary metadata paths. Without it, selecting the folder intentionally
includes all supported parts.

The topic table includes every topic and separates retained decoded samples,
known types with invalid payloads, unsupported messages, and messages capped
by resource bounds. The recorder count is the sum of those four categories. Plots decode only standard big/little-endian CDR1
`nav_msgs/msg/Odometry`, stamped pose with/without covariance, and a few
explicit repository scoring topics (the matching Float32 or Int32 type is
required). Odometry's displayed speed is the planar magnitude of the
recorded twist in its child frame; pose-only topics do not supply a speed.
The last/best lap time topics display recorded values, not calculated,
deduplicated or competition-qualified lap results.

In this local prototype, an import is bounded to 1 GiB stored data, 32 MiB
per MCAP record/chunk, 2 GiB aggregate decompressed chunk material, at most
2 million messages, and approximately 35 s of cooperative scanning. Metrics
remain unavailable if parsing fails. Plotted samples are capped explicitly
per topic and recording, and retained frame strings are pooled per import
with separate count and byte caps. The table and integer-nanosecond recording
extent still cover the whole successfully scanned file. Plotting normalizes
finite coordinates before mapping to pixels, so even extreme recorded values
cannot poison the replay clock. A failed draw does not change the loaded data
or stop the timer. The native graphical smoke test needs an
actual display; tests supply small independently constructed data and a
mock action boundary, never long solver or simulator runs.

### Compare a recorded pose with a raceline

1. Open a recording and select a topic with decoded poses or odometry.
2. Select **Open raceline CSV…** and choose the existing accepted reference you want to inspect. For example, the repo includes the [Practice raceline](../../f1tenth_planning/trajectories/practice/raceline.csv). The app only reads geometry and does not attest that a file was accepted or used in the run.
3. Pick the identical pose frame and select **Confirm same frame**. Confirm that CSV and poses use the same axes, origin, metric scale and vehicle reference point. The CSV has no frame metadata; no transform, route match or clock alignment is inferred.

The preview shows the closed reference (blue), retained recorded path (green) and current recorded pose (yellow). Distance is unsigned planar nearest **segment** distance to the full-resolution CSV, not signed tracking error, time-aligned error, wall clearance or a validation result. Cells with a different pose frame or beyond the supported coordinate range are not compared. **Seek to worst** pauses at the recorder timestamp of the largest distance in the sampled set; it does not claim the largest error in the whole recording.

Accepted CSV shape: the repo's header beginning `s_m,x_m,y_m` (can be commented), increasing nonnegative `s_m`, meter coordinates, 4 MiB and at most 16,384 points within ±100 km. Adjacent rows and the last-to-first connector make the reference polyline. Plot density is bounded separately. RMS, nearest-rank P95 and max use at most 256 evenly indexed usable retained poses in the explicitly selected frame, not time-weighted; when fewer are available all are used. Earlier poses hidden by duplicate recorder timestamps are not sampled because the playhead can only show the last sample at each timestamp. Counts show retained poses, out-of-range poses, hidden duplicates, and bag topic cap exclusions. Loading a new reference, changing frame/topic, or replacing a bag clears confirmation. No simulation, rate or weight changes are made.

### Prepare a Practice Unity experiment without running it

Open **Unity trials → Prepare & sweep**, explicitly select the bundled pinned Practice raceline and either the repo defaults or a local ROS MPC YAML containing all supported weights. This extracts those weights, not other controller settings, and does not check deployability. Each selected YAML weight must use an unquoted decimal ROS-double spelling such as `4500.0`. Choose **Clean timing** (planned without diagnostics and bag; no qualified runner attached) or **Recorded analysis** (diagnostics and bag as used by the current Practice runner). Do not use instrumented timings to claim no-logging performance. Select up to two supported MPC objective weights, type comma-separated values, and preview at most 16 cases including the baseline. Both the base and proposed values are rounded exactly to the controller’s float32 fields before display and deduplication; nonzero values that become zero are rejected. The weight names match the repo's [MPC bench overrides](../../f1tenth_mpc/util/README.md). Nothing is applied, exported, recorded or started. The plan is cleared if profile/values change; the selected input bytes are rechecked every time it is rebuilt. This tab does not accept a replacement reference or another track.

Use **Saved report** to open the existing `run_manifest.json` and an exported v4 `report.json` from the repo's recorded [trial analysis](../../tools/analysis/summarize_trial.py). It shows ordered reported lap times and publication-cycle/gate statistics when present. It checks the files' Practice/reference hash fields and rejects explicitly different run IDs or malformed/disagreeing trajectory claims in attached metadata. These claims are not authenticated, and the current exporter may omit the manifest from its report, so matching reference hashes do **not** link the raw bag to the run. The app does not score a race or mark a result accepted. No observer continuity, app/runner compatibility or live simulator gate is implied. To inspect separately recorded motion, open the finalized file on **Bag replay**. Unity/ROS, executing weight sweeps, changing configs, or promoting a candidate remain unavailable.

## One portable Studio workspace

Run `./raceline-studio` and open **Workspace → Use repo workspace**, or choose
one existing local folder elsewhere. The default `studio-data/` is ignored by
Git: installed source, Docker/ROS package paths and checked-in fixtures are not
moved. Selecting the folder reads names, sizes and file identity only. Nothing
is scanned at startup, and the workspace need not sit inside the checkout.

| Directory relative to the workspace | Recognized files |
| --- | --- |
| `maps/` | Matching basename: one PGM and one ROS YAML or YML. Select the pair and **Open map in Map preview**. The YAML image name must name that exact PGM. |
| `racelines/accepted/` | CSV files placed here by the user; the folder is **not** evidence of qualification. |
| `racelines/candidates/` | Exploratory CSV lines, kept separate from accepted references. |
| `jobs/` | Your exported JSON history, listed only; never executed or restored by discovery. Active catalog state stays in the separate private optimizer directory. |
| `replays/` | Individual MCAP or SQLite `.db3` recordings. Select a finalized MCAP and **Open MCAP in Bag replay**. For SQLite or ROS 2 folders, use the existing Bag replay picker. |
| `reports/` | JSON reports. Listing is not validation of recorded times or run identity. |

Start with any subset of these folders. From the checkout root, this optional
Ubuntu/Bash command **creates empty folders only**; Studio never creates them:

```bash
mkdir -p studio-data/{maps,racelines/{accepted,candidates},jobs,replays,reports}
```

For example, preserve your original files and place copies of `circuit.pgm`
and `circuit.yaml` in `studio-data/maps/`. The YAML must say
`image: circuit.pgm`. Click **Refresh**, select the pair and open its preview.
When replacing an existing map, refresh after both files are in place. The
desktop rejects a file that changed between discovery and the read instead
of silently substituting it. Any missing folders or ambiguous pairs are reported.

To list the same data without a graphical session:

```bash
./raceline-studio --workspace-summary ./studio-data
```

The six leaves are flat. Unsupported files, linked files, nested directories
and special files are not indexed; symlinked workspace ancestors/zone folders
are rejected. Above 2,048 directory entries, discovery fails explicitly rather
than showing a partial inventory. Selecting a workspace MCAP uses the
existing read-only decoder and loads the recording only if it is still the
same indexed file before and after the read. The playback cursor stays at the
start until operated by the user. Refresh after replacing a recording. The
existing file pickers remain available in Bag replay and Unity trials.
The workspace browser and replay stay read-only. Only the explicitly opened
optimizer catalog in normal mode receives optimizer state and outputs. Studio
does not move your data, run Unity or record new MCAPs.
