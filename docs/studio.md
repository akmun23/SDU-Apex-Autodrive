# Apex Studio

Apex Studio is the local application for working with this repository: it starts Unity batch trials,
runs the raceline optimizer, opens recorded runs, compares racelines and maps, edits controller
parameter overlays, and shows every package, document and test suite with the connections between them.
Studio binds only to `127.0.0.1`. It needs Python with NumPy, PyYAML and Pillow, plus WebKitGTK for
the window. Studio loads ES modules and CSS directly from the repository. See
[Optimizer](#optimizer) for the search toolchain.

```bash
./apex                     # start the server and open the application window
./apex --check             # print the prerequisite report and exit
./apex --install-launcher  # add Apex Studio to the desktop application menu
./apex --no-window         # print the URL only
```

## The window

The window is a native GTK 3 window around a WebKitGTK view (`apex_studio/window.py`), so Studio has its own
title bar, icon and taskbar entry and no address bar or tabs. Closing the window stops the server; running
trials and jobs keep going in their own sessions and reappear when Studio starts again. Links to other sites
open in the default browser. The window needs `gir1.2-webkit2-4.1`; without it `./apex` says so and opens a
browser window instead.

| Key | Action |
|---|---|
| Ctrl+K | Search Studio |
| Ctrl+R, F5 | Reload |
| Ctrl+plus, Ctrl+minus, Ctrl+0 | Zoom in, out, reset |
| Alt+Left, Alt+Right | Back, forward |
| F11 | Full screen |
| F12 | Web inspector |
| Ctrl+W, Ctrl+Q | Close |

`./apex` selects `raceline_optimizer/.venv` when it exists, otherwise `python3`;
`RACELINE_PYTHON=/absolute/path/to/python ./apex` selects another interpreter (the optimizer environment
also carries the Studio packages). `--port` chooses the first port to try, `--workspace` the data directory and
`--runs-dir` the trial recordings (default `live_runs/`).

## Pages

| Page | Use it to |
|---|---|
| Overview | See host readiness (Python, packages, CasADi, Docker images, power profile, GPU), the Practice best lap against its reference, the latest runs, and start the common tasks. |
| Simulator | Plan and start a Unity batchmode trial: track, laps, raceline, controller overlay, wall timeout and the advanced runtime options. A pre-flight list shows what blocks a launch. Progress, stages, the live lap table and the log follow the job. |
| Mapping | Map the IROS or ICRA simulator track: Studio runs one Follow the Gap lap with SLAM, shows distance, laps, collisions and grid size live, then tidies the grid and adds it to Maps & lines. |
| Optimizer | Set a time budget and search from a map or replay a witness. Inspect solver progress, verified lap times and wall clearance. |
| Runs | Open a recorded run: laps, tracking error, solver and localization quality, the driven path over the map, the ROS bag topics and a time-synchronised replay. Compare runs and open the generated report. |
| Maps & lines | Add a map (PNG or PGM with its ROS YAML) or a raceline CSV from your files, and remove what you added. Inspect every map and raceline: corners, straights, sectors, speed, curvature and acceleration profiles, and the difference between two lines. |
| Controller | Read every parameter profile of the MPC, localization and bridge packages, compare two profiles, and save a named overlay that a trial can use. |
| Repository | See the architecture as a diagram, open any package or directory, read its README, entry points, configuration, interfaces and tests, and read any file with highlighting. |
| Docs | Read the repository documents with an outline that follows the scroll position, cross-links and previous/next navigation. |
| Search | Find any text in the repository, grouped by file, filtered by folder and type, and open the file at that line. |
| Tests | Run the Studio, optimizer and tool test suites as jobs, one by one or all in sequence, and read their results and logs. |
| Jobs | List every job with its state and log. |

The command palette (`Ctrl K`) jumps to any page, component, document, parameter profile, run or file. Start with `>` for pages, `/` for files or `#` for runs to search one source; recent choices are listed when the field is empty.

## Workspace

Studio keeps its own data in one directory, `studio-data/` by default (ignored by Git). Choose another
with `--workspace`. Maps and racelines enter it through the Maps & lines page, which checks every file
before storing it; recordings stay where the trial wrote them.

| Directory | Contents |
|---|---|
| `maps/` | ROS map pairs: one `.pgm` and the `.yaml` whose `image:` names it. *Add map* stores a PNG or PGM as the eight-bit PGM the optimizer reads and rewrites `image:` to match. |
| `racelines/accepted/`, `racelines/candidates/` | Raceline CSVs imported with *Add raceline*. Choosing *Accepted* is not evidence that a line qualifies. |
| `overlays/` | MPC parameter overlays written by the Controller page, in the format `simulation/trials/run_closed_loop_trial.sh` validates. |
| `mapping/` | One folder per mapping run: the grid (`map.pgm`, `map.yaml`), report, status, logs, bag and the tidied copy. |
| `optimizer-searches/` | Private search folders with a frozen map, optional input witness, `studio.json` settings and an `output/` directory for logs and witnesses. |
| `jobs/` | One record and one log per job. |
| `replays/`, `reports/` | Recordings and reports you want to keep beside the other data. |

### Adding a map or raceline

On Maps & lines, *Add map* takes the image (PNG or binary PGM, eight-bit, at most 1,048,576 pixels and
2048 per side) and the ROS YAML (`resolution`, `origin`, `negate`, `occupied_thresh`, `free_thresh`,
optional `mode: trinary`). Studio uses the optimizer's YAML reader. The optimizer also checks route
geometry and occupancy settings when it reads the map. *Add raceline* takes a CSV with `s_m`, `x_m` and
`y_m` columns. Choose a candidate or accepted line. Studio matches the line to the map whose
drivable cells hold the whole line.
Names are unique: an existing name is never overwritten. *Remove* appears only on workspace items;
repository maps and racelines are read-only.

## Trials and the simulator

A trial runs `simulation/trials/run_closed_loop_trial.sh` in batchmode. Studio starts it as a job, follows the logs and
the recorder to show the current stage, and opens the run when it finishes. Only one trial or Docker
analysis or mapping run owns the simulator at a time. Studio prevents optimizer jobs, mapping runs and Unity trials from running together. The Simulator offers Practice, Competition (IROS) and ICRA 2026.
Trials require the `performance` power profile and a passing pre-flight check. Studio copies any
chosen overlay into the run's inputs to record exactly which parameters it used.

## Mapping

The Mapping page runs `simulation/mapping/run_unity_mapping.sh` for the IROS or ICRA track as a job. The run folder
under `mapping/` receives the grid, so a repository map is never overwritten. When the lap completes
without a collision, *Add to Maps & lines* runs `f1tenth_planning/map_tools/clean_ros_occupancy_map.py` and stores the tidied pair
as a workspace map. Choose it in the Optimizer to search racelines on the new track. A run that collides,
stalls or times out keeps its logs and partial grid and offers no map.

## Optimizer

The optimizer searches for faster laps in the offline source model. Use a Simulator trial to measure
Unity lap times.

1. Choose a catalog map with one unambiguous route. Add a ROS map in **Maps & lines** if needed.
   Counterclockwise is qualified on the Competition map only. Follow the [optimizer setup](raceline-native-practice.md#python-setup)
   for Python, C++ and GEOS.
2. Leave **Map only** selected, choose a verified workspace witness or import a witness file (`.npz`)
   up to 2,000,000 bytes. The optimizer replays the input at 1 ms. The map, directed route and
   model build must match, including the compiler.
3. Set **Wall-clock budget** to at least 1 second (default 600). Build and replay consume part of it.
   With two seconds or less left, the optimizer skips further attempts to reserve time for proof.
   Check the power profile beside the budget. A throttled CPU can finish fewer attempts.
   **Evaluation workers** (1–16, default 1) cap the total workers across concurrent candidates.
   The number of attempts can vary between runs with the same budget.
   When the direct speed search stalls, or a tight verified lap stalls on a large cut, the optimizer
   works on fixed-clock clearance and tries other speed candidates from each verified parent. Studio shows the current phase and lists every
   separately verified speed and margin witness. See
   [Adaptive speed and margin phases](raceline-native-practice.md#adaptive-speed-and-margin-phases).
4. Choose **Start search**. Inspect the proposal or replay baseline, then follow targets, solver stops,
   residuals, verified laps and extra clearance above 50 mm. The attempt count excludes the baseline.
   A timeout leaves the target’s feasibility open. **Stop** interrupts the job. The optimizer then keeps its verified witnesses and records
   `user interrupted`; stopping during the vehicle-model build can leave no summary.
   Reopen the job log in **Jobs** or select the search again under **Search runs**.
   While a search runs, the page shows when it last wrote a log entry. A single attempt, such as a
   clearance search, can work for many minutes before it logs, so a quiet log alone does not mean the
   job died. **Job details** shows whether the process still runs.
   **Raceline on the map** draws the path of the best verified witness on the search's map,
   coloured by planned speed. Choose another verified witness to compare. The path comes from the
   witness's stored knot states. Below the map, the witness's clearance above the 50 mm requirement
   is listed for each of the four route sectors (minimum, 10th and 25th percentile and median,
   weighted by distance along the replayed lap). **Widest verified here** marks a sector for which
   this witness has the widest verified clearance at the current fastest lap time; the search
   keeps one such witness per sector, and the Witnesses table lists them.
5. **Continue from best** or **Continue** selects a witness for another search. Review the map and
   budget, then choose **Start search**. Studio also gives the optimizer the earlier search's `run.jsonl`
   and its `pending/` drafts beside the input witness, as a command-line continue does, so tried
   candidates are skipped and unfinished ones resume. Each run has its own directory. **Download** saves a witness
   for fresh replay. Witnesses provide no attestation.
6. **Export raceline** replays a verified witness once more and adds its controller raceline CSV to
   **Maps & lines** as a candidate named `optimizer-<first 8 hex of the witness SHA-256>`. Choose
   **Use in simulator** in the result to select it for a trial. For a command-line search, Studio
   uses the map chosen under **Search setup**, so it must match the one searched. Exporting waits
   for a running Unity trial, and the first export compiles the vehicle model (about 15 s).

To inspect [command-line searches](raceline-native-practice.md), copy each output directory directly
into `optimizer-searches/` or the workspace root. Keep `run.jsonl`, any `run-summary.json` and the NPZ
files together. Studio checks the logged witness name and SHA-256 against the file before offering
**Continue**. Files without matching evidence remain unverified. For a CLI folder without a summary,
Studio can show the last logged elapsed time but cannot determine whether the process is still running.

## Security model

Studio is a development tool for one user on one machine, and it still treats the browser as untrusted input.

- The server listens on `127.0.0.1` only and answers only requests whose `Host` is its own address.
- Reads are limited to the repository tree and the workspace; Git internals are never served; files are
  opened without following links out of their root and are size-bounded.
- Every change is a `POST`, `PUT` or `DELETE` with a JSON body, the application's own `Origin` and a per-process
  token that only the served page contains.
- A strict content security policy forbids inline scripts and remote resources.
- Jobs run fixed commands from this repository with validated arguments; no field is ever a shell string.

## Tests

```bash
python3 -m pytest apex_studio/tests -q     # server, jobs, parsers, analysis
node --test apex_studio/web/tests/*.test.mjs  # front-end model logic
node apex_studio/tests/e2e/capture.mjs --url http://127.0.0.1:8700 --out /tmp/shots '#/runs'
```

The last command opens routes in headless Chrome, fails on console or network errors and writes one
screenshot per route.
