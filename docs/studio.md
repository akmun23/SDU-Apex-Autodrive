# Apex Studio

Apex Studio is the local application for working with this repository: it starts Unity batch trials,
runs the raceline optimizer, opens recorded runs, compares racelines and maps, edits controller
parameter overlays, and shows every package, document and test suite with the connections between them.
It runs on your machine, binds only to `127.0.0.1`, and has no dependencies beyond Python with NumPy,
PyYAML and Pillow, plus WebKitGTK for the window. The front end is plain ES modules and CSS served from the
repository; nothing is downloaded or built.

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
| Optimizer | Prepare a map and route, start the offline raceline search, watch IPOPT progress, the verified best lap and the acceptance gates, then preview, download or copy a verified candidate to the workspace. |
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
| `racelines/accepted/`, `racelines/candidates/` | Raceline CSVs, added with *Add raceline* or written by the optimizer. Choosing *Accepted* is not evidence that a line qualifies. |
| `overlays/` | MPC parameter overlays written by the Controller page, in the format `tools/sim/run_trial.sh` validates. |
| `optimizer-v3/` | The optimizer's private catalog: frozen inputs, run archives and verified exports. |
| `jobs/` | One record and one log per job. |
| `replays/`, `reports/` | Recordings and reports you want to keep beside the other data. |

### Adding a map or raceline

On Maps & lines, *Add map* takes the image (PNG or binary PGM, eight-bit, at most 1,048,576 pixels and
2048 per side) and the ROS YAML (`resolution`, `origin`, `negate`, `occupied_thresh`, `free_thresh`,
optional `mode: trinary`). The YAML is read with the optimizer's own reader, so a map that is added is
a map the optimizer can use. *Add raceline* takes a CSV with `s_m`, `x_m` and `y_m` columns and files it
as a candidate or accepted line; it is attached to the map whose drivable cells hold the whole line.
Names are unique: an existing name is never overwritten. *Remove* appears only on workspace items;
repository maps and racelines are read-only.

## Trials and the simulator

A trial runs `tools/sim/run_trial.sh` in batchmode. Studio starts it as a job, follows the logs and
the recorder to show the current stage, and opens the run when it finishes. Only one trial or Docker
analysis owns the simulator at a time. Launch is refused unless the host uses the `performance`
power profile and the pre-flight list passes. A chosen overlay is copied into the run's inputs so the
run records exactly which parameters it used.

## Optimizer

The Optimizer page drives the offline raceline search in three steps: choose a map pair, select the closed
route and driving direction (and optionally a native command-witness NPZ as the seed), then freeze the revision.
**Start** launches a detached worker that keeps running when the browser closes; **Pause** requests a checkpoint and
**Resume** continues it. Every lap time on the page is an offline source-model measurement, not a Unity
result: copy a verified candidate to the workspace, then run it in the Simulator to measure it. The
targets of 4.825 s and 4.800 s apply to the clockwise Practice route only.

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
node --test apex_studio/web/tests          # front-end model logic
node apex_studio/tests/e2e/capture.mjs --url http://127.0.0.1:8700 --out /tmp/shots '#/runs'
```

The last command opens routes in headless Chrome, fails on console or network errors and writes one
screenshot per route.
