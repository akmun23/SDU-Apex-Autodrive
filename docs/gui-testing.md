# Testing against the graphical Unity player

The graphical player behaves differently from batchmode: it renders, so it competes with the
controller for CPU and GPU, and its sensor delivery is jittery. This page describes the tools
that run the real player without a human, and how to read their output.

## What the GUI player does that batchmode does not

Recorded 1280×720 GUI trials show 46–51 ms request-to-recording sensor age,
repeated IMU and encoder payloads, and gaps of 60–110 ms with a stall near
0.35 s. At 640×480 the median is about 21 ms, versus 11 ms for the
virtual-display batch controls. The first hairpin exposes sensitivity to the
transport delay even in drives with few exact repeats. Check map-pose
divergence at turn-in by removing the rigid map-to-odometry transform at 54 m
and measuring its change through the bend. A scan can fit the occupancy grid
as a rigid snapshot while its published pose has substantial along-track error.

Use a rebuilt stack and the same competition configuration for GUI captures at
both resolutions and for a virtual-display batch control. Compare hairpin
clearance on the first two visits, laps, first nonlinear rejection, and the
`/odom/bridge_request_command` trace during missed solves. The trace should
follow the scheduled stages and
select zero throttle after the executable prefix expires. Run the +12 ms sensor
and actuator latency experiments separately to check delay sensitivity.

## Running the player without clicking Connect

```bash
SDU_APEX_GUI_VIRTUAL=1 SDU_APEX_GUI_AUTOCONNECT=1 tools/tuner/run_competition_gui.sh
```

`SDU_APEX_GUI_VIRTUAL=1` starts the official player, without `-batchmode`, on a private Xvfb
display. It renders on the GPU, but there is no desktop compositor and no vsync presentation, so
it exercises the GUI code path and the render load, not the behaviour of a particular desktop.
Your own desktop is not touched. `SDU_APEX_GUI_AUTOCONNECT=1` presses Connect in the player's
left menu and retries until the bridge reports responses.

Without `SDU_APEX_GUI_VIRTUAL` the player opens on your desktop and the click is sent to your
display; the pointer moves for a few seconds and keep-your-hands-off applies.
[tools/tuner/unity_gui_click.sh](../tools/tuner/unity_gui_click.sh) can also press Reset. Reset
drops the player's socket, so run `connect` again afterwards. A freshly started player already has
the car at the start line and needs no reset.

## One experiment

```bash
SDU_APEX_GUI_VIRTUAL=1 SDU_APEX_GUI_AUTOCONNECT=1 \
  tools/analysis/gui_transport_experiment.sh LABEL 60
```

It starts the controller and the player, connects, records a full MCAP bag (with the MPC
diagnostics, lap and collision topics), the bridge pipeline counters (`/odom/bridge_stats`, once a
second), sensor timing, GPU load, CPU clocks and per-thread CPU use, and prints a summary. Output
is written to `live_runs/gui_experiments/<time>_LABEL/`.

The bridge counters are: requests and responses per second, the number of requests still waiting
for a response and the age of the oldest, the longest gap between responses, the time the request
loop was late, the time spent in `emit` and in the official decoder.

## Comparing settings

```bash
tools/analysis/gui_load_study.py run SPEC.json
tools/analysis/gui_load_study.py report SPEC.json
```

A spec lists arms with environment variables (for example `OMP_WAIT_POLICY`) and an AMCL particle
count; runs of different arms are interleaved. For each run
[analyze_gui_run.py](../tools/analysis/analyze_gui_run.py) reports the driving time before the
first failure, laps and collisions, accepted and rejected solver cycles, waits for budget,
solve times and sensor age and gaps.
