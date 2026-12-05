# Graphical Unity testing and tuning

Graphical Unity can contend with the controller for CPU and GPU and deliver
sensor packets unevenly. Keep its lap statistics separate from batchmode.
Compare identical controller, AMCL, raceline and startup settings before
attributing handling differences to transport.

## Launch and tune

Build the [competition image](trials.md#competition-image), then start the tuner
from a graphical Ubuntu session:

```bash
tools/tuner/run_competition_tuner.sh
```

Choose **Start Unity + MPC**, then press **Connect** in Unity. With the car
stopped, edit the weights and select **Apply & Restart MPC**. The MPC reads
parameters at startup, so the tuner restarts that container and keeps the
Unity session. Reconnect Unity if the bridge drops, then use Unity's **Restart**
to reset the car. **Stop Both** or closing the tuner stops its own containers.

The active YAML and revision history live under
`~/.local/share/sdu-apex/competition-tuner/`. The initial profile is
[competition_gui.yaml](../tools/tuner/profiles/competition_gui.yaml).
Use `--image IMAGE_TAG` to choose another controller image or `--smoke-test`
to check container lifecycle without driving.

## Automate a graphical capture

```bash
SDU_APEX_GUI_VIRTUAL=1 SDU_APEX_GUI_AUTOCONNECT=1 \
  tools/analysis/gui_transport_experiment.sh LABEL 60
```

The run starts the controller and graphical player, connects, and records
a bag, bridge counters and host load under `live_runs/gui_experiments/`.
The virtual display keeps the render workload and omits the desktop
compositor. For the player alone, use the same environment variables with
`tools/tuner/run_competition_gui.sh`. With a normal display, auto-connect
moves the desktop pointer. After a Unity reset, reconnect the bridge.

For an interleaved comparison, describe the environment variables and AMCL
particle count for each arm in a JSON spec, then run:

```bash
tools/analysis/gui_load_study.py run SPEC.json
tools/analysis/gui_load_study.py report SPEC.json
```

Compare first failure, lap times, clearance at the same corner, and timing
of scheduled or expired commands. [analyze_gui_run.py](../tools/analysis/analyze_gui_run.py)
reports those trial and solver measurements.

## Measure transport before injecting delay

Capture both runs with the same
[measure_transport_latency.py](../tools/analysis/measure_transport_latency.py)
instrument in the sourced ROS workspace. Add `--wait-for-imu` when Unity
requires a manual Connect.

```bash
python3 tools/analysis/measure_transport_latency.py --seconds 15 --json-output latency.json
python3 tools/analysis/compare_transport_profiles.py --development dev.json --graphical gui.json
```

In a separate development trial, `SDU_APEX_DEV_SENSOR_DELAY_MS` and
`SDU_APEX_DEV_ACTUATOR_DELAY_MS` accept 0–75 ms and default to zero. Sensor
delay postpones publication, and actuator delay postpones plan availability
at the same 40 Hz request clock. The trial records these settings in
`latency_profile.json`. Comparable transport is one part of qualification.
Use measured graphical laps to evaluate racing performance.
