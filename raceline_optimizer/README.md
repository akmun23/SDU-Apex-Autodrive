# Raceline optimizer

The optimizer turns a ROS occupancy map into a periodic lap with exact steering
and throttle commands. It searches with IPOPT and independently replays the
result through the source vehicle model before exporting a reference.

## Install

From the repository root, with Python 3.12 and a C++ compiler installed:

```bash
python3 -m venv raceline_optimizer/.venv
raceline_optimizer/.venv/bin/python -m pip install -r raceline_optimizer/requirements.txt
```

Run `./raceline-studio` for the [desktop workflow](../docs/raceline-studio.md)
or launch a command-line campaign (requires a user systemd session):

```bash
tools/raceline/run_raceline_campaign.sh f1tenth_planning/maps/practice.yaml
```

Use the same inputs and output directory to resume. Add `--watch` to follow the
run or `--status` for a snapshot. See [Raceline optimization](../docs/raceline-optimization.md)
for custom maps, direction, clearance, outputs and the replay check.
[Advanced campaigns](../docs/raceline-campaigns.md) covers unattended search,
specialized solver options and research tools.

## Source and tests

| Entry point | Role |
| --- | --- |
| `track_optimizer.py` | Map-to-raceline orchestration |
| `map_track.py`, `min_curvature_seed.py` | Track geometry and starting lines |
| `command_campaign.py` | Checkpointed duration and initialization search |
| `command_ocp.py`, `command_ocp_kernel.cpp` | Command solve and exact plant transitions |
| `command_realizability.py`, `path_frame.py` | Independent replay and reference export |

```bash
raceline_optimizer/.venv/bin/python -m pytest raceline_optimizer/tests
```
