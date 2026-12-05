# Raceline optimization

The optimizer searches for a periodic lap from a ROS occupancy map. It solves
for held steering and throttle with IPOPT and independently replays the
result through the source vehicle model at 1 ms before export. Use
[Raceline Studio](raceline-studio.md) for the desktop workflow or the CLI examples below.

## Python setup

From the checkout root, with Python 3.12 and a C++ compiler installed:

```bash
python3 -m venv raceline_optimizer/.venv
source raceline_optimizer/.venv/bin/activate
pip install -r raceline_optimizer/requirements.txt
```

## Run or resume a map campaign

Run from the checkout root with a user systemd session. The Practice example
takes the ROS YAML and its matching PGM. The YAML supplies the image name,
resolution, and metric origin.

```bash
map=f1tenth_planning/maps/practice.yaml
tools/raceline/run_raceline_campaign.sh "$map"
tools/raceline/run_raceline_campaign.sh "$map" --watch
tools/raceline/run_raceline_campaign.sh "$map" --status
tools/raceline/run_raceline_campaign.sh "$map" --stop
```

Repeat the first command to resume. Use `--output DIR` to choose a durable
workspace. `--foreground` keeps the solver in the terminal and still needs
the systemd preflight. Closing the viewer leaves the worker running.

| Option | Use |
| --- | --- |
| `--prepare-only` | Check map geometry before a dynamics solve |
| `--bootstrap-only` | Stop at the first independently certified periodic lap |
| `--command-seed WITNESS.npz` | Start from an existing witness and replay it under the current policy |
| `--driving-reference LINE.csv` | Establish travel direction from the driving reference |
| `--margin M` | Add wall clearance in metres beyond the rear-axle footprint checks. Defaults to 0.050 m |
| `--rear-slip-limit X` | Cap the magnitude of rear-wheel lateral slip at each 1 ms tick |
| `--hybrid-time-search` | Try a variable-time proposal after failed shortening, then repair on the 25 ms grid |
| `--iterations N --stagnation-iterations N` | Raise these budgets on resume to retry saved budget-limited iterates |

For the IROS track, supply the checked-in competition reference explicitly:

```bash
tools/raceline/run_raceline_campaign.sh f1tenth_planning/maps/competition.yaml \
  --driving-reference f1tenth_planning/trajectories/competition/raceline.csv
```

Keep the original map bytes, source model, settings and witness when resuming.
For an audited optimizer-only update with compatible settings, use
`--allow-search-code-update`. A changed map, model, margin or slip limit
requires a fresh workspace.

## Results and evidence

The workspace saves progress in `optimizer.json` and `optimizer.log`.
`best.json` points to the fastest independently certified export, containing
a witness, the reference CSV, a command-enriched CSV and a validation report.
The solver tries progressively smaller reductions down to one 25 ms packet.
Use the report's local and periodic defects, recursive XY error and footprint
slack to assess the checked source-model lap.

`plateau` means the configured attempts did not improve the incumbent.
`no_validated_raceline` means the initializers failed certification.
`search_domain_reached` means the search reached its configured lower domain.
These statuses describe the search performed. Use the
[Unity trial runner](trials.md#automatic-export-validation) for driving evidence
and set `SDU_APEX_TRIAL_TRAJECTORY_FILE` to the chosen repository-local export.

## Dashboard

Run `tools/raceline/watch_raceline_gui.sh "$workspace"` with the printed
workspace path. With exactly one workspace available the argument can be omitted.
The local dashboard shows IPOPT progress, saved attempts, and independently
certified exports separately. Raw IPOPT residuals and source-model replay
measure different quantities.

To prepare and run a map or warm search from the browser, choose a private
state directory outside the checkout:

```bash
python3 tools/raceline/optimizer_dashboard.py --serve \
  --inputs-dir "$HOME/.sdu-apex-optimizer-v3"
```

Open [the local dashboard](http://127.0.0.1:8765/). Preview a compatible PGM and YAML,
choose a route and direction, optionally select an NPZ seed, then **Prepare inputs**
and **Start**. Resume from that same directory. The map-input workflow is for
Practice and compatible user maps. Use the CLI example above for IROS.

## Search from an existing Practice witness

For a standalone headless search:

```bash
python3 raceline_optimizer/autonomous_search.py \
  --witness f1tenth_planning/trajectories/practice/witness.npz \
  --map f1tenth_planning/maps/practice.pgm --output "$work/search"
```

Set `work` to an external project directory and add `--resume` after an
interruption. The runner tries shorter durations and same-time clearance gains.
`search.json` records attempts and `best.json` identifies the verified incumbent.
Point `optimizer_dashboard.py "$work/search" --serve` at that output to observe it.

### Validate and seal a Practice witness

Keep the same checkout, compiler, native libraries and policy throughout the
campaign. When imposing a rear-slip limit, use the same limit for validation,
sealing and search. Confirm `source_witness_passed` before sealing.

```bash
work=/absolute/path/to/your/private/practice-optimizer
mkdir -p -m 700 "$work"
map=f1tenth_planning/maps/practice.pgm

python3 raceline_optimizer/command_ocp.py \
  --command-seed f1tenth_planning/trajectories/practice/witness.npz \
  --map "$map" --output "$work/parent" --margin .05 --validate-only

python3 raceline_optimizer/spatial_producer.py seal \
  --repo-root "$PWD" --witness "$work/parent/witness.npz" \
  --report "$work/parent/report.json" --map "$map" --margin .05 \
  --output "$work/policy-binding.json"
```

Retain the reported binding SHA-256 separately. For browser controls on this
qualified parent, set `pin` to that value and run:

```bash
python3 raceline_optimizer/optimizer_session.py make-config \
  --out "$work/session.json" --state-dir "$work/run" \
  --witness "$work/parent/witness.npz" --binding "$work/policy-binding.json" \
  --binding-sha256 "$pin" --minimum 180
python3 tools/raceline/optimizer_dashboard.py --serve \
  --optimizer-session-config "$work/session.json"
```

The same `optimizer_session.py` offers `status`, `start`, `pause` and `resume`
with the session JSON. Pause requests a checkpoint after the active turn.

### Research options

| Entry point | Option |
| --- | --- |
| `autonomous_search.py` | `--spatial` or `--spatial-portfolio` with `--spatial-binding FILE --spatial-binding-sha256 SHA`. Add `--spatial-policy-report FILE` if the report is stored separately. These stages compare same-time geometry under the sealed policy before ordinary shortening |
| `autonomous_search.py` | `--deduplicate-scouts` skips exactly matching, already replayed scout inputs. `--duplicate-scout-retries 1` permits one exact repeat after a limited solve |
| `shortening_screen.py`, `spatial_chain.py` | Practice-only screen or bounded chain using sealed parents. Use `--help` for the required parent inputs |
| `command_ocp.py` | `--limited-memory-aug-solver extended` chooses extended MUMPS for a direct witness solve |
| `track_optimizer.py` | `--private-native-prebuild` can accelerate a first install in an owner-only checkout with no prior build on the qualified Debian GCC 14.2.0-19 toolchain. It verifies both libraries before publishing them and falls back to the standard build on other inputs |

Advanced modes bind their options and exact source policy to the workspace.
Use the same inputs on resume and a fresh workspace when changing modes.
