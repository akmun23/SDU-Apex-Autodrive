# Unattended Practice optimization

The local dashboard can start an offline Practice search from just a map or
with an optional source-model seed. Press **Start** once after preparing your
inputs. The browser does not dispatch individual attempts and can be closed
while the host and worker remain running.

Neither mode moves a live raceline, runs IROS, or validates Unity or hardware
performance. The current workers run one native solver at a time; they do not
claim optimal use of all CPU cores. The experimental free-timing solver is not
connected. A search or work limit is not a proof of global optimality.

## Start with the map picker

From the checkout, using the optimizer's installed Python environment:

```sh
python3 tools/raceline/optimizer_dashboard.py --serve \
  --inputs-dir "$HOME/.sdu-apex-optimizer-v3"
```

Use a new private state directory for this version. Previous
`~/.sdu-apex-optimizer` map-input jobs stay with their original checkout and
runtime; resume them there rather than trying to migrate them automatically.

Open `http://127.0.0.1:8765`. Use the included Practice map or select your own
compatible ROS occupancy map: `PGM` plus its metric `YAML`. Optionally choose a
native command-witness `NPZ` as a seed. Leave that option off for a map-only
start. A CSV raceline is not a native witness in this UI.

First preview the map. A single supported closed route is selected
automatically. If there are multiple supported routes, pick the one to run
and choose **clockwise** or **counterclockwise**. Occupancy files do not
establish an official race direction. Maps that do not yield an unambiguous,
supported closed route and a set of finite cross-sections cannot start in
this version; an arbitrary file or every branch-network topology is not
supported. The known IROS run is still disabled in this workflow.

**Prepare inputs** freezes the exact map, route, direction and optional seed
without starting work. Press **Start** when the selection is ready. The worker
does not depend on the page or an AI to choose the next attempt. An uploaded
seed does not count as a result until it is independently replayed on the
selected map and passes all physical route gates in order at native resolution.
A new map or seed revision keeps the previous run's files; pause a running
revision before changing its inputs.

Elapsed milestones refer to verified source-model laps and include setup;
the 4.825 s and 4.800 s targets apply only to clockwise Practice. A failure
to reach them does not prove a global bound. If a worker or computer stops,
open the same state directory and select **Resume** rather than preparing
over the old run. This does not start on machine reboot or deploy a line.

## Advanced: set up the pinned warm search once

This separate mode starts a bounded shorter-time and geometry campaign from an
already independently verified warm parent.

Run from the root of your trusted checkout using the optimizer's Python
environment. The session, source witness, report and binding must stay on the
same computer; keep sources, compiler and selected native libraries unchanged
throughout a run. Use fresh private directories outside the checkout for
working files. To independently validate and seal a new warm source witness,
follow [the Practice sealing example](README.md#experimental-same-time-spatial-proposer-opt-in).
Do not generate a new expected hash from an unverified binding.

With the exact witness, its adjacent `report.json`, its binding and the
separately retained binding SHA-256:

```sh
work=/absolute/path/to/your/private/practice-optimizer
mkdir -p -m 700 "$work"
python3 raceline_optimizer/optimizer_session.py make-config \
  --out "$work/session.json" --state-dir "$work/run" \
  --witness /absolute/path/to/certified/parent/witness.npz \
  --binding /absolute/path/to/certified/policy-binding.json \
  --binding-sha256 '<retained exact binding digest>' \
  --minimum 180

python3 tools/raceline/optimizer_dashboard.py --serve \
  --optimizer-session-config "$work/session.json"
```

Open `http://127.0.0.1:8765` on that computer. The count floor (180 here)
bounds scouting in this supported command-grid policy; it is not an expected
time or a general limit on raceline optimization. The server listens only on
loopback. Do not proxy it or expose it to other machines. An ordinary dashboard
without the explicit session config stays read-only for autonomous search.

## Running and resuming

- **Start** launches only the configured Practice search. The worker selects
  attempts and independently replays the results. Only independently qualified
  improvements can replace the offline incumbent.
- **Pause** requests a checkpoint after the current turn finishes. It does not
  cancel a solver in mid-step. **Resume** uses the same pinned journal and
  does not restart a committed candidate. After restarting the dashboard,
  re-open with the same config rather than creating a second session.
  If the worker process or host itself stops, open that same config and use
  **Resume** after checking the interrupted state. There is no reboot autostart.
- The GUI distinguishes the verified best source lap from evaluated candidates
  and reports the recorded reason for the next action or stop. An exhausted
  route or budget is not proof of optimality. A failed gate does not promote
  that line to the incumbent.
- If the checkout, compiler or source gate changes, keep the old journal and
  rerun with the original trusted setup, or create a fresh session with a
  freshly validated and sealed witness. Do not regenerate old pins to bypass
  a mismatch.

Equivalent local controls, useful for unattended host setup:

```sh
python3 raceline_optimizer/optimizer_session.py status "$work/session.json"
python3 raceline_optimizer/optimizer_session.py start "$work/session.json"
python3 raceline_optimizer/optimizer_session.py pause "$work/session.json"
python3 raceline_optimizer/optimizer_session.py resume "$work/session.json"
```
