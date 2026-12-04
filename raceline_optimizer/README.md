# raceline_optimizer

Offline minimum-time raceline optimizer. It takes an occupancy map of the track and
produces a raceline together with the steering and throttle commands that realize it in
the vehicle model the MPC uses.

`track_optimizer.py` coordinates the pipeline:

1. `map_track.py` reads the PGM and ROS YAML map and extracts the closed track corridor and
   its centerline, with wall clearance for the real rear-axle footprint.
2. `min_curvature_seed.py` builds geometric starting lines (minimum curvature, optional
   length term) inside the corridor.
3. `command_ocp.py` solves the periodic problem with IPOPT through CasADi: the car state
   follows the 25 ms MPC step map exactly, with a C++ kernel (`command_ocp_kernel.cpp`,
   built on first use from `f1tenth_mpc/src/unity_source_plant.cpp`) providing values
   and derivatives of the plant.
4. `command_campaign.py` repeats this over several lap durations and starting points,
   checkpointing results so a campaign can stop and resume. `steering_seed.py`
   perturbs steering to generate starts; `adaptive_corner_search.py` selects
   corner perturbations; `equal_time_refinement.py` refines witnesses at fixed
   duration; `rigid_pose_polish.py` adjusts their placement in the map. The
   optional hybrid time predictor is part of `command_ocp.py`.
5. `command_realizability.py` and `path_frame.py` check a result against the plant and the
   reference frame the MPC uses. Only results that pass are exported.

`plant_library.py` builds and loads the production C++ plant through its C ABI.
`vehicle_model.py` builds the CasADi vehicle model and resolves parameters from
the production plant, reset data and Unity project
(`third_party/autodrive-unity-source/`).

## Setup and usage

```bash
python3 -m venv raceline_optimizer/.venv
raceline_optimizer/.venv/bin/pip install -r raceline_optimizer/requirements.txt

tools/raceline/run_raceline_campaign.sh f1tenth_planning/maps/competition.pgm \
    f1tenth_planning/maps/competition.yaml \
    --driving-reference f1tenth_planning/trajectories/competition/raceline.csv
```

Running the same command again resumes from the checkpoints. `--status`, `--watch` and
`--stop` report progress or stop the campaign; the dashboard in `tools/raceline/` shows it
live. A user systemd session is required by the launcher, including its
`--foreground` preflight. Results are written under `live_runs/` and are not copied into
`f1tenth_planning/trajectories/` automatically. Options, outputs and the validity checks are
described in [../docs/raceline-optimization.md](../docs/raceline-optimization.md).

## Tests

```bash
cd raceline_optimizer && .venv/bin/python -m pytest
```

## Unattended search from a certified witness

Use the autonomous optimizer to search further from an existing witness without
choosing every duration or restart by hand. Keep each campaign in its own output
directory. The tool preserves the best source-certified result, the history
of other attempts and their logs; it does not edit the checked-in race line
or deploy a reference.

The search prefers a lower certified lap time. At equal duration, greater
minimum footprint clearance in the same model and gate is an improvement.
Bounded rigid placement is a same-duration candidate generator; unchanged
fresh source checks decide whether any candidate gets accepted. An exhausted
budget or a plateau is not a proof of global optimality.

From the repository root, with the optimizer's Python requirements installed:

```sh
python3 raceline_optimizer/autonomous_search.py \
  --witness f1tenth_planning/trajectories/practice/witness.npz \
  --map f1tenth_planning/maps/practice.pgm \
  --output build_task/autonomous-practice
```

Add `--resume` to the same invocation after an interruption. Keep the same
source, input witness, map/metadata, and budget settings for that campaign.
Read `best.json` in the output directory to find the verified witness and its
report; `search.json` contains the run status and attempted alternatives.
The result is source-model validation, not a Unity or MPC track test.

Watch that workspace in a separate terminal:

```sh
python3 tools/raceline/optimizer_dashboard.py build_task/autonomous-practice --serve
```

Open `http://127.0.0.1:8765/` on that computer. The dashboard reads saved
progress and shows the search round, recent replay failures and best
source-certified witness. It neither starts the optimizer nor proves that
the saved process is still alive.

This entry point uses bounded same-time placement, breadth-first duration
scouts and selected warm continuations. After a stall it widens to untried
durations until its configured round budget. It does not enable experimental
spatial/homotopy adapters by default.

Optional `--deduplicate-scouts` omits a plain scout only when its fully
prepared physical and scaled guesses, effective constraints, backend, and
solver policy and budget match an already solved and independently replayed
scout. The omission is recorded in `search.json` with a pointer to that
attempt. A skipped scout is not a new replay, does not use a solver job slot,
and says nothing about infeasibility. New prepared seeds, explicit longer
continuations, and interrupted warm restarts still run. The default does not
omit anything. Use `--duplicate-scout-retries 1` with the flag to allow one
extra exact repeat per identity: a CPU limit can produce another iterate even
from an identical prepared problem. Unknown/custom native backends use the
normal solve path, as does a local `ipopt.opt`. Keep the chosen repeat policy
unchanged when resuming.


### Start an unattended Practice session

See [Unattended Practice optimization](AUTONOMOUS_GUI.md) for the local dashboard, checkpoint/resume controls and supported warm-search policy.

### Experimental same-time spatial proposer (opt-in)

With `--spatial`, the proposer changes spatial shape and restores exact commands at the externally pinned parent's packet count (30–512 at 25 ms per packet). For example, 192 packets are 4.800 s and 194 are 4.850 s. This stage is not a shorter-lap result. The driver runs it only once against that exact starting parent and records its count in the opt-in search contract. The proposal and its independent outer replay must match the pinned count and initial winding, with the same map, source and clearance/rear-slip policy. The proposer has its own bounded rigid finish, replacing the driver's first rigid-only stage when enabled. The ordinary shorter-time search then starts from the best independently certified result; any later faster incumbent uses the ordinary runner, not a new unpinned spatial attempt. Without `--spatial`, the runner and its resume contract are unchanged.

Use one trusted, immutable checkout, compiler and Python environment throughout. Install the pinned optimizer requirements from this checkout; keep its sources and compiled verifier binaries fixed after sealing. Use an output workspace outside the repository. The commands below use the checked-in Practice witness as the input to an independent validation, and 50 mm extra wall clearance with no rear-slip cap. If you impose a rear-slip cap, pass the same `--rear-slip-limit NUMBER` to all three commands.

```sh
repo="$PWD"
work="$(mktemp -d "$(dirname "$repo")/sdu-spatial-practice.XXXXXX")"
map="$repo/f1tenth_planning/maps/practice.pgm"

python3 raceline_optimizer/command_ocp.py \
  --command-seed f1tenth_planning/trajectories/practice/witness.npz \
  --map "$map" --output "$work/parent" --margin .05 --validate-only

python3 raceline_optimizer/spatial_producer.py seal \
  --repo-root "$repo" --witness "$work/parent/witness.npz" \
  --report "$work/parent/report.json" --map "$map" --margin .05 \
  --output "$work/policy-binding.json"

# Copy the SHA-256 printed by seal into separate trusted storage,
# and use that exact value below. Do not recalculate it from an unverified file.
pin='<independently retained SHA-256 from seal>'
python3 raceline_optimizer/autonomous_search.py \
  --witness "$work/parent/witness.npz" --map "$map" \
  --output "$work/search" --margin .05 --spatial \
  --spatial-binding "$work/policy-binding.json" --spatial-binding-sha256 "$pin"
```

If the checked parent report is not beside the witness, use `--spatial-policy-report FILE`. Check the first validation reported `source_witness_passed` before sealing. Seal is a separate explicit trust step, not a fallback for a rejected or missing pin; the experimental runner verifies the pinned native cache before its first replay. A moved or changed checkout/compiler/cache may need a new independently verified and sealed parent.

Pass `--resume` with the same arguments after interruption. The spatial receipt is checkpointed under `spatial/`; `search.json` shows its independent replay and whether its candidate became best. A completed receipt is reverified, not regenerated. A missing, changed or incompatible pin or receipt fails closed. Older spatial workspaces without the explicit starting count are immutable and cannot be resumed by this version. Use a fresh outside-repo workspace with a newly independently validated and sealed parent; preserve the old receipts unchanged. No result here certifies Unity behaviour or deploys a reference.

### Start-line selection A/B (research)

[START_SELECTION_AB.md](START_SELECTION_AB.md) compares the portfolio's start lines with a
more distinct choice from the same generator, on the same projection and independent
validation. It reads a certified Practice witness and writes outside the repository.

### Optional multi-basin spatial stage

For Practice, use `--spatial-portfolio` **instead of** `--spatial` in the
command above and start a fresh output workspace. It uses the same pinned
parent, map and policy, but tests up to four planned basins with the fixed
`wall-spans-v1` plan and cooperative budgets of 65 CPU seconds / 85 wall
seconds (a native call already in progress can run over). The mode, plan and
budgets are part of the immutable search contract. Resume with the same
option and pin. A completed portfolio receipt is verified again, not rerun;
an interrupted attempt is preserved and retried in a fresh directory.

The runner independently checks only a completed portfolio's selected witness
against the original hold count, winding and policy and adopts it only on an
improvement in the independent replay. Research alternatives in
`spatial/portfolio/portfolio.json` do not become incumbents or scout seeds.
Ordinary shorter-time scouts still run; an independently certified shorter
witness takes priority over a same-time clearance gain. Outputs are
source-only evidence, not Unity or runtime qualification. Inspect
`search.json` and the portfolio receipt directly; the dashboard's legacy
single-arm receipt panel does not display portfolio trials.

### Optional linear algebra for direct command-witness generation

To opt in on a direct `command_ocp.py` run, add
`--limited-memory-aug-solver extended` to the usual command-witness arguments.
Omitting the flag (or explicitly selecting `sherman-morrison`) uses the stock
IPOPT configuration. This option is not a Studio, catalog, campaign, or
predictor setting and cannot be used with `--validate-only` or
`--time-predictor`. Extended uses MUMPS and does not read `ipopt.opt` or
inherit CasADi's linear-solver override. The stock option-file and environment
behavior is unchanged.

This changes only the augmented-system representation. IPOPT's existing CPU
and iteration options, objective, physical model, source clearance checks,
and independent replay requirements do not change. Checkpoints and reports
from an extended run record the requested representation. If you reuse a
checkpoint as a seed, the seed does not select a solver; pass the flag again
if desired. The exact prepared-scout identity includes the solver options, so
a scout prepared under one representation cannot stand in for the other.
Old prepared-scout cache entries may be missed after updating the code because
the identity also includes the implementation hash. A qualified result is not
automatically a different or faster lap; keep the usual independent checks.
