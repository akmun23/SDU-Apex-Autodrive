# Advanced raceline campaigns

For the normal launch path, see [Raceline optimization](raceline-optimization.md) or [Raceline Studio](raceline-studio.md). Run the commands below from the checkout root using the [optimizer environment](../raceline_optimizer/README.md).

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

## Browser dashboard for map input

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

## Pinned warm search

This separate mode starts a bounded shorter-time and geometry campaign from an
already independently verified warm parent.

Run from the root of your trusted checkout using the optimizer's Python
environment. The session, source witness, report and binding must stay on the
same computer; keep sources, compiler and selected native libraries unchanged
throughout a run. Use fresh private directories outside the checkout for
working files. To independently validate and seal a new warm source witness,
follow [the Practice sealing example](#validate-and-seal-a-practice-witness).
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

### Running and resuming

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

## Spatial search

### Validate and seal a Practice witness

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

## Other Practice research tools

- [Shortening screen](../raceline_optimizer/shortening_screen.py) compares raw
  191-hold initializations prepared from one to four independently sealed
  192-hold Practice witnesses. It screens the initial guesses through exact
  replay without running IPOPT. Use the same policy for each parent.

  ```bash
  python3 raceline_optimizer/shortening_screen.py \
    --parent /offline/parent/witness.npz /offline/parent/binding.json SEAL_SHA256 \
    --output /offline/practice-screen
  ```

- [Spatial chain](../raceline_optimizer/spatial_chain.py) tries bounded
  shortening and clearance refinements with the exact Practice policy. It
  independently checks each accepted turn. Use `--adaptive` for failure-aware
  candidate selection on a fresh campaign.

  ```bash
  python3 raceline_optimizer/spatial_chain.py \
    --witness /offline/parent/witness.npz --binding /offline/parent/binding.json \
    --binding-sha256 SEAL_SHA256 --minimum 191 --output /offline/practice-chain
  ```

For both tools, continue with `--resume` and the same checkout, inputs, pin and
settings. Apply the original `--rear-slip-limit` if it was sealed. These are
source-model studies. Use the main optimizer for routine map-to-raceline runs.

## Optional linear algebra for direct command-witness generation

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

## Optional first-install acceleration

In an **exclusively owned**, fresh `0700` checkout without a `build_task`
directory, add `--private-native-prebuild` to the ordinary
`track_optimizer.py <map.yaml>` command. It changes no solver setting,
vehicle model, source validator, map, or seed. Do not remove an existing
build directory to use this: prior builds are cheaper and are left unchanged.

The only qualified configuration so far is Linux x86_64 with Debian GCC
14.2.0-19, exact listed repository/loader inputs, and a trusted local
compiler, linker, system headers, kernel and owner-controlled directory.
Other sources, hosts and general Ubuntu installations just use the existing
build path. No downloads, network, cross-user cache or previously optimized
raceline are used. The output says `installed` only after **both** complete
shared libraries match independently retained legacy SHA-256 values.
`stock` does not attest existing caches; it merely defers to the ordinary
builder. A concurrent installer at publication is a hard error.

Why it can save startup time: both stock ABIs compile the same large vehicle
model and wrapper. Snapshotting the five qualified C++ inputs and compiling
the common objects once gives the exact same independent command and replay
ELFs. Source/header/object bytes for the compiler/linker are sealed Linux
memfds; the two completed files are published as a whole with a no-replace
directory rename. A mismatch never publishes partially verified binaries.
This is a one-off installation cost, not a faster IPOPT iteration or lap.

### Measured boundaries (Practice, 2026-12-03)

On the qualified builder, starting two fresh CLI processes sequentially with
only the Practice YAML and PGM and no previous native build, archive or seed:

| Path | Wall to first geometric shooting initializer | Aggregate CPU |
|---|---:|---:|
| Ordinary separate native builds | 46.549 s | 46.467 s |
| Qualified one-shot, new build root | 25.411 s | 25.357 s |

One paired sample. Both output libraries matched in full, all four geometry
CSVs matched and both runs produced the same 1,034-hold initializer
(`b4a0877aab590628b0fb39dbdae254af176946e04f9fd2813729719de65ce768`).
The timed region begins after Python imported command_ocp and ends just before
the **first vehicle solver invocation**. It is not time to a certified lap.

The portable geometry path runs on other compilers as well. For 259 Practice
stations and 201 candidate lateral offsets, exact connected-corridor bounds
needed 604,516 instead of 2,290,596 map-distance probes: 34.69 vs 133.13 ms
(median of five alternating calls per implementation). Bounds matched at
every station; no monotonic-free-space assumption is used. On three fresh
map-to-first-initializer starts per implementation **with the same native
binaries already installed**, median measured wall time was 3.306 vs 3.433 s.
One pair reversed, so treat the small whole-startup difference as noisy.
All geometry files and the first initializer matched in all six runs.
Neither timing demonstrates faster IPOPT convergence or a new lap time.
