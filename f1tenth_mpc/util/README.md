# Frozen MPC diagnostics

These tools use the production plant, scorer, local model and QP solver. They
are excluded from the default controller build. Keep cases and generated
reports outside the package, for example under `live_runs/`.

```sh
# once: build and source sdu_apex_msgs in a ROS environment
source /opt/ros/jazzy/setup.bash
colcon build --merge-install --packages-up-to sdu_apex_msgs
source install/setup.bash
cmake -S f1tenth_mpc -B build/mpc_util -DCMAKE_BUILD_TYPE=Release \
  -DSDU_APEX_MPC_NATIVE_TUNING=ON -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build/mpc_util --target mpc_export_case mpc_sqp_bench mpc_qp_check -j4
```

## Capture and export

From the repository root, run `tools/sim/run_trial.sh` with
`SDU_APEX_MPC_PARAMETER_OVERLAY` pointing to a YAML overlay containing
`capture_source_benchmark: true`. Decode the bag with
`tools/analysis/summarize_trial.py RUN --keep-export RUN/analysis`, where `RUN`
is the path to the run directory. Capture only changes diagnostics.

```sh
python3 f1tenth_mpc/util/export_cases.py \
  --exporter build/mpc_util/mpc_export_case \
  --output live_runs/cases \
  --source practice:live_runs/RUN/analysis/diag.jsonl:f1tenth_planning/trajectories/practice/raceline.csv
```

The default exports 30 cases per track. Sampling keeps standing starts,
infeasible starts, practice hairpins and the observed progress bins. The
manifest records input hashes and record indices. Cases are same-build POD
captures: regenerate them after a POD layout change. Current format is `MPCCASE6`
with `source-pod/v4` captures, validated by magic/size checks.

A case is a frozen problem, not a reconstruction of every trial of the live
cycle: it holds the first iteration's problem and the last attempted radius.

## Solver benchmark

```sh
build/mpc_util/mpc_sqp_bench solve CASE [ITERATIONS=4] [RADIUS=0.5] [SOLVER_DEADLINE_MS=0]
build/mpc_util/mpc_sqp_bench drive CASE CYCLES [ITERATIONS=4] [DEADLINE_MS=22] [RADIUS=0.5] \
    [E_Y_SD=0] [E_PSI_SD=0] [SEED=0]
```

Environment: `MPC_OVERRIDE="name=value,..."` replaces captured weights and
margins; `MPC_THREADS` sets the Jacobian workers (use 1 with a very large
deadline and fixed iterations for a deterministic run); `SQP_PENALTY` and
`SQP_ACCURACY` set the violation penalty and `sqp_accuracy_tolerance`;
`NOISE_FILE` (lines of "e_y_error e_psi_error", a blank line between
recordings) replays recorded localisation errors instead of Gaussian noise.

`solve` prints per-iteration model-versus-exact data as JSON, including the
attempts and curvature corrections of each iteration and whether the accepted
step meets the accuracy tolerance. `drive` runs the controller closed loop on
the source plant itself. It applies the first command of each published plan
for 25 ms. A
deferred cycle holds the previous command, and the run ends at the first wall
contact. Contact uses zero reserve and zero nonlinear tolerance; the configured
reserve margin is logged separately. The benchmark counts physically rejected
horizons separately; the live supervisor aborts on them. It publishes only
horizons that pass the configured publication checks, including any far-stage
wall tolerance, and reports every accepted racing-step error.
The synchronous replay begins with the captured seed and receives fresh source
state every cycle. It exercises the budgeted racing solve as a source-plant
replay. The live first command uses a stationary solve before scheduling. The
reported baseline replay with recorded localisation noise does not fail;
its cases and noise recordings are absent from this checkout. Use this replay
for solver quality and compute cost, and closed-loop simulator runs for failure
rates and tuning (`tools/analysis/sweep_mpc.py`).

Pin workers to isolated cores for timing and collect solver fingerprints before
comparing a change. The benchmark uses the full source rollout in both runs.

```sh
python3 f1tenth_mpc/util/bench_cases.py "$baseline_bench" live_runs/cases_prof \
  --cpus 0,2,4,6 --repeats 9 --save baseline.json
python3 f1tenth_mpc/util/bench_cases.py "$candidate_bench" live_runs/cases_prof \
  --cpus 0,2,4,6 --repeats 9 --compare baseline.json
MPC_THREADS=4 OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES='{0},{2},{4},{6}' \
  taskset -c 0,2,4,6 perf record -e cycles -g -- "$candidate_bench" drive "$case" 200 16 22
```

Use `--quality baseline.json` to compare exact final costs, controls and
accepted-step model error. In phase results, `roll_ms` includes the entire
speculative QP and rollout round and `qp_ms` identifies the slowest QP.
`SQP_PROBE_ITERATIONS=N` also solves from the same seed using `N` iterations,
substitutes just its first action, and logs the difference over 25 open-loop
stages under the longer solve's remaining controls.

### Cornering convergence

For a convergence comparison, freeze the measured state, nominal commands,
reference schedule and radius for every case. Use the first recorded trial
radius as a proxy if the initial radius is absent. Use an unbudgeted 120-iteration
solve to obtain a feasible reference cost, and compare all candidates against
that same cost. A hit requires exact cost at most 1.001 times the reference
cost and all configured wall reserve, speed and command bounds. Report cases
without a feasible reference separately, and count misses on the remaining
cases as unreached in the median. The cost target measures progress toward a
long replay's result. Local model convergence is a separate solver flag.

```sh
mpc_sqp_bench solve "$case" 120 "$radius"
mpc_sqp_bench solve "$case" 16 "$radius" 18
SQP_PROBE_ITERATIONS=2 mpc_sqp_bench solve "$case" 120 "$radius"
```

The 18 ms frozen solve budget leaves 4 ms of the 22 ms cycle for nominal
preparation and publication. The full replay does not carry curvature from
a neighbouring cycle. For batch-only closed-loop comparisons, use
`--drive --profiles batch` and specify paired seeds. Add
`--drive-overrides '{"wall_clock":true}'` to exercise the absolute deadline.

## Competition disturbance bench

Use a frozen competition case with the car at rest and the competition
weights. The drive performs a stationary solve, then runs the exact source
plant on its 1 ms grid. It times three flying laps after crossing the lap
line from rest. On a missing or repeated packet the bridge schedule keeps
advancing and it sends zero throttle when the executable prefix expires.
The bench uses the runtime pose synchronizer and command-time predictor.

```sh
bench=build/mpc_util/mpc_sqp_bench
case=live_runs/cases_prof/competition_000030.case
cpus=0,1,2,3,4,5,6,7
python3 f1tenth_mpc/util/bench_cases.py "$bench" "$case" --drive \
  --cpus "$cpus" --iterations 5 --save /tmp/competition-drive.json
python3 f1tenth_mpc/util/bench_cases.py "$bench" "$case" --tune \
  --cpus "$cpus" --iterations 5 --seeds 11,19 --save /tmp/competition-weights.json
```

The named workloads apply only in the bench. Use `--profiles` to choose
`ideal,batch,640,1280` and `--drive-overrides` to edit their inputs with a JSON
object. Each run records completed lap times, true footprint minimum,
first true contact and first rejected plan with its stage and margin,
packet counts and age, per-solve timing and convergence. `"trace":true`
adds cycle data. `"actuator_delay_ms"` delays actual plant commands.

The deterministic compute load draws each cycle's iteration count from
the specified fraction of full work. Set `"wall_clock":true` to apply that
fraction to the 22 ms cycle budget and measure deadline effects on the
host. Host timings depend on thread placement and load. Pose residuals are
synthetic, and dropped sensor packets leave the simulated bridge connected.
The bench measures geometric corridor contact. It does not simulate
post-contact motion.

For a recorded-packet experiment, export the bridge timing and AMCL anchor
residuals from a full-profile bag. Use the same independent registration as
the state-error report.

```sh
source /opt/ros/jazzy/setup.bash
trajectory=f1tenth_planning/trajectories/competition/raceline.csv
python3 tools/analysis/mpc_batch_trace.py live_runs/ab_odo_1 \
  --trajectory "$trajectory" --world-to-map -.79334 -3.15776 -.000624 \
  --output /tmp/batch-packets.json
MPC_DISTURBANCE='{"packet_trace":"/tmp/batch-packets.json","trace":true}' \
  "$bench" drive "$case" 1250 16 22 .5 > /tmp/batch-drive.json
python3 tools/analysis/mpc_state_error.py /tmp/batch-drive.json --bench \
  --trajectory "$trajectory" --map f1tenth_planning/maps/competition.yaml \
  --output /tmp/batch-drive-score.json
```

The plant advances over the recorded packet spans. The odometry pipeline
updates from synthetic IMU, wheel encoder and steering samples at the
recorded request epochs. The bench delivers the samples and map anchors on
the recorded callback timeline. It loads the recorded MPC parameters and
deducts the measured non-solve overhead from the configured deadline. It
applies the anchor residual from the corresponding recorded
track position. It updates steering and throttle from newly published MPC
plans. The command application tick inside a recorded packet is unobserved,
so the drive places it at the packet boundary with an optional actuator delay.

The recorded-anchor experiment holds the spatial anchor residuals fixed.
It models transport and control feedback to the source plant while AMCL
particle weights and scan association remain outside the loop. Scoring
includes the half-metre state errors and map and corridor clearance. The
[estimator hairpin gate](../../docs/trials.md#estimator-hairpin-gate) checks
the full estimator and controller feedback in batchmode.

Set `"compare_stride":7` with `"trace":true` to run a 120-iteration unbudgeted
comparison from every seventh solve's initial state and carried solver
memory. It records cost, first throttle difference and the convergence flag.
A zero deadline runs the whole drive unbudgeted. `"perfect_state":true`
substitutes source-plant truth at the observed packet epoch and retains the
timing and command predictor.

For a candidate line, export each packet trace with that line, then set
`"trajectory":"path/to/candidate.csv"` in the drive input. Use the same
candidate with `mpc_state_error.py --trajectory` and supply the competition
reference with `--station-reference`. This keeps the gate and section timing
at the same physical stations when candidate arc length changes. Bench plan
thresholds apply to the complete flying laps in the trace.

## QP solver check

```sh
python3 f1tenth_mpc/util/check_qp_reference.py --solver build/mpc_util/mpc_qp_check
```

The script checks deterministic properties of the convex QP against OSQP
(`pip install osqp`).

## State-gap forensics

```sh
python3 tools/analysis/analyze_mpc_state_gaps.py live_runs/RUN --output live_runs/RUN/gaps.json
```

Run the trial summary export first. This aligns each stale diagnostic with the
last state receipt at the recorder, its source stamp, the controller snapshot,
and the first recorded collision or rejected cycle. It marks waits after
supervisor abort separately, and reports callback/synchronization timings.
Recorder receipt and controller callback receipt are independent clocks/events;
callback-entry analysis requires recorded per-message callback-entry timestamps.
