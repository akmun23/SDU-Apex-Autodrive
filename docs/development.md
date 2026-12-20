# Development

Use the [workflow guide](workflows.md) to start Studio, search or run a trial.

## Build and test

From the checkout on a ROS 2 Humble host:

```bash
source /opt/ros/humble/setup.bash
colcon build --merge-install --packages-up-to f1tenth_control f1tenth_localization f1tenth_mpc \
  --cmake-args -DBUILD_GPU_AMCL=OFF
colcon test --packages-select f1tenth_control f1tenth_localization f1tenth_mpc
colcon test-result --verbose
```

The CPU build includes mapping, odometry and MPC checks. Enable CUDA AMCL to
run the full competition graph. The default x86-64 MPC build uses x86-64-v3.
Set `SDU_APEX_MPC_NATIVE_TUNING=ON` to tune for the build CPU and
`SDU_APEX_MPC_LTO` to control link-time optimization.
`SDU_APEX_MPC_HORIZON` sets the number of 25 ms stages at compile time.

From the repository root, activate the [optimizer environment](workflows.md#start-studio)
and run the Python and Node.js checks.

```bash
python -m pytest raceline_optimizer/tests apex_studio/tests f1tenth_planning/test sdu_apex_autodrive/test docs
node --test apex_studio/web/tests/*.test.mjs
python3 sdu_apex_autodrive/verify_runtime_topic_policy.py
```

The [CI workflow](../.github/workflows/ci.yml) runs the CPU build, optimizer
and host tool tests, topic policy checks and Apex Studio server and web tests.

## Frozen MPC benchmarks

Build the tools from the configured MPC build directory:

```bash
cmake --build build/f1tenth_mpc --target mpc_export_case mpc_sqp_bench mpc_qp_check plant_derivative_bench -j4
```

Set `capture_source_benchmark: true` in a trial's MPC YAML overlay, then decode
the recorded run using `apex_studio/analysis/summarize_trial.py RUN --keep-export RUN/analysis`.
Use the emitted diagnostic rows to export frozen problems:

```bash
python3 f1tenth_mpc/util/export_cases.py \
  --exporter build/f1tenth_mpc/mpc_export_case \
  --output live_runs/cases \
  --source practice:RUN/analysis/diag.jsonl:f1tenth_planning/trajectories/practice/raceline.csv
```

Regenerate cases if the controller problem layout changes. To measure a frozen
solve or run 300 controller cycles on the source plant, set `case_file` to an
exported case:

```bash
build/f1tenth_mpc/mpc_sqp_bench solve "$case_file" 4 0.5
build/f1tenth_mpc/mpc_sqp_bench drive "$case_file" 300 4 22 0.5
python3 f1tenth_mpc/util/bench_cases.py build/f1tenth_mpc/mpc_sqp_bench "$(dirname "$case_file")" --repeats 9
```

Keep inputs and CPU placement identical for comparisons. `MPC_OVERRIDE` applies
comma-separated weight and margin overrides, and `MPC_THREADS` sets the Jacobian
worker count. Use `--compare` or `--quality` with a saved baseline to compare
timing or solution quality. The saved baseline must contain exactly the same
case names. For QP parity, install `osqp==1.0.4` and run
`python3 f1tenth_mpc/util/check_qp_reference.py --solver build/f1tenth_mpc/mpc_qp_check`.

### Competition disturbance bench

Supply a frozen standing-start competition case to
[bench_cases.py](../f1tenth_mpc/util/bench_cases.py). Use `--drive` for repeated
source-plant runs, `--tune` for weight comparisons, and `--profiles` to
choose `ideal,batch,640,1280`. Keep seeds paired across comparisons. Set
`--drive-overrides '{"wall_clock":true}'` to apply the actual cycle deadline.
Compare paired timing and clearance in the bench, then evaluate candidate
weights on [Unity trials](workflows.md#run-a-closed-loop-trial).

## State-error replay

For frozen odometry comparisons, build `unity_source_plant_eval`
and use [compare_mpc_state_to_recorded_truth.py](../apex_studio/analysis/compare_mpc_state_to_recorded_truth.py)
with the reference, map, fitted world-to-map transform and plant library.
Analyze the run in Studio or use `summarize_trial.py RUN --keep-export RUN/analysis`.
The scorer reuses either complete report/diagnostics pair, preferring the
explicit export when both exist. For the IROS estimator gate, score the ten
flying laps from each of two separate 11-lap batch trials:

```bash
python3 apex_studio/analysis/compare_mpc_state_to_recorded_truth.py RUN1 RUN2 \
  --trajectory f1tenth_planning/trajectories/competition/raceline.csv \
  --hairpin-gate --output /tmp/iros-hairpin-gate.json
```

The scorer applies the configured 14–20.5 m window and clearance criteria; use
the report to distinguish a failed check from missing lap or state evidence.

For a SQLite trial, analyze it in Studio (or export `RUN/analysis` with
`summarize_trial.py`), then run
[inspect_sqlite_state_gaps.py](../apex_studio/analysis/inspect_sqlite_state_gaps.py)
with `RUN` to compare recorded state receipts with what MPC consumed. This
inspector does not accept MCAP; use the standard trial report for MCAP.
