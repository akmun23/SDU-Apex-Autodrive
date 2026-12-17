# Raceline optimizer

Use [Apex Studio](studio.md#optimizer) for the normal workflow: choose a map,
start the search, then export a verified witness for a simulator trial. The CLI
below runs the same optimizer for scripts and headless machines.

## Python setup

Use Linux with Python 3.12, a C++17 compiler and the GEOS C library with
`GEOSPreparedDistance_r`. From the repository root:

```bash
python3.12 -m venv raceline_optimizer/.venv
source raceline_optimizer/.venv/bin/activate
python -m pip install -r raceline_optimizer/requirements.txt
```

## From the command line

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python raceline_optimizer/optimizer_literal_cold.py \
  --map f1tenth_planning/maps/practice.yaml --direction clockwise \
  --output-dir practice-native-run-01 --budget-s 600 --workers 4
```

Use a new private output directory for each run. Supply the actual route direction:
the bundled maps support clockwise; counterclockwise is qualified on Competition.
For a custom map, use `mode: trinary`, `negate: 0`, `occupied_thresh: 0.65`, and `free_thresh`
between 0.05 and 0.25 (0.196 keeps the usual unknown outfield out of free space).
See [preparing a mapped grid](mapping.md#preparing-a-mapped-grid).

`run.jsonl` contains progress and `run-summary.json` contains the best verified
result and stop reason. Only the independent 1 ms native replay verifies a
witness; reported clearance is extra above 50 mm. The elapsed budget includes
build and proof. A forcibly killed process can leave valid witnesses and logs,
but no summary.

## Continue a verified run

Repeat the command with a new output directory and add
`--resume-witness path/to/previous-run/actual-witness.npz`. The optimizer replays
the parent against the same map, route and native build identity, including its
compiler. Keep `run.jsonl` and `pending/` next to that exact parent witness to
let matching unfinished candidates resume. Pending files are not verified
witnesses and can't be passed directly as input or exported. The original files
remain unchanged.

## Controller raceline CSV

```bash
python raceline_optimizer/optimizer_export.py \
  --map f1tenth_planning/maps/practice.yaml --direction clockwise \
  --witness practice-native-run-01/actual-witness.npz \
  --native-cache practice-native-run-01/native-cache --output practice.csv
```

Replace `actual-witness.npz` with the filename reported in the log. The exporter
replays the witness and writes one row per millisecond without smoothing or
overwriting the target. Import the CSV under **Maps & lines**. Replay verifies
the line in the model; a [Unity trial](trials.md#run-a-closed-loop-trial) measures
how the controller follows it.

## Parallel native evaluation

`--workers` caps the total evaluation workers (default 1). The optimizer can
lend one worker to an alternate candidate without stopping the foreground solve.
A verified alternate can replace the current line at a safe boundary.

## Adaptive speed and margin phases

The search can switch from speed to fixed-clock clearance and try other speed
candidates from verified parents. The summary keeps the fastest verified result
and reports a separately verified same-time margin result when available. A
timeout or a branch without further progress does not prove a global minimum.
