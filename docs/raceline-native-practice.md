# Native Practice cold optimizer

Run this Linux optimizer from Apex Studio or the command line. By default it starts from the supplied ROS map alone. Only clockwise routes have been qualified.

## Python setup

Install Python 3.12 with `venv`, a C++17 `g++` and the system GEOS C library with
`GEOSPreparedDistance_r`. From the repository root, create the environment Apex Studio uses.

```bash
python3.12 -m venv raceline_optimizer/.venv
source raceline_optimizer/.venv/bin/activate
python -m pip install -r raceline_optimizer/requirements.txt
```

Each run builds the native plant in its own output directory. Keep that directory private.

## From Studio

Launch `./apex` and open **Optimizer**. Choose a map, a time budget and 1–16 evaluation workers.
Start with **Map only**, a verified witness or an imported NPZ. **Start search** runs the command as a Studio job.
Reopen a run under **Search runs** to inspect candidates, download witnesses or **Continue from best**.
See the [Studio guide](studio.md#optimizer) for replay and recovery details.

## From the command line

Activate the optimizer Python environment and run this command from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python raceline_optimizer/optimizer_literal_cold.py \
  --map f1tenth_planning/maps/practice.yaml \
  --direction clockwise \
  --output-dir practice-native-run-01 \
  --budget-s 600
```

Choose an unused output directory for each run. Logs report actual validated lap time, extra wall clearance above 50 mm, and the witness filename. A witness supplies input to a fresh independent 1 ms native replay. It provides neither an attestation nor a controller export. Proposals and close-but-unverified candidates do not replace the last verified line. A timed-out candidate is not evidence that the target is impossible.

The cloud release check derived a 4.867 s lap from the tracked Practice map in one autonomous run, with +0.98 mm above the 50 mm wall requirement. The proof completed after 582 s including native compilation. A separate fresh replay reproduced the full trajectory exactly. This is a result on Practice, not a guarantee of other maps, timing, or a global minimum.

## Continue a verified run

Rerun the same command with an unused output directory and add
`--resume-witness practice-native-run-01/practice-orbit-4815.npz` (use the actual
filename from your earlier run). The optimizer independently replays the
baseline before accepting it. Resume requires the same map, directed route,
and native build identity, including compiler; use the same setup that wrote
the witness. The original witness is never modified.

`run.jsonl` records progress, and `run-summary.json` records the best verified
result and stop reason when the process exits normally or handles an error.
The time budget is elapsed seconds for the whole run, including build and
replay, with a final proof reserve. A killed process may have a progress log
and complete witnesses but no final summary.

## Parallel native evaluation

Add `--workers 4` to parallelize prefix and Jacobian evaluation inside each
candidate. The default remains one worker; the optimizer still evaluates one
candidate at a time and the independent physical replay is unchanged. For
repeatable throughput comparisons, use the same map, starting witness, budget,
build and BLAS thread settings. Do not expect identical total search outcomes
under a wall-clock budget, even with identical candidate arithmetic.
