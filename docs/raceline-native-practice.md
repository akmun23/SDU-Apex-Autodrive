# Native Practice cold optimizer

An opt-in, standalone Linux optimizer command. It starts from the supplied ROS map and never reads a prior raceline or witness. Only clockwise routes have been qualified. The existing optimizer, MPC, Studio, and Unity defaults remain unchanged.

Requirements: the pinned Python dependencies in `raceline_optimizer/requirements.txt`, a C++17 `g++`, and the system GEOS C library with `GEOSPreparedDistance_r`. The first run builds the existing native plant into its new output directory. Keep that directory private.

From the repo root, after activating the optimizer Python environment:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python raceline_optimizer/optimizer_literal_cold.py \
  --map f1tenth_planning/maps/practice.yaml \
  --direction clockwise \
  --output-dir practice-native-run-01 \
  --budget-s 600
```

Choose a new output directory for each run. Logs report actual validated lap time, extra wall clearance above 50 mm, and the witness filename. A witness is input to a fresh independent 1 ms native replay, not an attestation or a controller export. Proposals and close-but-unverified candidates do not replace the last verified line. A timed-out candidate is not evidence that the target is impossible.

The cloud release check derived a 4.867 s lap from the tracked Practice map in one autonomous run, with +0.98 mm above the 50 mm wall requirement. The proof completed after 582 s including native compilation. A separate fresh replay reproduced the full trajectory exactly. This is a result on Practice, not a guarantee of other maps, timing, or a global minimum.
