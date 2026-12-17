# Native Practice cold optimizer

Run this Linux optimizer from Apex Studio or the command line. By default it starts from the supplied ROS map alone. Clockwise routes are qualified on every repository map; counterclockwise only on Competition (`--direction counterclockwise`). Repository maps are Practice, Competition (IROS) and ICRA 2026; a map of your own needs `occupied_thresh: 0.65`, `negate: 0` and a `free_thresh` from 0.05 to 0.25. Use 0.196 when the map has unknown outfield cells, which keeps them out of free space. [Mapping a track](mapping.md#preparing-a-mapped-grid) produces such a map.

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

Choose an unused output directory for each run. Logs report actual validated lap time, extra wall clearance above 50 mm, and the witness filename. A witness supplies input to a fresh independent 1 ms native replay. It provides no attestation. Proposals and close-but-unverified candidates do not replace the last verified line. A timed-out candidate is not evidence that the target is impossible.

The cloud release check derived a 4.867 s lap from the tracked Practice map in one autonomous run, with +0.98 mm above the 50 mm wall requirement. The proof completed after 582 s including native compilation. A separate fresh replay reproduced the full trajectory exactly. This is a result on Practice, not a guarantee of other maps, timing, or a global minimum.

## Continue a verified run

Rerun the same command with an unused output directory and add
`--resume-witness practice-native-run-01/practice-orbit-4815.npz` (use the actual
filename from your earlier run). The optimizer independently replays the
baseline before accepting it. Resume requires the same map, directed route,
and native build identity, including compiler; use the same setup that wrote
the witness. The original witness is never modified.


If a speed or iterative margin candidate in the alternate search runs out of
budget, the optimizer may also save its last accepted numerical state under
`pending/`. To continue that candidate, leave
`pending/` and `run.jsonl` alongside the exact verified **parent** witness from
the previous run, then pass that witness to `--resume-witness` with a new output
directory. Its trace hash must match the `parent` in the candidate's
`pending_saved` (speed) or `margin_pending_saved` event. A similarly fast alternative with a different trace is not the same
parent. After fresh parent replay the optimizer checks the draft identity and
tries matching pending work before ordinary cuts. It rebuilds the numerical
solver from the draft, not the original solver's exact internal state.

A `.pending.npz` file is never a verified witness and cannot be exported or
passed as `--resume-witness`. Missing or incompatible drafts are ignored.

`run.jsonl` records progress, and `run-summary.json` records the best verified
result and stop reason when the process exits normally or handles an error.
At the fastest verified lap time, `best` points to the widest independently
verified witness, if a better same-time margin was found.
The time budget is elapsed seconds for the whole run, including build and
replay, with a final proof reserve. A killed process may have a progress log
and complete witnesses but no final summary.

## Controller raceline CSV

`optimizer_export.py` replays a witness afresh and writes one row per 1 ms tick of the
verified lap to a new CSV (`s_m, x_m, y_m, psi_rad, kappa_radpm, body_forward_speed_mps,
acceleration_mps2, d_left_m, d_right_m`). It uses the map, route and native build that wrote the
witness and refuses any other, and it never replaces an existing file. The trace is not smoothed.
Heading and curvature come from neighbouring trace points, acceleration from the speed samples
and the side distances from the map.

```bash
python raceline_optimizer/optimizer_export.py \
  --map f1tenth_planning/maps/practice.yaml --direction clockwise \
  --witness practice-native-run-01/practice-orbit-4815.npz \
  --native-cache practice-native-run-01/native-cache \
  --output practice-4815.csv
```

The CSV is the same format that Studio lists under **Maps & lines**. Passing the replay does not show
that the controller tracks the line: run a Simulator trial.

## Parallel native evaluation

Add `--workers 4` to give the optimizer four native evaluation workers in
total. The default remains one worker. With more than one, the optimizer can
lend one worker to an independent margin candidate, or to a 40 ms direct cut
when an eligible 80 ms cut is still far from proof. Both direct cuts start
from the same verified parent. The 80 ms solve keeps running if the 40 ms cut
qualifies. While the 80 ms projection is still live, the alternate lane can
try 2 ms cuts from its most recent independently verified witness. A clear
numerical stall before proof or repair can trigger a 1 ms cut from the same
parent. A timeout or inconclusive proof/repair does not trigger that fallback.
The fastest alternate replaces the foreground parent only
at a safe boundary. All attempts share the original run budget; a deadline
can save their separate unverified drafts. For
repeatable comparisons, use the same map, starting witness, budget, build and
BLAS thread settings.

## Adaptive speed and margin phases

On clockwise Practice, a stalled one-tick cut enters fixed-clock clearance
search before retrying speed. Each verified gain becomes the next clearance
starting point, within the remaining run budget. If an attempt stalls or
times out, the search tries a smaller clearance increment when there is time.
If the smallest tested increment resolves without an improvement, at most
one speed probe is tried from each verified parent. A timed-out margin
attempt is not treated as a plateau. The 50 mm requirement and independent
replay are unchanged. Each accepted margin candidate is separately verified
and stored without replacing the speed witness. See
`best_same_time_margin` in the summary for the best separately saved
margin candidate at the fastest clock, when one was verified.

A native operation may delay a phase transition, and running out of
candidate ideas may end the search early. A stopped branch is not proof
of a minimum lap time. This mode does not pick slower laps by a weighted
time/clearance trade-off.

When resuming with less than 145 seconds remaining
after input verification, the first attempt subtracts just 1 ms. This
Practice continuation heuristic reserves time for other schedules and
margin work rather than immediately attempting a larger cut. Longer
resumes and cold starts use the usual first target.

When the primary speed path reaches a candidate whose local
transitions pass but the independent replay rejects the recursive seam,
it can try a short correction using the full unreset 1 ms trajectory if
time remains. The correction retains the literal lap clock. It does not
change any proof tolerance or track requirement; a corrected candidate
has to pass the same independent verification before it becomes the next
speed witness. Compare the measured wall margin with the prior line, as
closure correction can change the margin even while improving lap time.
