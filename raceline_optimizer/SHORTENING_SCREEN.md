# Practice shortening screen (research only)

The standalone screen compares raw 191-hold initializations prepared from one
to four separately sealed 192-hold Practice witnesses. The screen does not run
IPOPT, optimize a candidate, replace a starting witness, or write a reference
to the runtime. No other map, time/count, or controller is implied.

## Bootstrap

Independently replay each original 192-hold Practice witness using the same
trusted immutable checkout/dependencies and true policy. Then seal the
fresh result using the existing explicit sealer. Retain the SHA printed by
the sealer separately. Do not invent a hash from an unverified binding or
re-use old pins with different source or native gate bytes. Example from the
repository root, writing to a new directory outside the checkout:

```bash
python raceline_optimizer/command_ocp.py --command-seed /input/parent.npz \
  --map f1tenth_planning/maps/practice.pgm --output /scratch/parent-a \
  --validate-only --workers 1 --margin .05
python raceline_optimizer/spatial_producer.py seal \
  --witness /scratch/parent-a/witness.npz --report /scratch/parent-a/report.json \
  --map f1tenth_planning/maps/practice.pgm --margin .05 --output /scratch/parent-a.json

python raceline_optimizer/shortening_screen.py \
  --parent /scratch/parent-a/witness.npz /scratch/parent-a.json SEAL_SHA256 \
  --output /scratch/practice-screen --records-per-run 3
```

Repeat the last command with `--resume` and the same inputs to continue.
An optional `--rear-slip-limit` must exactly match all sealed parents and
is checked by the existing verifier, not relaxed. Repeat `--parent WITNESS
BINDING SHA256` for several starts. Make a separate workspace for any
changed input/report/code or policy. This is a local trusted evidence
workspace: do not hand-edit or re-hash ledgers. Every completed record
binds exact prepared arrays, report, replay trace and immutable plan.
On resume, each completed payload is independently replayed again in temporary
scratch; the normalized report and every dense trace byte must reproduce before
its immutable record is reused. Old artifacts are not changed. An interrupted
unpublished record may be prepared in a fresh directory. A corrupt or forged
completed record is rejected, never reclassified. No solver is started. `--records-per-run`
is administrative work slicing only. Exit 130 is interruption, and not
physical failure or convergence.

## Read the ranking

One local minimum bridge (the stock packet-drop selector) is retained as a
control for each parent. Additional representatives are chosen from four
quarters of the true dense physical arc; their chosen stations are separated
by at least 12% of the lap arc, including across the seam. This is a bounded
heuristic, not exhaustive evaluation of all packet holes. Candidate identity
includes exact typed state/held control bytes, policy, source, map and time
grid. Two different archives that prepare the same exact payload are rejected;
physically nearby but byte-distinct payloads are not declared identical.

Each candidate uses the stock independent fixed-control replay, no resets,
25 ms held packets and every literal 1 ms footprint sample. The record
distinguishes commanded-sample maximum deviation, terminal deviation, true
physical start-to-end seam, native independent closure/periodicity defects,
literal wall minimum, full violating tick count and integrated deficit below
the production wall acceptance threshold. The source certificate's verdict
is distinct from research category and from true global optimality.
Rankings prefer source passes, then screen-closure-safe wall failures under
matched slip policy, then literal-wall-safe results that still fail closure,
then other failures. Within a category they use Pareto dominance and
deterministically break ties by lower full-path deviation, terminal seam,
higher wall reserve, lower deficit and local defect. Even a high-ranked
wall-safe result can have gross closure error and is **not** authorized for
automatic promotion or an extra solve. No Unity/MPC claim.
