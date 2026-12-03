# Practice spatial chain (isolated MVP)

This is a new, explicit source-only entry point. It changes no existing
optimizer options, build, dashboard, or runtime reference. It accepts only the
trusted checkout's Practice map, the exact policy in a full current external
v2 parent binding, the matching witness with its sibling `report.json`, and
the separately retained binding SHA-256. First run the ordinary independent
validator and explicitly seal the starting parent with PR15's trusted
`spatial_producer.py seal` flow. Do not compute a new hash from an unverified
binding in order to get past a rejection.

```sh
python3 raceline_optimizer/spatial_chain.py \
  --witness /offline/parent/witness.npz --binding /offline/approved.json \
  --binding-sha256 '<independent seal SHA-256>' --minimum 191 \
  --output /offline/practice-chain --jobs-per-run 2
```

Add the same sealed `--rear-slip-limit` if one was used. Resume with
`--resume` and the same original pin, policy and minimum. `--jobs-per-run`
is a yield quota, not a way to increase the total budget. Six turns maximum,
stop after four consecutive rejected/no-gain turns, at the count floor or
when breadth is exhausted. A new accepted count resets shortening depth;
same-count improvements do not. Existing `drop`, `dense`, and `settled`
scouts are the only conversion arms. The first turn always tries shortening.
The 65 CPU s / 85 wall s portfolio limits are cooperative, not hard process
preemption; shorter solves have an 8 CPU s and 12 iteration budget. A same-time
change must add at least 0.25 mm to independently measured clearance slack.
No gain is classified as a speed result.

Every promotion requires the separate outer replay, then the existing
create-only seal for that independently certified child and an exact
comparison with the original native/source gate. This is not a fallback for
failed validation or a corrupt parent. Chronological files are create-only,
hash-linked and checked from the external anchor; on resume, the root and every
committed proposal are replayed again using the real certifier. A local hash chain
is not externally signed; it is not evidence that a locally rewritten
campaign executed a specific schedule. Keep the original external seal and
the trusted checkout unchanged throughout.

One interrupted turn may restart in a separate attempt folder. The prototype
does not recover terminal-but-uncommitted producer work from an interrupted
run; it does not rerun committed turns. The extra audit replays are
intentional. The older dashboard has no view of this experimental campaign.

## Failure-aware recovery (explicit Practice opt-in)

Append `--adaptive` to the same entry point when starting a **fresh** external
pin/campaign. Resume with the exact same flag, pin and campaign options. An
optional `--jobs-per-run 6` allows the entire bounded plan to run in one
invocation without choosing individual attempts. The pre-existing plan remains
the default. No gate, MPC/controller settings or runtime file changes.

The adaptive plan chooses a short, exact-packet drop scout first. A large
dynamics or recursive-pose error at the unchanged independent 1 ms check
triggers a distinct plant-settled start; it is not misclassified as a wall-only
failure. A rear-slip-only failure may try a distinct dense seed under the same
cap. A local wall-only failure can trigger one exact prefix-cut repair only if
other source checks are clean enough, missing literal ticks are measured, and the
source seed is exactly the rejected, independently replayed archive. This is
only an initializer; it never becomes a usable line on that evidence alone.
If the local route is spent, the policy can explore a same-time portfolio or
an untried shorter duration/method. Repeat identities are disallowed for the
same exact parent; a distinct independently accepted parent may be explored again.

The advertised limits are cooperative: coarse-drop 5 CPU s/10 iterations,
dense 6/12, settled 8/14, and measured cut repair 10/18; at most 32 planned
shorter-solve CPU seconds and two four-arm geometry portfolios (38 CPU s,
55 wall s each) over six logical turns. Each interrupted producer with *no*
complete, recorded result can be restarted once with its original component
limits (worst configured total twice the logical allocations). Validation and
checkpoint overhead are outside solver budgets; use external process limits
if hard preemption is necessary. A lack of improvement does not prove a global
minimum. Output distinguishes the requested count floor, turn budget,
route/component budget, and a yield quota. No finite global lower bound is
computed by this chain.

Each adaptive attempt writes an immutable intent linked to the preceding
journal head before production, then a checkpoint only after validating the
completed producer report or portfolio receipt, exact seed, and artifact
hashes. A naked or best-iterate NPZ is not a terminal checkpoint. A committed
turn is revalidated and never reruns its solver. A finished checkpoint can
resume with a fresh independent 1 ms replay in a second bounded review slot
even if a certificate or seal was partially written. A producer which finished
only on disk just before the ready marker may still need the single allowed
new attempt; orphan files are diagnostic only. Local hashes require a trusted
workspace and do not replace the independently retained original seal.

Default nonadaptive scheduling is unchanged for new campaigns. Existing
campaigns hash the chain code even when adaptive routing was disabled, so
resume a prior-version workspace with its original immutable checkout. The
updated entry point intentionally does not migrate or reseal old workspaces.
