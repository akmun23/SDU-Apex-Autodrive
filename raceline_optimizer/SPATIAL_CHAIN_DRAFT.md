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
