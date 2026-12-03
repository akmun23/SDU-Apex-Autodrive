# Unattended Practice optimization

The local dashboard can start an offline warm search from an independently checked
Practice raceline. Once configured, press **Start** once. The browser does not
dispatch individual attempts and can be closed while the host and worker remain
running. The dashboard can be reopened against the same session.

This mode does not move a live raceline, run IROS, or validate Unity or hardware
performance. It uses the repository's certified Practice strategies: shorter
command-sequence scouts, alternate initialization, same-time geometry search,
and one targeted recovery when the independent replay supports it. The newer
experimental free-timing solver is not connected to this mode yet. A supported
policy reaching its exploration limit is not a proof of global optimality.
The search runs one native solver at a time; it does not claim optimal use of all
CPU cores or enable research-only accelerators implicitly.

## Set up once

Run from the root of your trusted checkout using the optimizer's Python
environment. The session, source witness, report and binding must stay on the
same computer; keep sources, compiler and selected native libraries unchanged
throughout a run. Use fresh private directories outside the checkout for
working files. To independently validate and seal a new warm source witness,
follow [the Practice sealing example](README.md#experimental-same-time-spatial-proposer-opt-in).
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

## Running and resuming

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
