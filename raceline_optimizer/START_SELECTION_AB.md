# Start-line selection A/B (Practice, source-only research)

This tool compares two ways to choose start lines for the same-time spatial stage.
It independently replays one Practice witness before comparing lines. Experimental
inputs, replay artifacts and results are written to a new private folder outside
the repository. The unmodified certifier may create its normal native build
cache in the checkout after preflight. There is no promotion, reference editing,
dashboard update or Unity result. A faster proxy lap is not a faster verified lap.

## Where the search loses variation

| Step | Code | What happens |
|---|---|---|
| Plan | `spatial_producer_portfolio.diversify` | Four starts: neutral, multiwall, two wall-focused. |
| Generate | `spatial_producer_geometry.scout` | Coordinate descent on a proxy lap time. Different starts relax to the same optimum (proxy within 20 ms, clearance near the 18 mm reserve). |
| Apply | `spatial_producer.run_spatial_proposer` via `initializer(..., scale, ...)` | Only 6 to 11 % of each scouted offset goes to the solver, so the lines it sees lie 4 to 17 mm apart although the scouted lines differ by up to 214 mm. |
| Project | `spatial_producer_projection.project` | One shot, 15 Gauss-Newton iterations. It follows about 17 mm of a requested 61 mm offset; at 121 mm it stops at a defect of 2.7e-2. |
| Rank | `spatial_producer_portfolio.select_portfolio` | Lines within 2 mm of each other are duplicates. Alternatives that are not a clearance winner never seed a later search. |
| Shorten | `autonomous_search.solve_one` | Every scout (`drop`, `dense`, `settled`) starts from `incumbent['witness']`, so the shorter-lap search has one geometry. |

`--reach` prints the projection numbers; `result.json` of each arm holds the full-
and applied-strength separations and proxies.

## The change (arm B)

Production `spatial_producer_geometry.scout` is unchanged.
`start_diversity.apex_lines` uses a separate research-only fork of its sweep with
a nonnegative penalty to keep the apex of one corner (curvature-weighted centroid) at a chosen
station while the same descent restores clearance. `start_diversity.select_distinct`
picks the four lines whose lateral offsets from the parent differ most at the same
stations. Speed profiles come from the generator's own `vel`, and `initializer`
maps each line's geometry and clock to the 25 ms command grid, so geometry and speed
both change per line. Search and comparison use track stations; the 25 ms packets
appear only in playback and the unchanged independent validation.

A: the plan's four lines. B: the same four plus apex lines at +-0.2 m and +-0.4 m
from the unpinned apex at the sharpest corner away from the seam. B makes a
greedy, anchored max-min choice on **unscaled** station profiles, not an optimal
choice on applied offsets. The original slot scales are used in each arm; the
report distinguishes raw diversity from the diversity after scaling.

## Run

```sh
repo="$PWD"  # trusted checkout, dependencies and native cache
work="$(mktemp -d "$(dirname "$repo")/sdu-diverse-starts.XXXXXX")"
PY=raceline_optimizer/.venv/bin/python
"$PY" -B raceline_optimizer/start_selection_ab.py \
  --parent f1tenth_planning/trajectories/practice \
  --map f1tenth_planning/maps/practice.pgm --output "$work/ab" \
  --arms A B --shorten --control --reach
```

The parent folder supplies `witness.npz` only. Old reports and traces are never
trusted or used. The tool freezes the exact witness plus the Practice raster and
YAML bytes into its own output. Stock `certify_witness` must pass fresh 50 mm
source-model validation with the same held commands and reset-free 1 ms replay
before any arm runs; that baseline replay is not part of either arm's timing.
The report binds the exact copies to the current source model, not to the
compiler identity stored in an older archive. Same-duration diversity uses only
replay traces that still match their recorded witness, report and trace hashes. Use the same checkout and host
conditions when comparing times.

The tool checks local process names and the conventional local Docker Unix
sockets before work and at stages, with additional checks in cooperative loops.
This covers the system socket (`/run/docker.sock`, including the usual
`/var/run` alias) and the current user's rootless `/run/user/<uid>/docker.sock`.
Each distinct present socket must have the expected owner and report no running
containers. An active matching process/container, no recognized socket, or a
failed check aborts; ambient Docker contexts are not used. These are
sampled checks, not a reservation of the host or a continuous guarantee. The
optional one-packet solves do not use Unity or ROS.

Per arm the report separates same-duration validated counts, clearance, diversity
and first-valid time from shorter-lap validated counts, clearance and first-valid
time. `best_lap_s` is the minimum over both classes. `--shorten` tests a dense
one-packet-shorter start from each last projected witness under a fixed research
scout policy (12 iterations, 8 CPU s). `--control` tests `drop` and `dense` from
the parent; it does not exhaust all shortening methods. The times include the
sampled local host checks. A proxy time or an interrupted solve is not an
independently validated lap. Rigid placement is also independently replayed and
does not promote a candidate.
