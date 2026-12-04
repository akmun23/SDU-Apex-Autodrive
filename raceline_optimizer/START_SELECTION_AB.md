# Start-line selection A/B (Practice, source-only research)

This tool compares two ways to choose start lines for the same-time spatial stage.
It starts from a certified Practice witness, writes only to a new folder outside the
repository, and does not promote a line, edit a reference, touch the dashboard or
claim anything about Unity. A faster proxy lap is not a faster verified lap.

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

`spatial_producer_geometry.scout` takes an optional nonnegative `extra_cost`
(default off; the existing lines are bit-identical). `start_diversity.apex_lines`
uses it to keep the apex of one corner (curvature-weighted centroid) at a chosen
station while the same descent restores clearance. `start_diversity.select_distinct`
picks the four lines whose lateral offsets from the parent differ most at the same
stations. Speed profiles come from the generator's own `vel`, and `initializer`
maps each line's geometry and clock to the 25 ms command grid, so geometry and speed
both change per line. Search and comparison use track stations; the 25 ms packets
appear only in playback and the unchanged independent validation.

A: the plan's four lines. B: the same four plus apex lines at +-0.2 m and +-0.4 m
from the unpinned apex at the sharpest corner away from the seam; four are chosen.
The slot scales are the plan's in both arms, so only the choice of lines differs.

## Run

```sh
repo="$PWD"                       # a clean checkout of this branch
work="$(mktemp -d "$(dirname "$repo")/sdu-diverse-starts.XXXXXX")"
PY=raceline_optimizer/.venv/bin/python
$PY raceline_optimizer/command_ocp.py \
  --command-seed f1tenth_planning/trajectories/practice/witness.npz \
  --map f1tenth_planning/maps/practice.pgm --output "$work/parent" --margin .05 --validate-only
$PY raceline_optimizer/start_selection_ab.py --parent "$work/parent" \
  --map f1tenth_planning/maps/practice.pgm --output "$work/ab" \
  --arms A B --shorten --control --reach
```

The tool refuses to start (and stops between stages) while a process named
Unity, AutoDRIVE or RoboRacer, or any docker container, is running. Run it on the
Performance power profile.

Per arm it reports: time to build the lines, applied separation (smallest and
largest pair, and the largest set of lines at least 2, 10 and 20 mm apart), time to
the first independently validated candidate, validated clearance, and best verified
lap. `--shorten` sends each line's last projected witness through the one-packet-
shorter solve that the autonomous search's scouts use (12 iterations, 8 CPU s) and
the same independent certification. `--control` runs the search's own `drop` and
`dense` scouts from the parent. Both arms and the control use `certify_witness` for
the verdict.

The rigid placement stage of `run_spatial_proposer` runs after a winning line in both
arms. Clearance is the minimum 1 ms footprint slack of the validated candidate,
reported apart from lap time; the parent has 0.036 mm.
