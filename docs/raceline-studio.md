# Raceline Studio

On an Ubuntu graphical desktop, [install the optimizer dependencies](raceline-optimization.md#python-setup)
and run `./raceline-studio` from the checkout. Install the Tk bindings for
the Python interpreter you use (typically `python3-tk`). The launcher uses
`raceline_optimizer/.venv` if present, or `python3` on PATH. Set `RACELINE_PYTHON`
to an absolute executable to override it. Use `./raceline-studio --check`
to check dependencies and the display without loading a solver.

## Optimize a raceline

1. In **Workspace**, choose an existing folder outside the checkout and
   select **Enable optimizer**. Studio keeps the run catalog and results in
   `optimizer-v3/` in that project. Browsing alone opens files for inspection.
2. In **Map & setup**, select **Preview bundled Practice map**. For a custom map, use **Preview map** on a pair in Workspace or choose the
   PGM image and ROS YAML directly. Select the route and direction. If you have
   a native command-witness NPZ, you can select it as a seed. Raceline CSVs are
   for playback comparison. The bundled Practice and Competition maps work like
   a custom map; choose the driving direction the reference raceline uses.
3. Select **Prepare inputs** to save that revision. Studio opens **Run**, where
   **Start** launches the offline optimizer. **Pause** requests a checkpoint, and
   **Resume** uses the saved revision. A source-model lap shown here is separate
   from lap times measured in Unity.

Closing Studio leaves an active worker running. To reopen its catalog, enable
the optimizer for the same project again or launch with
`./raceline-studio --state-dir /absolute/path/to/optimizer-v3`. Reopen the app
to bind to a different project catalog. After an optimizer upgrade, prepare a
new revision. A saved command-witness NPZ can seed the new run.

Use `./raceline-studio --preview` for maps, bags and trial tools without run controls,
or `./raceline-studio --workspace-summary /path/to/project` to list files in a terminal.
Use the [trial runner](trials.md) to start Unity or record new data.

## Workspace folders

Create only the folders you need. **Refresh** picks up new files and replacements.
Map YAML must point to the matching image filename, for example `image: circuit.pgm`.

| Folder | Studio reads |
| --- | --- |
| `maps/` | Matching basename PGM and YAML or YML pairs |
| `replays/` | Finalized MCAP and SQLite recordings. Open MCAP directly here and SQLite from **Bag replay** |
| `racelines/accepted/`, `racelines/candidates/` | CSV inventory |
| `jobs/`, `reports/` | JSON inventory |

## Replay a recording

Open a finalized MCAP, ROS 2 SQLite `.db3` file, or bag folder in **Bag replay**.
MCAP supports uncompressed and single-frame Zstandard chunks. On Ubuntu,
Zstandard uses the system `libzstd1`. SQLite bags require SQLite 3.37 or
newer and finalized files without sidecars. Split recordings may contain up
to 16 homogeneous parts. The importer accepts up to 1 GiB of stored data
and two million messages.

Select a topic to inspect recorded samples on the recorder timeline. Odometry
includes planar speed from its recorded twist. Recorded lap topics show the
values logged by the simulator. The replay uses the most recent sample at or
before the playhead time and shows its age.

To compare a pose path, open a reference such as the
[Practice raceline](../f1tenth_planning/trajectories/practice/raceline.csv) using
**Open raceline CSV…**. Select the pose frame and **Confirm same frame** after
checking axes, origin, scale and vehicle reference point. The CSV begins with
`s_m,x_m,y_m` and uses metres. RMS, P95 and maximum summarize nearest-segment
distance over up to 256 retained poses in that frame. **Seek to worst** jumps to
the largest sampled distance.

## Plan a sweep or read a saved trial

- **Trial tools → Prepare & sweep** previews up to 16 Practice cases including
  the baseline. Select the bundled reference, the default or custom ROS MPC
  weights, up to two axes and the timing profile. Cases are deduplicated at
  the controller's float32 precision. The tab leaves Unity, MPC settings and
  output files untouched. Run a sweep with the [trial tools](trials.md).
- **Trial tools → Saved report** opens a Practice `run_manifest.json` and v4
  `report.json` from [trial analysis](../tools/analysis/summarize_trial.py).
  It displays the recorded laps and available publication statistics. Reference
  hashes help catch mismatched reports. Use **Bag replay** separately to
  inspect the original recording.
