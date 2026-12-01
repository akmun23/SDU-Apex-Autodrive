#!/usr/bin/env python3
"""Run the GUI-mode transport experiment for several settings and compare them.

    tools/analysis/gui_load_study.py run SPEC.json      # runs what is missing, appends results
    tools/analysis/gui_load_study.py report SPEC.json   # one table

SPEC.json:
    {"name": "load1", "seconds": 60, "repeats": 2, "image": "sdu-apex-autodrive:gui-test",
     "arms": [{"name": "base"},
              {"name": "omp_passive", "env": {"OMP_WAIT_POLICY": "passive", "GOMP_SPINCOUNT": "0"}},
              {"name": "amcl1000", "amcl_particles": 1000}]}
Every run is a fresh Unity player on a private display that connects by itself (no operator).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def results_path(spec):
    return ROOT / "live_runs" / "gui_load_studies" / spec["name"] / "results.jsonl"


def load(spec):
    path = results_path(spec)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def amcl_override(spec, arm, directory: Path):
    particles = arm.get("amcl_particles")
    if not particles:
        return None
    text = (ROOT / "f1tenth_localization/config/gpu_amcl_cpp_params.yaml").read_text()
    text = re.sub(r"(\n\s*num_particles:\s*)\d+", rf"\g<1>{particles}", text)
    text = re.sub(r"(\n\s*min_particles:\s*)\d+", rf"\g<1>{max(100, particles // 2)}", text)
    text = re.sub(r"(\n\s*max_particles:\s*)\d+", rf"\g<1>{particles}", text)
    path = directory / f"amcl_{arm['name']}.yaml"
    path.write_text(text)
    return path


def run_one(spec, arm, index):
    label = f"{spec['name']}_{arm['name']}_{index}"
    env = dict(os.environ, SDU_APEX_GUI_VIRTUAL="1", SDU_APEX_GUI_AUTOCONNECT="1",
               SDU_APEX_IMAGE=spec.get("image", "sdu-apex-autodrive:competition"))
    env.update({k: str(v) for k, v in arm.get("env", {}).items()})
    directory = results_path(spec).parent
    directory.mkdir(parents=True, exist_ok=True)
    override = amcl_override(spec, arm, directory)
    if override:
        env["SDU_APEX_AMCL_CONFIG_OVERRIDE"] = str(override)
    subprocess.run([str(ROOT / "tools/analysis/gui_transport_experiment.sh"), label, str(spec.get("seconds", 60))],
                   env=env, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    runs = sorted((ROOT / "live_runs/gui_experiments").glob(f"*_{label}"))
    row = {"arm": arm["name"], "index": index, "label": label}
    if not runs:
        row["error"] = "no output"
        return row
    run = runs[-1]
    row["run_dir"] = str(run.relative_to(ROOT))
    analysis = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "bash", "-v", f"{run}:/run:ro",
         "-v", f"{ROOT / 'tools/analysis'}:/tools:ro", env["SDU_APEX_IMAGE"], "-c",
         "source /opt/ros/humble/setup.bash; source /workspace/install/setup.bash; python3 /tools/analyze_gui_run.py /run/bag"],
        capture_output=True, text=True)
    try:
        row.update(json.loads(analysis.stdout))
    except json.JSONDecodeError:
        row["error"] = "analysis failed: " + analysis.stderr[-200:]
    summary = (run / "summary.txt")
    if summary.exists():
        text = summary.read_text()
        for key, pattern in (("cpu", r"CPU \(mean[^\n]*\n"), ("gpu", r"GPU[^\n]*\n")):
            match = re.search(pattern, text)
            if match:
                row[key] = match.group(0).strip()
    return row


def run(spec):
    done = {(r["arm"], r["index"]) for r in load(spec) if "error" not in r}
    order = [(arm, i) for i in range(spec.get("repeats", 1)) for arm in spec["arms"]]  # interleaved
    for arm, index in order:
        if (arm["name"], index) in done:
            continue
        row = run_one(spec, arm, index)
        with results_path(spec).open("a") as out:
            out.write(json.dumps(row) + "\n")
        print(json.dumps({k: row.get(k) for k in ("arm", "index", "laps_completed", "driving_time_s", "error")}), flush=True)


def report(spec):
    rows = [r for r in load(spec) if "error" not in r]
    keys = ("laps_completed", "driving_time_s", "mpc_accepted_feasible_share", "mpc_plan_continuation_share",
            "mpc_waiting_for_solver_budget_share", "solve_ms_p95", "sqp_iterations_accepted_mean",
            "imu_age_p50_ms", "imu_gaps_over_60ms", "imu_repeated_packet_share")
    print("arm | run | " + " | ".join(k.replace("mpc_", "").replace("_share", "") for k in keys))
    for r in sorted(rows, key=lambda r: (r["arm"], r["index"])):
        print(f"{r['arm']} | {r['index']} | " + " | ".join(str(r.get(k, "-")) for k in keys))
        for k in ("cpu", "gpu"):
            if r.get(k):
                print(f"    {r[k][:200]}")


if __name__ == "__main__":
    command, spec_path = sys.argv[1], Path(sys.argv[2])
    spec = json.loads(spec_path.read_text())
    {"run": run, "report": report}[command](spec)
