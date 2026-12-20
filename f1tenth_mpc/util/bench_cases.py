#!/usr/bin/env python3
"""Time frozen SQP cases and compare their numerical results with a saved run.

Usage:
    bench_cases.py BENCH CASE_DIR [--iterations 4] [--repeats 5] [--save OUT.json]
                   [--compare GOLDEN.json] [--quality GOLDEN.json]
"""
# Six workers use CPUs 0,2,4,6,8,10 unless --cpus overrides the layout.
# Report median per-case times over repeats, separating first and later iterations.
# --compare reports the maximum absolute fingerprint difference (zero for exact parity).
# --quality reports mean relative final-cost change (positive is worse), maximum
# control difference and mean accepted-step model error |1 - actual/predicted|.
# These measurements cover solver cost and equivalence, not closed-loop behavior.
import argparse
import concurrent.futures
import glob
import json
import math
import os
import queue
import random
import statistics
import subprocess
import sys
import time

PHASES = ("lin_ms", "model_ms", "qp_ms", "roll_ms", "ms")
WAIT = {"OMP_PROC_BIND": "spread", "OMP_WAIT_POLICY": "active", "GOMP_SPINCOUNT": "1000000"}

# Host receipt ages and stale-packet rates are medians from the GUI runs.
# The pose residuals are pre-blend inputs to the production synchronizer.
DRIVE_PROFILES = {
    "ideal": {"age_ms": 9},
    "batch": {"age_ms": 9, "jitter_ms": 3, "gap_probability": .0005,
              "pose_p95_m": .024, "pose_max_m": .04, "phase_ms": 3,
              "compute_min": .8},
    "640": {"age_ms": 16, "jitter_ms": 8, "repeat": .001, "gap_probability": .001,
            "stall_probability": .0001, "pose_p95_m": .05, "pose_max_m": .15,
            "pose_lag_m": .14, "pose_lag_spread_m": .06, "phase_ms": 12,
            "compute_min": .55},
    "1280": {"age_ms": 30, "jitter_ms": 12, "repeat": .13, "gap_probability": .002,
             "stall_probability": .0003, "pose_p95_m": .127, "pose_max_m": .436,
             "pose_lag_m": .4, "pose_lateral_m": -.12, "phase_ms": 20,
             "compute_min": .4},
}


def run_drive(bench, case, seed, profile, iterations, cpus, weights=""):
    environment = dict(os.environ, OMP_NUM_THREADS=str(len(cpus)), MPC_THREADS=str(len(cpus)),
                       OMP_THREAD_LIMIT=str(len(cpus)), OMP_WAIT_POLICY="passive",
                       MPC_DISTURBANCE=json.dumps(profile))
    if weights:
        environment["MPC_OVERRIDE"] = weights
    result = subprocess.run(
        ["taskset", "-c", ",".join(map(str, cpus)), bench, "drive", case,
         str(profile.get("cycles", 1600)), str(iterations), "22", ".5", "0", "0", str(seed)],
        capture_output=True, text=True, env=environment)
    if result.returncode not in (0, 1):
        raise RuntimeError(f"drive exited {result.returncode}: {result.stderr or result.stdout}")
    return json.loads(result.stdout)


def parallel_drives(args, cpus, jobs):
    available = queue.SimpleQueue()
    for cpu in cpus:
        available.put(cpu)

    def run(seed, profile, weights):
        cpu = available.get()
        try:
            return run_drive(args.bench, args.cases, seed, profile, args.iterations, [cpu], weights)
        finally:
            available.put(cpu)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        pending = {pool.submit(run, seed, profile, weights): key
                   for key, seed, profile, weights in jobs}
        for future in concurrent.futures.as_completed(pending):
            yield pending[future], future.result()


def drive_summary(runs, expected_laps=3):
    finished = [r for r in runs if len(r.get("laps", [])) >= expected_laps]
    laps = [lap for r in finished for lap in r["laps"]]
    total = lambda key: sum(r.get(key, 0) for r in runs)
    return {
        "runs": len(runs), "failures": len(runs) - len(finished),
        "rejected_runs": sum(bool(r.get("rejected", 0)) for r in runs),
        "laps": sum(len(r.get("laps", [])) for r in runs),
        "flying_mean_s": statistics.mean(laps) if laps else None,
        "min_margin_m": min((r["min_margin"] for r in runs if "min_margin" in r), default=None),
        "accepted_fraction": total("accepted") / max(1, total("requested")),
        "iterations_per_solve": total("iterations") / max(1, total("attempts")),
        "ms_per_iteration": total("solve_total_ms") / max(1, total("iterations")),
        "kkt": total("converged"),
    }


def drive_study(args, cpus):
    profiles = {name: DRIVE_PROFILES[name] | args.drive_overrides for name in args.profiles.split(",")}
    seeds = [int(seed) for seed in args.seeds.split(",")]
    expected = args.drive_overrides.get("flying_laps", 3)
    started = time.monotonic()
    runs = {name: {} for name in profiles}
    jobs = [((name, seed), seed, profile, "")
            for seed in seeds for name, profile in profiles.items()]
    for (name, seed), record in parallel_drives(args, cpus, jobs):
        runs[name][seed] = record
        contact = record.get("first_violation")
        location = f"s={contact['s']:.2f} m" if contact else ""
        print(f"{name:>5s} seed={seed:3d} laps={len(record.get('laps', []))} "
              f"min={record.get('min_margin', float('nan')):+.4f} "
              f"rejects={record.get('rejected', 0)} {location}", flush=True)
    summary = {name: drive_summary(list(records.values()), expected) for name, records in runs.items()}
    print("profile    fail  laps  mean (s)   min (m)   accepted   SQP it/solve   ms/it")
    for name, r in summary.items():
        print(f"{name:>7s}  {r['failures']:2d}/{r['runs']:<2d}  {r['laps']:4d}  "
              f"{(r['flying_mean_s'] or float('nan')):8.3f}  "
              f"{(r['min_margin_m'] if r['min_margin_m'] is not None else float('nan')):+8.4f}  "
              f"{r['accepted_fraction']:8.2%}  {r['iterations_per_solve']:12.2f}  "
              f"{r['ms_per_iteration']:6.2f}")
    elapsed = time.monotonic() - started
    print(f"elapsed {elapsed:.1f} s")
    if args.save:
        with open(args.save, "w") as output:
            json.dump({"profiles": profiles, "summary": summary, "runs": runs, "elapsed_s": elapsed}, output)


def tune(args, cpus):
    """Screen multiplicative weight moves, then rank finalists over full laps."""
    base = {"weight_u_overspeed": 40., "weight_steering_slew": 2000., "weight_grip_loss": 200.}
    rng = random.Random(args.search_seed)
    candidates = [base, *(base | {name: round(value * factor, 4)}
                          for name, value in base.items() for factor in (.5, 2.))]
    for _ in range(args.random_candidates):
        candidates.append({name: round(value * 2. ** rng.uniform(-1., 1.), 4)
                           for name, value in base.items()})
    profiles = {name: DRIVE_PROFILES[name] | args.drive_overrides for name in args.profiles.split(",")}
    seeds = [int(seed) for seed in args.seeds.split(",")]
    expected = args.drive_overrides.get("flying_laps", 3)
    start = time.monotonic()

    def evaluate(indices, screen):
        rows = {i: {name: {} for name in profiles} for i in indices}
        jobs = []
        for i in indices:
            weights = ",".join(f"{k}={v}" for k, v in candidates[i].items())
            for name, profile in profiles.items():
                p = profile | ({"finish_progress_m": 62.} if screen else {})
                for seed in (seeds[:1] if screen else seeds):
                    jobs.append(((i, name, seed), seed, p, weights))
        for (i, name, seed), result in parallel_drives(args, cpus, jobs):
            rows[i][name][seed] = result
            print(f"candidate={i} profile={name} seed={seed} "
                  f"s={result.get('final_progress', 0.):.2f} "
                  f"min={result.get('min_margin', float('nan')):+.4f}", flush=True)
        return rows

    def screening_score(by_profile):
        runs = [run for group in by_profile.values() for run in group.values()]
        return (sum(run.get("final_progress", 0.) < 62. for run in runs),
                -statistics.mean(run.get("min_margin", -1.) for run in runs))

    screen = evaluate(range(len(candidates)), True)
    ranked = sorted(screen, key=lambda i: screening_score(screen[i]))
    finalists = evaluate([0, *[i for i in ranked if i != 0][:3]], False)
    summary = {i: {name: drive_summary(list(runs.values()), expected) for name, runs in groups.items()}
               for i, groups in finalists.items()}

    baseline_laps = summary[0].get("batch", {}).get("flying_mean_s")

    def score(i):
        groups = summary[i]
        times = [row["flying_mean_s"] for row in groups.values() if row["flying_mean_s"] is not None]
        batch_laps = groups.get("batch", {}).get("flying_mean_s")
        regression = (baseline_laps is not None and
                      (batch_laps is None or batch_laps > baseline_laps + .05))
        return (regression, sum(row["failures"] for row in groups.values()),
                statistics.mean(times) if times else float("inf"),
                -min((row["min_margin_m"] for row in groups.values()
                      if row["min_margin_m"] is not None), default=-1.))

    order = sorted(finalists, key=score)
    for i in order:
        print(i, candidates[i], score(i), summary[i])
    if args.save:
        with open(args.save, "w") as output:
            json.dump({"candidates": candidates, "screen": screen, "screen_rank": ranked,
                       "profiles": profiles, "summary": summary, "finalists": finalists, "rank": order,
                       "elapsed_s": time.monotonic() - start}, output)


def run_case(bench, case, iterations, cpus):
    environment = dict(os.environ, **WAIT, OMP_NUM_THREADS=str(len(cpus)), MPC_THREADS=str(len(cpus)),
                       OMP_PLACES=",".join("{%d}" % c for c in cpus))
    out = subprocess.run(["taskset", "-c", ",".join(map(str, cpus)), bench, "solve", case, str(iterations)],
                         capture_output=True, text=True, env=environment, check=True).stdout
    return json.loads(out.splitlines()[0])


def fingerprint(result):
    history = result.get("history", [])
    controls = result["controls"]
    if not controls or any(not isinstance(pair, list) or len(pair) != 2 for pair in controls):
        raise ValueError("solver did not return steering/throttle pairs")
    return {
        "final_cost": result["final_cost"],
        "controls": [value for pair in controls for value in pair],
        "iterations": [[h["cost_before"], h["cost_trial"], h["radius"], h["predicted"], h["actual"]]
                       for h in history],
        "model_error": [abs(1. - h["actual"] / h["predicted"]) for h in history
                        if h["accepted"] and h["predicted"] > 0.],
    }


def finite_numbers(values):
    return all(type(value) in (int, float) and math.isfinite(value) for value in values)


def max_vector_difference(a, b):
    if not a or len(a) != len(b) or not finite_numbers((*a, *b)):
        return math.inf
    differences = [abs(x - y) for x, y in zip(a, b)]
    return max(differences) if finite_numbers(differences) else math.inf


def max_difference(a, b):
    if not a["iterations"] or len(a["iterations"]) != len(b["iterations"]):
        return math.inf
    return max(max_vector_difference([a["final_cost"]], [b["final_cost"]]),
               max_vector_difference(a["controls"], b["controls"]),
               *(max_vector_difference(x, y) for x, y in zip(a["iterations"], b["iterations"])))


def comparison_baseline(parser, path, names):
    if path is None:
        return None
    with open(path) as source:
        baseline = json.load(source)
    if not isinstance(baseline, dict) or set(baseline) != set(names):
        parser.error(f"{path}: baseline must contain exactly the benchmarked case names")
    return baseline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bench")
    parser.add_argument("cases")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cpus", help="CPU list (frozen timing default: 0,2,4,6,8,10)")
    parser.add_argument("--save")
    parser.add_argument("--compare")
    parser.add_argument("--quality")
    parser.add_argument("--drive", action="store_true", help="run a disturbance study from one competition case")
    parser.add_argument("--tune", action="store_true", help="search weights on the disturbance study")
    parser.add_argument("--profiles", default="batch,640,1280")
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--drive-overrides", type=json.loads, default={})
    parser.add_argument("--search-seed", type=int, default=5)
    parser.add_argument("--random-candidates", type=int, default=2)
    args = parser.parse_args()
    if args.cpus:
        cpus = [int(c) for c in args.cpus.split(",")]
    elif args.drive or args.tune:
        cpus = sorted(os.sched_getaffinity(0))[:8]
    else:
        cpus = [0, 2, 4, 6, 8, 10]
    if args.tune:
        return tune(args, cpus)
    if args.drive:
        return drive_study(args, cpus)
    cases = sorted(glob.glob(os.path.join(args.cases, "*.case")))
    if not cases or args.iterations < 1 or args.repeats < 1:
        parser.error("benchmark requires .case files, positive iterations and positive repeats")
    names = [os.path.basename(case) for case in cases]
    compare = comparison_baseline(parser, args.compare, names)
    quality = comparison_baseline(parser, args.quality, names)
    first = {p: [] for p in PHASES}
    later = {p: [] for p in PHASES}
    prints = {}
    for case in cases:
        per_first = {p: [] for p in PHASES}
        per_later = {p: [] for p in PHASES}
        for repeat in range(args.repeats):
            result = run_case(args.bench, case, args.iterations, cpus)
            history = result.get("history")
            if not history:
                parser.error(f"{case}: solver returned no iterations")
            if repeat == 0:
                prints[os.path.basename(case)] = fingerprint(result)
            for phase in PHASES:
                per_first[phase].append(history[0][phase])
                if len(history) > 1:
                    per_later[phase].append(statistics.mean(h[phase] for h in history[1:]))
        for phase in PHASES:
            first[phase].append(statistics.median(per_first[phase]))
            if per_later[phase]:
                later[phase].append(statistics.median(per_later[phase]))
    print(f"{len(cases)} cases, {args.repeats} repeats, {args.iterations} iterations")
    print(f"{'phase (mean of case medians, ms)':36s} first iteration   later iterations")
    for phase in PHASES:
        later_mean = f"{statistics.mean(later[phase]):.3f}" if later[phase] else "n/a"
        print(f"{phase:36s} {statistics.mean(first[phase]):14.3f}   {later_mean:>14s}")
    if args.save:
        with open(args.save, "w") as output:
            json.dump(prints, output)
    if quality is not None:
        control = max(max_vector_difference(prints[n]["controls"], quality[n]["controls"]) for n in names)
        costs = ((prints[n]["final_cost"], quality[n]["final_cost"]) for n in names)
        relative = [(a - b) / abs(b) if b and finite_numbers((a, b)) else math.inf for a, b in costs]
        errors, base_errors = ([e for n in names for e in fp[n]["model_error"]] for fp in (prints, quality))
        if not finite_numbers((control, *relative, *errors, *base_errors)):
            parser.error("--quality requires matching finite control vectors, finite model errors and finite relative costs")
        error, base = (f"{statistics.mean(e):.4f}" if e else "n/a" for e in (errors, base_errors))
        print(f"final cost vs {args.quality}: mean {statistics.mean(relative):+.3e}, "
              f"worst {max(relative):+.3e}, best {min(relative):+.3e}; largest control difference "
              f"{control:.3e}; mean model error {error} (saved {base})")
    if compare is not None:
        worst = max(max_difference(prints[name], compare[name]) for name in names)
        print(f"largest absolute difference to {args.compare}: {worst:.3e}")
        if worst != 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
