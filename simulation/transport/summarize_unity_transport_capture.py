#!/usr/bin/env python3
"""Summarize a directory written by simulation/transport/capture_unity_transport.sh."""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values) - 1, int(fraction * len(values)))] if values else float("nan")


def bridge_windows(path: Path):
    windows = []
    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip().strip("'\"")
        if line.startswith("{"):
            try:
                windows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    live = [w for w in windows if w.get("connected") and w.get("responses", 0) > 0]
    return live[3:]  # skip the connection transient


def report_bridge(out: Path):
    windows = bridge_windows(out / "bridge_stats.raw") if (out / "bridge_stats.raw").exists() else []
    if not windows:
        print("bridge stats: no connected windows recorded")
        return
    def col(name): return [w.get(name, 0.0) for w in windows]
    print(f"bridge pipeline ({len(windows)} one-second windows after connect)")
    print(f"  requests/s  mean {statistics.mean(col('requests')):.1f}  min {min(col('requests'))}")
    print(f"  responses/s mean {statistics.mean(col('responses')):.1f}  min {min(col('responses'))}")
    print(f"  pending requests  p50 {percentile(col('pending_depth_max'), .5):.0f}  max {max(col('pending_depth_max')):.0f}")
    print(f"  oldest pending ms p50 {percentile(col('oldest_pending_ms_max'), .5):.0f}  max {max(col('oldest_pending_ms_max')):.0f}")
    print(f"  response gap ms   p50 {percentile(col('response_gap_ms_max'), .5):.0f}  max {max(col('response_gap_ms_max')):.0f}")
    print(f"  emit ms           mean {statistics.mean(col('emit_ms_mean')):.2f}  max {max(col('emit_ms_max')):.1f}")
    print(f"  decode ms         mean {statistics.mean(col('decode_ms_mean')):.2f}  max {max(col('decode_ms_max')):.1f}")
    print(f"  request lateness  max {max(col('request_late_ms_max')):.1f} ms")


def report_gpu(out: Path):
    path = out / "gpu.csv"
    rows = [[float(x) for x in line.split(",")] for line in path.read_text().splitlines()
            if re.fullmatch(r"[\d.,\s]+", line)] if path.exists() else []
    if not rows:
        print("gpu: no samples")
        return
    util, mem, sm, memclk, power, temp = (list(c) for c in zip(*rows))
    print(f"GPU  util mean {statistics.mean(util):.0f}% max {max(util):.0f}%  sm clock mean {statistics.mean(sm):.0f} MHz "
          f"min {min(sm):.0f}  power mean {statistics.mean(power):.0f} W  temp max {max(temp):.0f} C")


# Thread-name prefixes (top truncates to 15 characters) belonging to the stack under test.
STACK = {
    "Unity player": ("AutoDRIVE Simul", "UnityGfxDevice", "UnityMain", "Job.Worker", "BatchDeleteObj", "UnityPreload"),
    "MPC": ("component_conta", "controller_cont", "mpc"),
    "AMCL": ("gpu_amcl_cpp_no", "gpu_amcl"),
    "bridge": ("autodrive_bridg", "autodrive_bridge"),
    "odometry/EKF": ("sensor_odometry", "ekf_localizatio", "ekf_localization"),
    "other ROS": ("actuator_interf", "map_server", "lifecycle_manag", "ros2", "python3"),
}


def category(command: str) -> str:
    for name, prefixes in STACK.items():
        if command.startswith(prefixes):
            return name
    return "other desktop/system"


def report_cpu(out: Path):
    path = out / "top_threads.txt"
    if not path.exists():
        return
    lines = path.read_text(errors="ignore").splitlines()
    samples = [[]]
    for line in lines:
        if line.startswith("top - "):
            samples.append([])
            continue
        fields = line.split()
        if len(fields) >= 12 and fields[0].isdigit():
            try:
                samples[-1].append((" ".join(fields[11:]), float(fields[8].replace(",", "."))))
            except ValueError:
                pass
    samples = [s for s in samples if s]
    if not samples:
        return
    totals = defaultdict(float)
    for sample in samples:
        for command, cpu in sample:
            totals[category(command)] += cpu
    n = len(samples)
    print("CPU (mean % of one core, stack processes only): " +
          ", ".join(f"{name} {total / n:.0f}" for name, total in sorted(totals.items(), key=lambda kv: -kv[1])
                    if name != "other desktop/system"))
    print(f"  other desktop/system processes: {totals['other desktop/system'] / n:.0f}")
    freq = out / "cpu_freq_khz.txt"
    if freq.exists():
        values = [int(x) / 1000 for line in freq.read_text().splitlines() for x in line.split()]
        if values:
            print(f"CPU clock mean {statistics.mean(values):.0f} MHz  min {min(values):.0f}")


def report_transport(out: Path):
    path = out / "transport.json"
    if not path.exists():
        print("transport: no JSON captured")
        return
    data = json.loads(path.read_text())
    print("transport (measure_ros_topic_latency.py):")
    def flatten(prefix, value, depth=0):
        if isinstance(value, dict) and depth < 3:
            for key, item in value.items():
                yield from flatten(f"{prefix}{key}.", item, depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            yield prefix[:-1], value
    for name, value in flatten("", data):
        if re.search(r"rate|hz|age|gap|p50|p95|p99|max|count|alignment", name, re.I):
            print(f"  {name}: {value:.4g}" if isinstance(value, float) else f"  {name}: {value}")


def main() -> int:
    out = Path(sys.argv[1])
    print(f"== {out.name}")
    report_bridge(out)
    report_gpu(out)
    report_cpu(out)
    report_transport(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
