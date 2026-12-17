#!/usr/bin/env python3
"""Sample scheduler counters for a batch trial. All counters are cumulative."""
import argparse
import json
import os
from pathlib import Path
import signal
import time


def cpu_list(spec):
    cpus = set()
    for part in spec.split(","):
        start, sep, end = part.partition("-")
        first, last = int(start), int(end) if sep else int(start)
        if first < 0 or last < first:
            raise ValueError(f"invalid CPU range {part!r}")
        cpus.update(range(first, last + 1))
    return cpus


def snapshot(cpus, proc=Path("/proc")):
    timestamp = {"monotonic_ns": time.monotonic_ns(), "epoch_ns": time.time_ns()}
    cores = {str(cpu): {} for cpu in sorted(cpus)}
    for line in (proc / "stat").read_text().splitlines():
        name, *values = line.split()
        if name[3:] in cores and name.startswith("cpu"):
            # user, nice, system, idle, iowait, irq, softirq, steal.
            cores[name[3:]]["cpu_ticks"] = list(map(int, values[:8]))
        elif name == "ctxt":
            timestamp["host_context_switches"] = int(values[0])
    try:
        for line in (proc / "schedstat").read_text().splitlines():
            name, *values = line.split()
            if name.startswith("cpu") and name[3:] in cores:
                runtime, waiting, slices = map(int, values[-3:])
                cores[name[3:]].update(runtime_ns=runtime, runqueue_wait_ns=waiting,
                                       scheduled_tasks=slices)
    except FileNotFoundError:
        pass
    try:
        for line in (proc / "pressure/cpu").read_text().splitlines():
            kind, *values = line.split()
            total = next(item[6:] for item in values if item.startswith("total="))
            timestamp[f"host_cpu_psi_{kind}_us"] = int(total)
    except FileNotFoundError:
        pass
    return dict(timestamp, cores=cores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpc-cpus")
    parser.add_argument("--monitor-cpus")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    available = os.sched_getaffinity(0)
    cpus = cpu_list(args.mpc_cpus) if args.mpc_cpus else available
    allowed_monitor = cpu_list(args.monitor_cpus) if args.monitor_cpus else available
    monitor = (allowed_monitor & available) - cpus
    if monitor:
        os.sched_setaffinity(0, {min(monitor)})
    running = True

    def stop(_signal, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with args.output.open("w", buffering=1) as stream:
        while running:
            stream.write(json.dumps(snapshot(cpus), separators=(",", ":")) + "\n")
            time.sleep(.05)


if __name__ == "__main__":
    main()
