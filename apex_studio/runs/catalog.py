"""Read-only run discovery and cached analysis of bounded recording artifacts."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from itertools import islice
import json
from pathlib import Path
import re
import stat
from statistics import mean, pstdev
from threading import RLock
from typing import Any, Iterator

import numpy as np

from apex_studio.runs import bags
from apex_studio.maps.catalog import MapCatalog, TRACKS
from apex_studio.core.paths import ApiError, TEXT_LIMIT, display_path, open_file, safe_join
from apex_studio.core.telemetry import columns, minmax, nearest, number, sampled_speed, smoothed_pose_speed

ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
LAP = re.compile(r"LAP_TIME lap=(\d{1,5}) time_s=(\d+(?:\.\d+)?)")
LOGS = {name: name + ".log" for name in ("watcher", "controller", "simulator", "recorder", "analysis", "reset")}
LOGS["cpu_isolation"] = "cpu_isolation.txt"
MANIFEST, REPORT = "run_manifest.json", "mpc_run_report.json"
CYCLES, DIAGNOSTICS = "mpc_cycle_detail.csv", "mpc_cycle_detail_diagnostics.jsonl"
MAX_LINE = 64 << 10
GROUND_TRUTH_TOPIC = "/autodrive/roboracer_1/odom"
POSE_TOPICS = {"map_pose": ("/current_map_pose",), "ground_truth": (GROUND_TRUTH_TOPIC,),
               "odom": ("/odom",), "ekf": ("/ekf_odom", "/ekf_pose")}
LAP_TOPIC = "/autodrive/roboracer_1/lap_count"
PATH_METRICS = ("u_mps", "target_u_mps", "e_y_m", "e_psi_rad", "node_solve_ms", "physical_clearance_m", "progress_m")
CATEGORIES = {"status", "solver_status", "solver_stop_reason", "cycle_reason", "input_failure_reason", "nonlinear_failure_reason"}
UNITS = {"ms": "ms", "mps": "m/s", "rad": "rad", "radps": "rad/s", "m": "m", "s": "s", "ns": "ns"}


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def recorded_reference_sha(manifest: dict) -> str | None:
    trajectory = _mapping(_mapping(manifest.get("runtime")).get("trajectory"))
    value = trajectory.get("sha256") or manifest.get("trajectory_sha256")
    return value if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) else None


def _dict_list(value: Any) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def json_object(root: Path, rel: str, cap: int = TEXT_LIMIT) -> dict:
    try:
        with open_file(root, rel) as (stream, info):
            if info.st_size <= cap:
                return _mapping(json.loads(stream.read(cap + 1), parse_float=number, parse_constant=lambda _: None))
    except (ApiError, OSError, ValueError, RecursionError):
        pass
    return {}


def _log_lines(path: Path) -> Iterator[str]:
    with open_file(path, LOGS["watcher"]) as (stream, info):
        if info.st_size > 32 << 20:
            stream.seek(info.st_size - (32 << 20))
            stream.readline(MAX_LINE + 1)
        while stream.tell() < info.st_size and (raw := stream.readline(MAX_LINE + 1)):
            if len(raw) > MAX_LINE:
                while raw and not raw.endswith(b"\n") and stream.tell() < info.st_size:
                    raw = stream.readline(MAX_LINE + 1)
                continue
            yield raw.decode(errors="replace").strip()


def watcher_summary(path: Path) -> dict:
    laps, outcome, progress, collisions, completed, lap_count = {}, "", None, 0, 0, None
    try:
        for line in _log_lines(path):
            if match := LAP.fullmatch(line):
                lap, seconds = match.groups()
                value = number(seconds)
                if value is not None and value > 0:
                    laps[int(lap)] = value
            elif line.startswith(("SCREEN_", "FAULT", "COLLISION")):
                outcome = line[:512]
            elif line.startswith("MPC_CYCLE_REJECTED: "):
                try:
                    progress = number(_mapping(json.loads(line.partition(": ")[2])).get("progress_m"))
                except (ValueError, RecursionError):
                    pass
            elif match := re.match(r"target laps completed: (\d{1,5});", line):
                completed = int(match[1])
            elif match := re.fullmatch(r"collision_count=(\d{1,9})", line):
                collisions = int(match[1])
            elif match := re.fullmatch(r"lap_count=(\d{1,9})", line):
                lap_count = int(match[1])
    except ApiError:
        pass
    if outcome.startswith("SCREEN_COMPLETE"):
        kind = "complete"
    elif outcome.startswith(("SCREEN_ABORT: collision", "COLLISION")):
        kind = "collision"
    elif outcome.startswith("FAULT"):
        kind = "fault"
    else:
        kind = "abort" if outcome.startswith("SCREEN_ABORT") else "incomplete"
    fault = None
    if kind in {"abort", "fault", "collision"}:
        fault = {"reason": outcome.removeprefix("SCREEN_ABORT: ")}
        if progress is not None:
            fault["progress_m"] = progress
    return dict(times=laps, completed=completed, lap_count=lap_count, outcome={"kind": kind, "text": outcome},
                fault=fault, collisions=max(collisions, int(kind == "collision")))


def _signature(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        info = path.lstat()
        if stat.S_ISREG(info.st_mode):
            return info.st_mtime_ns, info.st_size, info.st_ino, info.st_ctime_ns, info.st_dev
    except OSError:
        pass
    return None


@dataclass(frozen=True)
class Run:
    id: str
    source: str
    directory: Path
    bag: Path | None

    def files(self) -> list[dict]:
        if self.source == "imported" and self.bag == self.directory:
            return []
        return sorted(({"name": p.name, "size": sig[1]} for p in islice(self.directory.iterdir(), 512)
                       if (self.source != "imported" or p == self.bag)
                       and (sig := _signature(p)) is not None), key=lambda item: item["name"])


def _bag_parts(path: Path) -> tuple[Path, ...]:
    try:
        return bags.declared_paths(path)
    except (OSError, bags.BagError) as exc:
        raise ApiError(404, "bag_unavailable", str(exc) if isinstance(exc, bags.BagError)
                       else "A readable recording is unavailable.") from exc


@lru_cache(maxsize=512)
def _bag_info(path: Path, stamp: tuple) -> dict:
    parts, info = bags.bag_layout(path)
    duration = number(_mapping(info.get("duration")).get("nanoseconds"))
    start = number(_mapping(info.get("starting_time")).get("nanoseconds_since_epoch"))
    return dict(format="mcap" if parts[0].suffix == ".mcap" else "sqlite3",
                files=[p.name for p in parts], size_bytes=sum(p.stat().st_size for p in parts),
                duration_s=duration / 1e9 if duration is not None else None,
                start_epoch_s=start / 1e9 if start is not None else None,
                topics=len(_dict_list(info.get("topics_with_message_count"))) if info else None,
                messages=info.get("message_count") if type(info.get("message_count")) is int else None)


class CycleData:
    def __init__(self, path: Path, report: dict):
        with open_file(path, CYCLES) as (stream, info):
            if info.st_size > 64 << 20:
                raise ApiError(413, "cycles_too_large", "Cycle CSV exceeds 64 MiB.")

            def lines():
                while raw := stream.readline(MAX_LINE + 1):
                    if len(raw) > MAX_LINE:
                        raise ValueError("Cycle CSV line exceeds 64 KiB.")
                    yield raw.decode("utf-8-sig")

            records = csv.reader(lines())
            self.fields = next(records, [])
            width = len(self.fields)
            if not 0 < width <= 128 or len(set(self.fields)) != width:
                raise ValueError("Cycle CSV header is invalid.")
            data = [[] for _ in self.fields]
            categorical = [key in CATEGORIES for key in self.fields]
            row_limit = min(200_000, 4_000_000 // width)
            count = 0
            for row in records:
                if not row:
                    continue
                if count >= row_limit or len(row) > width:
                    raise ValueError("Cycle CSV row count or shape exceeds the read limit.")
                count += 1
                if len(row) < width:
                    row.extend([None] * (width - len(row)))
                for raw, values, is_category in zip(row, data, categorical):
                    if is_category:
                        value = raw[:100] if raw else None
                    elif not raw:
                        value = None
                    elif raw in ("True", "False"):
                        value = float(raw == "True")
                    else:
                        value = number(raw)
                    values.append(value)
        self.values = {k: np.array(v, dtype=object if cat else float)
                       for k, v, cat in zip(self.fields, data, categorical)}
        self.epoch = self.values.get("bag_receipt_epoch_s", np.full(count, np.nan))
        self.lap = np.zeros(count, dtype=int)
        for row in _dict_list(report.get("per_official_lap_tracking")):
            start, end = (number(row.get(f"bag_receipt_{side}_s")) for side in ("start", "end"))
            lap = row.get("official_lap_index")
            if start is not None and end is not None and type(lap) is int and 0 < lap < 100_000:
                self.lap[(self.epoch >= start) & (self.epoch < end)] = lap

    def series(self, names: list[str], lap: str, axis: str, limit: int) -> dict:
        if axis not in ("progress_m", "t_s"):
            raise ApiError(400, "invalid_axis", "Choose progress_m or t_s.")
        if not names or len(names) > 24 or len(set(names)) != len(names) or any(c not in self.values for c in names):
            raise ApiError(400, "invalid_columns", "Choose distinct columns from the cycle CSV header.")
        key = "bag_time_from_start_s" if axis == "t_s" else axis
        if key not in self.values:
            raise ApiError(404, "axis_unavailable", "The cycle CSV has no samples for this axis.")
        groups = []
        for slot in np.unique(self.lap):
            if lap != "all" and int(lap) != slot:
                continue
            x = self.values[key]
            mask = self.lap == slot
            values = {name: self.values[name][mask] for name in names}
            selected = minmax(int(mask.sum()), limit, *values.values())
            groups.append(dict(lap=int(slot), x=columns(x[mask][selected]),
                               values={name: columns(values[name][selected]) for name in names}))
        return dict(x_key=axis, cols=names, units={name: UNITS.get(name.rsplit("_", 1)[-1], "") for name in names},
                    laps=groups, warmup_lap=1)

    def progress_bins(self, length: float | None) -> list[dict]:
        """Aggregate score-eligible cycles by position on one reference circuit."""
        progress = self.values.get("progress_m")
        if length is None or length <= 0 or progress is None:
            return []
        valid = np.isfinite(progress)
        if "score_eligible" in self.values:
            valid &= self.values["score_eligible"] == 1
        indices = np.flatnonzero(valid)
        if not len(indices):
            return []
        distance = progress[indices] % length
        order = np.argsort(distance)
        edges = np.linspace(0, length, 25)
        groups = np.split(indices[order], np.searchsorted(distance[order], edges[1:-1]))

        def finite(key: str, group: np.ndarray) -> np.ndarray:
            if key not in self.values:
                return np.empty(0)
            values = self.values[key][group]
            return values[np.isfinite(values)]

        result = []
        for start, end, group in zip(edges, edges[1:], groups):
            gate = finite("callback_to_gate_ms", group)
            cross = finite("e_y_m", group)
            speed = finite("speed_error_mps", group)
            result.append(dict(
                start_m=float(start), end_m=float(end), cycles=len(group),
                gate_ms_p95=number(np.percentile(gate, 95)) if len(gate) else None,
                max_abs_cross_track_m=number(np.max(np.abs(cross))) if len(cross) else None,
                speed_error_rmse_mps=number(np.sqrt(np.mean(np.square(speed)))) if len(speed) else None,
            ))
        return result


@lru_cache(maxsize=4)
def _cycles(path: Path, stamp: tuple) -> CycleData:
    try:
        return CycleData(path, json_object(path, REPORT))
    except (ValueError, csv.Error, UnicodeError) as exc:
        raise ApiError(422, "invalid_cycles", str(exc)) from exc


@lru_cache(maxsize=2)
def _bag(path: Path, stamp: tuple) -> bags.Bag:
    try:
        return bags.Bag(path)
    except (OSError, bags.BagError) as exc:
        raise ApiError(422, "invalid_bag", str(exc)) from exc


@lru_cache(maxsize=4)
def _pose(path: Path, stamp: tuple, name: str):
    return _bag(path, stamp).pose_series(name)


@lru_cache(maxsize=4)
def _scalar(path: Path, stamp: tuple, name: str):
    return _bag(path, stamp).scalar_series(name)


@lru_cache(maxsize=64)
def _record_inputs(run: Run, stamp: tuple) -> tuple[dict, dict, dict, str, list]:
    if run.source == "imported":
        return {}, {}, {}, "", run.files()
    try:
        with open_file(run.directory, LOGS["cpu_isolation"]) as (stream, _):
            cpu = stream.read(MAX_LINE).decode(errors="replace").strip()
    except ApiError:
        cpu = ""
    return json_object(run.directory, MANIFEST), json_object(run.directory, REPORT), watcher_summary(run.directory), cpu, run.files()


class Runs:
    def __init__(self, directory: Path, workspace: Path, maps: MapCatalog):
        self.directory, self.replays, self.maps = directory.resolve(), workspace / "replays", maps
        self._data_lock = RLock()

    def refresh(self) -> None:
        for cache in (_record_inputs, _cycles, _bag_info, _bag, _pose, _scalar):
            cache.cache_clear()

    def _discover(self, ident: str | None = None) -> Iterator[Run]:
        seen = set()
        for source, root in (("trial", self.directory), ("imported", self.replays)):
            paths = ((root / part for part in (ident, ident + ".mcap", ident + ".db3"))
                     if ident and source == "imported" else [root / ident] if ident else root.glob("*"))
            for path in islice(paths, 2048):
                if path.is_symlink() or path.suffix not in ("", ".mcap", ".db3"):
                    continue
                try:
                    directory = path.is_dir()
                    if safe_join(root, path.name) != path:
                        continue
                except ApiError:
                    continue
                if source == "trial":
                    if not directory or not any(_signature(path / name) for name in (MANIFEST, "watcher.log", "run/metadata.yaml")
                                                if not (path / "run").is_symlink() or '/' not in name):
                        continue
                    bag = path / "run"
                    bag = bag if bag.is_dir() and not bag.is_symlink() else None
                    run = Run(path.name, source, path, bag)
                else:
                    if not directory and (path.suffix not in (".mcap", ".db3") or _signature(path) is None):
                        continue
                    if directory and not any(p.suffix in (".mcap", ".db3") for p in islice(path.iterdir(), bags.MAX_TOPICS)):
                        continue
                    run = Run(path.name if directory else path.stem, source, path if directory else root, path)
                if ID.fullmatch(run.id) and run.id not in seen:
                    seen.add(run.id)
                    yield run

    def find(self, ident: str) -> Run:
        if ID.fullmatch(ident) and (run := next(self._discover(ident), None)):
            return run
        raise ApiError(404, "run_not_found", "Run does not exist.")

    def bag_stamp(self, run: Run) -> tuple:
        if run.bag is None:
            return ()
        if signature := _signature(run.bag):
            return ((run.bag.name, signature),)
        try:
            return tuple(sorted((p.name, _signature(p)) for p in islice(run.bag.iterdir(), bags.MAX_TOPICS)
                                if p.suffix in (".db3", ".mcap") or p.name == "metadata.yaml"))
        except OSError:
            return ()

    def _inputs(self, run: Run) -> tuple:
        stamp = tuple((p.name, _signature(p)) for p in islice(run.directory.iterdir(), 512))
        return _record_inputs(run, stamp)

    def reference(self, manifest: dict, known: list[dict] | None = None) -> tuple[dict, Path | None]:
        runtime = _mapping(manifest.get("runtime"))
        trajectory = _mapping(runtime.get("trajectory"))
        raw = trajectory.get("path")
        track = runtime.get("track")
        return self.maps.reference(raw if isinstance(raw, str) else "", track,
                                   trajectory.get("sha256") or manifest.get("trajectory_sha256"), known)

    def recorded_map(self, manifest: dict):
        if manifest.get("sealed_before_launch") is not True:
            return None
        runtime = _mapping(manifest.get("runtime"))
        track = runtime.get("track")
        spec = _mapping(runtime.get("map"))
        hashes = [_mapping(spec.get(key)).get("sha256") for key in ("image", "yaml")]
        if not isinstance(track, str) or not all(isinstance(d, str) and re.fullmatch(r"[a-f0-9]{64}", d) for d in hashes):
            return None
        return self.maps.recorded_map(track, "".join(hashes))

    def catalog(self, active: set[str]) -> dict:
        references = self.maps.racelines()
        lines = {item["id"]: item for item in references}
        tracks = {name: {"reference_lap_s": lines.get(name, {}).get("lap_time_s"), "reference_id": name} for name in TRACKS}
        return dict(runs=sorted((self.record(run, active, known=references) for run in self._discover()),
                                key=lambda item: (item["created"], item["id"]), reverse=True), tracks=tracks)

    def record(self, run: Run, active: set[str], *, detail: bool = False, known: list[dict] | None = None) -> dict:
        manifest, report, watch, cpu, files = self._inputs(run)
        runtime = _mapping(manifest.get("runtime"))
        source = _mapping(manifest.get("source"))
        summary = _mapping(report.get("summary"))
        ref, _ = (self.reference(manifest, known) if manifest else
                  (dict(path=None, sha256=None, lap_time_s=None, name=None), None))
        target = re.search(r"\bmpc-lap-(\d{1,5})\b", str(runtime.get("supervisor_version_or_command", "")))
        recorded = summary.get("recorded_lap_times_s")
        times = watch.get("times", {})
        if isinstance(recorded, list) and recorded:
            # Recorder events retain adjacent laps with equal times.
            recorder_times = {i: v for i, v in enumerate(recorded, 1) if number(v) is not None and float(v) > 0}
            if len(recorder_times) > len(times):
                times = recorder_times
        laps = [dict(lap=i, time_s=float(v), warmup=i == 1) for i, v in sorted(times.items())]
        scored = [v["time_s"] for v in laps if not v["warmup"]]
        outcome = watch.get("outcome", dict(kind="incomplete", text=""))
        if run.id in active:
            outcome = dict(kind="running", text="A job is running.")
        try:
            bag = _bag_info(run.bag, self.bag_stamp(run)) if run.bag else {}
        except (ApiError, OSError, bags.BagError):
            bag = {}
        profile = re.search(r"^power_profile=(.*)$", cpu, re.M)
        names = {f["name"] for f in files}
        record = dict(id=run.id, source=run.source, track=runtime.get("track"),
                      created=manifest.get("sealed_utc") or datetime.fromtimestamp(
                          (run.bag if run.source == "imported" else run.directory).stat().st_mtime, timezone.utc).isoformat(),
                      state=outcome["kind"], outcome=outcome, laps=laps, target_laps=int(target[1]) if target else None,
                      laps_done=max(len(laps), watch.get("completed", 0)), collisions=watch.get("collisions"),
                      best_lap_s=min(scored) if scored else None, mean_scored_lap_s=mean(scored) if scored else None,
                      std_scored_lap_s=pstdev(scored) if scored else None, scored_laps=len(scored),
                      reference=ref, commit=dict(sha=manifest.get("commit_sha") or source.get("commit_sha"),
                      branch=source.get("branch"), dirty=source.get("dirty")),
                      images={key: _mapping(runtime.get(key + "_image")).get("local_image_id")
                              for key in ("controller", "simulator")},
                      configs=[dict(name=item.get("name"), path=display_path(self.maps.repo, item.get("path")),
                                    sha256=item.get("sha256"))
                               for item in _dict_list(runtime.get("loaded_configs"))],
                      unity_mode=runtime.get("unity_mode") or manifest.get("unity_mode"),
                      cpu=dict(power_profile=profile[1] if profile else None, isolation=cpu),
                      analysis=dict(report=bool(report), cycles=CYCLES in names, diagnostics=DIAGNOSTICS in names),
                      bag=bag, fault=watch.get("fault"),
                      size_bytes=sum(f["size"] for f in files if run.bag is None or f["name"] != run.bag.name)
                      + bag.get("size_bytes", 0))
        if detail:
            record["recorded_map"] = self.recorded_map(manifest)
            record["reference"]["recorded_sha256"] = recorded_reference_sha(manifest)
            if run.source == "imported" and bag and bag["duration_s"] is None:
                try:
                    details = self.bag(run)
                    record["bag"] = {**details, "topics": len(details["topics"])}
                except ApiError:
                    pass
            record["files"] = files
            record["latency_profile"] = json_object(run.directory, "latency_profile.json") if run.source == "trial" else {}
            record["report"] = self.report(run, report, ref.get("length_m")) if report else None
        return record

    def cycles(self, run: Run) -> CycleData:
        if run.source == "imported":
            raise ApiError(404, "cycles_unavailable", "Analyze the run to generate cycle data.")
        with self._data_lock:
            return _cycles(run.directory, (_signature(run.directory / CYCLES), _signature(run.directory / REPORT)))

    def report(self, run: Run, raw: dict, reference_length: float | None) -> dict:
        summary = _mapping(raw.get("summary"))
        result = {key: _mapping(summary.get(key)) for key in ("controller_tracking", "gate_ms", "status_counts")}
        result.update(per_lap=_dict_list(raw.get("per_official_lap_tracking")),
                      per_progress_bin=[],
                      solver=dict(termination_counts=_mapping(summary.get("solver_termination_counts")),
                                  by_outcome=_mapping(summary.get("solver_by_mpc_outcome"))))
        rollout = _mapping(summary.get("fixed_command_rollout"))
        result["rollout"] = {key: rollout.get(key) for key in
                             ("status", "windows", "horizon_ms", "endpoint_xy_max_m", "full_path_xy_max_m")}
        result["rollout"]["endpoint_rmse_m"] = rollout.get("endpoint_xy_rmse_m")
        clearance, iterations = {}, {}
        try:
            cycle = self.cycles(run)
            result["per_progress_bin"] = cycle.progress_bins(reference_length)
            values = cycle.values
            gate = values.get("callback_to_gate_ms", np.empty(0))
            gate = gate[np.isfinite(gate) & (gate >= 0)]
            if len(gate):
                counts, edges = np.histogram(gate, bins=20)
                result["gate_histogram"] = [{"from": float(lo), "to": float(hi), "count": int(count)}
                                            for lo, hi, count in zip(edges, edges[1:], counts)]
            for key, factor, percentiles, stats in (
                ("physical_clearance_m", 1000, (0, 1, 50), clearance),
                ("sqp_iterations_attempted", 1, (50, 95, 100), iterations),
            ):
                col = values.get(key, np.empty(0))
                col = col[np.isfinite(col)]
                if len(col):
                    stats.update({{0: "min", 100: "max"}.get(p, f"p{p}"): number(v * factor)
                                  for p, v in zip(percentiles, np.percentile(col, percentiles))})
        except ApiError:
            pass
        result["solver"]["iterations"] = iterations
        result["clearance_mm"] = clearance
        return result

    def laps(self, run: Run) -> list[dict]:
        record = self.record(run, set())
        detail = {row.get("official_lap_index"): row for row in
                  _dict_list(self._inputs(run)[1].get("per_official_lap_tracking"))
                  if type(row.get("official_lap_index")) is int}
        return [{**detail.get(lap["lap"], {}), **lap} for lap in record["laps"]]

    def _recording(self, run: Run) -> tuple[bags.Bag, tuple]:
        stamp = self.bag_stamp(run)
        if not run.bag or not stamp:
            raise ApiError(404, "bag_unavailable", "Run has no readable bag.")
        return _bag(run.bag, stamp), stamp

    def bag(self, run: Run) -> dict:
        with self._data_lock:
            bag, stamp = self._recording(run)
            data = _bag_info(run.bag, stamp)
            r = bag.recording
            return dict(data, duration_s=(r.end_ns - r.start_ns) / 1e9 if r.count else data["duration_s"],
                        start_epoch_s=r.start_ns / 1e9 if r.count else data["start_epoch_s"],
                        messages=r.count, topics=bag.topic_table())

    def topic(self, run: Run, name: str, field: str, limit: int) -> dict:
        with self._data_lock:
            bag, stamp = self._recording(run)
            topics = [t for t in bag.recording.topics.values() if t.name == name and t.decoder is not None]
            if len(topics) != 1:
                raise ApiError(404, "topic_unavailable", "A decodable topic with that name is unavailable.")
            try:
                if topics[0].type in (bags.ODE, bags.POSE, bags.COV):
                    times, values, frame = _pose(run.bag, stamp, name)
                else:
                    times, values = _scalar(run.bag, stamp, name)
                    frame = None
            except bags.BagError as exc:
                raise ApiError(422, "invalid_topic", str(exc)) from exc
        if field:
            if field not in values:
                raise ApiError(400, "invalid_field", "Choose a field from the bag topic table.")
            values = {field: values[field]}
        chosen = minmax(len(times), limit, *values.values())
        return dict(name=name, frame=frame, fields=list(values),
                    t_s=columns((times[chosen] - bag.recording.start_ns) / 1e9),
                    values={key: columns(v[chosen]) for key, v in values.items()})

    def path(self, run: Run, source: str, limit: int) -> dict:
        if source not in POSE_TOPICS:
            raise ApiError(400, "invalid_pose_source", "Choose map_pose, ground_truth, odom or ekf.")
        with self._data_lock:
            bag, stamp = self._recording(run)
            names = {t.name for t in bag.recording.topics.values() if t.count and t.decoder is not None}
            try:
                for name in POSE_TOPICS[source]:
                    if name in names:
                        times, points, frame = _pose(run.bag, stamp, name)
                        if len(times):
                            break
                else:
                    raise ApiError(404, "pose_unavailable", f"No pose samples for {source.replace('_', ' ')}.")
                lap = np.zeros(len(times), dtype=int)
                if LAP_TOPIC in names:
                    at, vals = _scalar(run.bag, stamp, LAP_TOPIC)
                    if len(at):
                        indices = np.searchsorted(at, times, side="right") - 1
                        lap = np.where(indices >= 0, vals["data"][np.maximum(indices, 0)] - vals["data"][0] + 1, 0).astype(int)
            except bags.BagError as exc:
                raise ApiError(422, "invalid_topic", str(exc)) from exc
            speed = np.full(len(times), np.nan)
            if GROUND_TRUTH_TOPIC in names:
                try:
                    stamps, odometry, _ = ((times, points, frame) if name == GROUND_TRUTH_TOPIC
                                           else _pose(run.bag, stamp, GROUND_TRUTH_TOPIC))
                    if "speed" in odometry:
                        speed = sampled_speed(times, stamps, odometry["speed"], 250_000_000)
                except bags.BagError:
                    pass
        metrics = {}
        try:
            cycle = self.cycles(run)
            valid = np.flatnonzero(np.isfinite(cycle.epoch))
            if len(valid):
                order = valid[np.argsort(cycle.epoch[valid], kind="stable")]
                target = times / 1e9
                indices = order[nearest(cycle.epoch[order], target)]
                metrics = {col: cycle.values[col][indices] for col in PATH_METRICS if col in cycle.values}
                if "u_mps" in cycle.values and not np.isfinite(speed).all():
                    forward = sampled_speed(target, cycle.epoch[order], cycle.values["u_mps"][order], 0.25)
                    speed = np.where(np.isfinite(speed), speed, forward)
        except ApiError:
            pass
        if not np.isfinite(speed).all():
            derived = smoothed_pose_speed(times, points["x"], points["y"])
            speed = np.where(np.isfinite(speed), speed, derived)
        finite_speed = speed[np.isfinite(speed)]
        picks = minmax(len(times), limit, points["x"], points["y"], speed, *metrics.values())
        return dict(source=source, frame=frame, t_s=columns((times[picks] - bag.recording.start_ns) / 1e9),
                    **{key: columns(points[key][picks]) for key in ("x", "y", "yaw")},
                    speed=columns(speed[picks]), lap=lap[picks].tolist(),
                    speed_domain=columns(np.percentile(finite_speed, [2, 98])) if len(finite_speed) else None,
                    **({"metrics": {key: columns(val[picks]) for key, val in metrics.items()}} if metrics else {}))

    def checked_bag_parts(self, run: Run) -> tuple[Path, ...]:
        if run.bag is None:
            raise ApiError(400, "missing_bag", "Run has no recorded bag.")
        try:
            return _bag_parts(run.bag)
        except ApiError as exc:
            raise ApiError(400, "missing_bag", exc.message) from exc
