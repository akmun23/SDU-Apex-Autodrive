#!/usr/bin/env python3
"""Score MPC state and one-packet forecasts against recorded IPS and Unity twist.

The world-to-map rigid transform must come from an independent calibration.
A control epoch is paired to the nearest request stamp within 7.5 ms. Stamps
describe bridge requests, so the clock residual is included in the output.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
import ctypes
import gzip
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

REGIONS = {"hairpin": (17.5, 19.8), "chicane": (33.0, 40.0)}
LAP_LINE_M = 38.95
SECTION_EDGES_M = (0., 12., 19., 33., 41.)
EXIT_REGIONS_M = ((0., 1.), (18., 20.), (40., 43.))


class TrackScoring(NamedTuple):
    lap_line: float
    sections: tuple
    exits: tuple
    corners: dict
    minimum_median: float
    maximum_median: float
    plan_percentile_floor: tuple


SCORING = {
    "competition": TrackScoring(LAP_LINE_M, SECTION_EDGES_M, EXIT_REGIONS_M,
        {"hairpin": (14., 20.5)}, .061, .069, ()),
    "practice": TrackScoring(15.85, (0., 6., 11.5, 14., 20., 24.5),
        ((0., 1.), (13., 15.), (25., 27.)),
        {"hairpin": (11.5, 14.), "final_corner": (24.5, 27.)}, .052, np.inf, (.039, .059)),
}
POSE = ("x", "y", "yaw")
MOTION = ("u", "v", "r")
CLEARANCE = ("truth_clearance_m", "mpc_clearance_m", "replay_mpc_clearance_m",
             "mpc_corridor_clearance_m", "replay_mpc_corridor_clearance_m")


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def nearest_indices(stamps, query):
    if len(stamps) == 1:
        return np.zeros(np.shape(query), dtype=int)
    right = np.searchsorted(stamps, query).clip(1, len(stamps) - 1)
    return np.where(query - stamps[right - 1] <= stamps[right] - query, right - 1, right)


def rotate(xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * xy[..., 0] - s * xy[..., 1],
                     s * xy[..., 0] + c * xy[..., 1]), axis=-1)


def transport(pose, odom_at_pose, odom_at_target):
    delta = odom_at_target - odom_at_pose
    xy = pose[:2] + rotate(delta[:2], pose[2] - odom_at_pose[2])
    return np.r_[xy, wrap(pose[2] + delta[2])]


def pose_errors(estimate, truth, track_heading):
    local = rotate(estimate[..., :2] - truth[..., :2], -track_heading)
    return np.column_stack((local, wrap(estimate[..., 2] - truth[..., 2])))


class PathFrame:
    def __init__(self, path):
        points = np.loadtxt(path, delimiter=",")
        if np.linalg.norm(points[0, 1:3] - points[-1, 1:3]) < 1e-4:
            points = points[:-1]
        xy = points[:, 1:3]
        self.length = points[-1, 0] + np.linalg.norm(xy[-1] - xy[0])
        self.station = np.r_[points[:, 0], self.length]
        self.xy = np.vstack((xy, xy[0]))
        self.heading = np.unwrap(np.r_[points[:, 3], points[0, 3]])
        self.tree = cKDTree(xy)
        self.bound_station = np.concatenate((points[:, 0] - self.length, points[:, 0],
                                             points[:, 0] + self.length))
        self.bounds = np.tile(points[:, 7:9], (3, 1))

    def sample(self, station):
        station = np.remainder(station, self.length)
        index = np.searchsorted(self.station, station, side="right") - 1
        ds = self.station[index + 1] - self.station[index]
        fraction = (station - self.station[index]) / ds
        dxy = self.xy[index + 1] - self.xy[index]
        dh = self.heading[index + 1] - self.heading[index]
        return (self.xy[index] + fraction[..., None] * dxy,
                self.heading[index] + fraction * dh, dxy / ds[..., None], dh / ds)

    def project(self, pose):
        station = self.station[self.tree.query(pose[:, :2])[1]]
        for _ in range(8):
            xy, heading, derivative, curvature = self.sample(station)
            error = rotate(pose[:, :2] - xy, -heading)
            metric = rotate(derivative, -heading)[:, 0] - curvature * error[:, 1]
            station += np.clip(error[:, 0] / metric, -.5, .5)
        xy, heading, _, _ = self.sample(station)
        error = rotate(pose[:, :2] - xy, -heading)
        valid = (np.abs(error[:, 0]) < 1e-8) & (np.abs(wrap(pose[:, 2] - heading)) < np.pi / 2)
        return np.remainder(station, self.length), heading, valid

    def world_pose(self, station, lateral, heading_error):
        xy, heading, _, _ = self.sample(station)
        xy += rotate(np.column_stack((np.zeros_like(lateral), lateral)), heading)
        return np.column_stack((xy, wrap(heading + heading_error)))

    def corridor_clearance(self, station, lateral, heading_error):
        station = np.remainder(station, self.length)
        start, end = station - .1, station + .1
        indices = np.searchsorted(self.bound_station, start)
        stops = np.searchsorted(self.bound_station, end, side="right")
        limits = np.minimum(
            np.column_stack([np.interp(start, self.bound_station, side) for side in self.bounds.T]),
            np.column_stack([np.interp(end, self.bound_station, side) for side in self.bounds.T]),
        )
        for i, (first, last) in enumerate(zip(indices, stops)):
            limits[i] = np.minimum(limits[i], self.bounds[first:last].min(axis=0, initial=np.inf))
        sine = np.sin(heading_error)
        half_width = .5 * .273 * np.abs(np.cos(heading_error))
        left = limits[:, 0] - lateral - half_width - np.maximum(.430 * sine, -.080 * sine)
        right = limits[:, 1] + lateral - half_width - np.maximum(-.430 * sine, .080 * sine)
        return np.minimum(left, right)


class FootprintClearance:
    def __init__(self, map_yaml):
        import cv2
        import yaml

        cfg = yaml.safe_load(map_yaml.read_text())
        image = cv2.imread(str(map_yaml.parent / cfg["image"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"{map_yaml}: missing map image")
        self.resolution = cfg["resolution"]
        self.origin = np.asarray(cfg["origin"])
        occupied = image.astype(float) / 255.
        if not cfg.get("negate", 0):
            occupied = 1. - occupied
        free = occupied < cfg["free_thresh"]
        self.distance = self.resolution * (distance_transform_edt(free) -
                                          distance_transform_edt(~free))
        # Sample the perimeter around the rear axle, at half-map-cell spacing.
        x = np.linspace(-.080, .430, 42)
        y = np.linspace(-.273 / 2, .273 / 2, 23)
        self.points = np.asarray([(a, b) for a in x for b in y[[0, -1]]] +
                                 [(a, b) for a in x[[0, -1]] for b in y[1:-1]])

    def __call__(self, poses):
        points = rotate(self.points, poses[:, 2, None]) + poses[:, None, :2]
        cells = rotate(points - self.origin[:2], -self.origin[2]) / self.resolution
        rc = (self.distance.shape[0] - cells[..., 1] - .5, cells[..., 0] - .5)
        return map_coordinates(self.distance, rc, order=1, cval=-self.resolution).min(axis=1)


def channels(rows, fields):
    return np.asarray([[row[key] for key in fields] for row in rows], dtype=float)


def poses_by_stamp(rows):
    return {row["stamp_ns"]: channels([row], POSE)[0] for row in rows}


def paired_ips(ips, unity):
    # IPS is headerless. Associate by recorder arrival, then validate using
    # the separately recorded packet position on Unity odometry.
    arrival = np.asarray([row["bag_time"] for row in ips])
    if not arrival.size:
        raise ValueError("recording has no IPS positions")
    order = np.argsort(arrival)
    stamps = arrival[order]
    query = np.asarray([row["bag_time"] for row in unity])
    nearest = order[nearest_indices(stamps, query)]
    position = channels(ips, ("x", "y", "z"))[nearest]
    agreement = np.linalg.norm(position - channels(unity, ("x", "y", "z")), axis=1)
    valid = (np.abs(arrival[nearest] - query) < .010) & (agreement < .00015)
    return position, agreement, valid


def map_blend(anchors, odom, gain, reset_m):
    result = {}
    last_stamp = None
    for anchor in anchors:
        stamp = anchor["stamp_ns"]
        pose = channels([anchor], POSE)[0]
        if last_stamp in odom and stamp in odom:
            predicted = transport(result[last_stamp], odom[last_stamp], odom[stamp])
            innovation = pose - predicted
            if np.linalg.norm(innovation[:2]) <= reset_m:
                innovation[2] = wrap(innovation[2])
                pose = predicted + gain * innovation
        result[stamp] = pose
        last_stamp = stamp
    return result


def interpolated_pose(stamps, poses, target):
    if target < stamps[0] or target > stamps[-1]:
        return np.full(3, np.nan)
    right = min(np.searchsorted(stamps, target, side="right"), len(stamps) - 1)
    left = right - 1
    fraction = (target - stamps[left]) / (stamps[right] - stamps[left])
    delta = poses[right] - poses[left]
    delta[2] = wrap(delta[2])
    return poses[left] + fraction * delta


def replay_snapshots(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    odom = {int(row["stamp_ns"]): channels([row], POSE)[0] for row in rows}
    plant = {int(row["stamp_ns"]): (
        [float(row[f"plant_{i}"]) for i in range(26)],
        int(row["suspension_initialized"])) for row in rows}
    return odom, plant


def replay_map_poses(current, amcl, ekf, odom, scan_shift_ns):
    """Transport recorded scan corrections with replayed odometry."""
    odom_stamps = sorted(odom)
    odom_poses = np.stack([odom[s] for s in odom_stamps])
    ekf_stamps = sorted(ekf)
    ekf_poses = np.stack([ekf[s] for s in ekf_stamps])
    candidates = []
    for row in amcl:
        stamp = row["stamp_ns"]
        before = interpolated_pose(ekf_stamps, ekf_poses, stamp)
        after = interpolated_pose(odom_stamps, odom_poses, stamp + scan_shift_ns)
        if np.isfinite(before).all() and np.isfinite(after).all():
            candidates.append((row["bag_time"], channels([row], POSE)[0], before, after))
    arrivals = [item[0] for item in candidates]
    corrected = []
    for row in current:
        stamp = row["stamp_ns"]
        if stamp not in ekf or stamp not in odom:
            continue
        end = np.searchsorted(arrivals, row["bag_time"], side="right")
        observed = channels([row], POSE)[0]
        best_error = float("inf")
        for _, pose, before, after in candidates[max(0, end - 4):end]:
            reconstructed = transport(pose, before, ekf[stamp])
            error = np.linalg.norm(reconstructed[:2] - observed[:2])
            if error < best_error:
                # Preserve the recorded localization residual for this update.
                best_error = error
                estimate = transport(pose, after, odom[stamp])
                estimate += observed - reconstructed
        if best_error < .025:
            corrected.append(dict(row, **dict(zip(POSE, estimate))))
    return corrected


def replay_prediction(bag, snapshot, pose, source, target, request_stamps, requests,
                      plant_step, output):
    state = bag.UnitySourcePlantInputC()
    state.state[:], state.suspension_history_initialized = snapshot
    head = np.searchsorted(request_stamps, source, side="right") - 1
    end = np.searchsorted(request_stamps, target, side="right")
    if head < 0:
        return None
    pose = pose.copy()
    elapsed = 0
    for i in range(head, end):
        boundary = target if i + 1 == end else request_stamps[i + 1]
        until = (boundary - source) // 1_000_000
        if until <= elapsed:
            continue
        command = requests[request_stamps[i]]
        state.steering_target_rad = command["sent_steering_norm"] * bag.MAX_STEERING_RAD
        state.throttle_normalized = command["sent_throttle_norm"]
        if not plant_step(ctypes.byref(state), (until - elapsed) * .001, ctypes.byref(output)):
            return None
        pose[:2] += rotate(np.array([output.integrated_body_forward_displacement_m,
                                    output.integrated_body_lateral_displacement_m]), pose[2])
        pose[2] += output.integrated_yaw_delta_rad
        state.state[:] = output.state[:]
        state.suspension_history_initialized = output.suspension_history_initialized
        elapsed = until
    return state, pose


def distribution(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    return {"n": len(values), "bias": float(np.mean(values)),
            "rms": float(np.sqrt(np.mean(values ** 2))),
            "p95_abs": float(np.quantile(np.abs(values), .95)),
            "p99_abs": float(np.quantile(np.abs(values), .99))}


def clearance_minima(columns, selected):
    result = {}
    for key in CLEARANCE:
        if key in columns:
            values = columns[key][selected]
            finite = values[np.isfinite(values)]
            result[key] = float(finite.min()) if finite.size else None
    return result


def summarize_profile(columns):
    bins = np.floor(columns["lap_position_m"] * 2).astype(int)
    profiles = []
    for index in np.unique(bins):
        selected = (bins == index) & (columns["lap"] > 1)
        if np.any(selected):
            profiles.append({
                "start_m": float(index / 2),
                "minimum_clearance": clearance_minima(columns, selected),
                "channels": {key: distribution(value[selected]) for key, value in columns.items()
                             if key.endswith("_error") or key in
                             ("truth_ey_m", "mpc_ey_m", "replay_mpc_ey_m")},
            })
    return profiles


def station_tracking_scatter(columns, length):
    """Interpolate each complete lap to the same stations before pooling."""
    starts = np.arange(0., length, .5)
    centers = .5 * (starts + np.minimum(starts + .5, length))
    laps = []
    for lap in np.unique(columns["lap"]):
        if lap <= 1:
            continue
        use = columns["lap"] == lap
        pos = columns["lap_position_m"][use]
        error = columns["truth_ey_m"][use]
        order = np.argsort(pos)
        pos, error = pos[order], error[order]
        # A partial lap does not contribute a stationary tail or an
        # interpolated interval across a missing section.
        if (len(pos) < 2 or pos[0] > .25 or pos[-1] < length - .25
                or np.max(np.diff(pos)) > .5):
            continue
        laps.append(np.interp(centers, pos, error, period=length))
    return [{"start_m": float(start), "truth_ey_at_station_m": distribution(values)}
            for start, values in zip(starts, np.asarray(laps).reshape(-1, len(starts)).T)]


def summarize_passes(columns, regions=REGIONS):
    passes = []
    lap_numbers = np.unique(columns["lap"])
    for region, (lo, hi) in regions.items():
        in_region = (columns["lap_position_m"] >= lo) & (columns["lap_position_m"] < hi)
        for lap in lap_numbers:
            use = in_region & (columns["lap"] == lap)
            if not np.any(use):
                continue
            lap_position = columns["lap_position_m"][use]
            passes.append({
                "lap": int(lap), "region": region, "samples": int(use.sum()),
                "span_m": [float(lap_position.min()), float(lap_position.max())],
                "minimum_clearance_m": float(columns["truth_clearance_m"][use].min()),
                "minimum_clearance": clearance_minima(columns, use),
                "channels": {key: distribution(values[use]) for key, values in columns.items()
                             if key.endswith("_error")},
            })
    return passes


def diagnostic_plant_input(bag, diag):
    _, _, u, v, r, _, steer, rack, _, throttle = diag["state"]
    internal = diag["plant_internal_state"]
    state = bag.UnitySourcePlantInputC()
    state.state[:] = [u, v + r * bag.COM_TO_REAR_AXLE_M, r,
                      *internal[:10], rack, *internal[10:]]
    state.steering_target_rad = steer
    state.throttle_normalized = throttle
    state.suspension_history_initialized = diag["plant_state_flags"][1]
    return state


def station_on_reference(station, track, reference):
    if reference is track:
        return station
    xy, heading, _, _ = track.sample(station)
    projected, _, valid = reference.project(np.column_stack((xy, heading)))
    if not valid.all():
        raise ValueError("could not register trajectory stations to the scoring line")
    return projected


def plan_clearance_summary(laps, margins, reserve):
    minima = {int(lap): float(np.min(margins[laps == lap])) for lap in np.unique(laps)}
    return {
        "scored_laps": len(minima),
        "scored_plans": len(laps),
        "per_lap_minimum_physical_clearance_m": minima,
        "median_minimum_physical_clearance_m": float(np.median(list(minima.values()))) if minima else None,
        "desired_clearance_reserve_share": float(reserve.mean()) if len(laps) else None,
    }


def corners_at(position, scoring):
    mask = np.zeros(len(position), dtype=bool)
    for lo, hi in scoring.corners.values():
        mask |= (position >= lo) & (position < hi)
    return mask


def track_gate_summary(lap, position, margin, reserve, scoring):
    use = corners_at(position, scoring)
    metrics = plan_clearance_summary(lap[use], margin[use], reserve[use])
    median = metrics["median_minimum_physical_clearance_m"]
    percentiles = [] if not len(margin) else np.percentile(margin, [1, 5, 10, 50]).tolist()
    metrics["plan_clearance_p01_p05_p10_p50_m"] = percentiles
    percentile_pass = not scoring.plan_percentile_floor or (bool(percentiles) and
        percentiles[0] >= scoring.plan_percentile_floor[0] and
        percentiles[2] >= scoring.plan_percentile_floor[1])
    metrics["meets_clearance_thresholds"] = (
        median is not None and scoring.minimum_median <= median <= scoring.maximum_median
        and metrics["desired_clearance_reserve_share"] >= .97 and percentile_pass)
    return metrics


def drive_sectors(data, track, reference, scoring=SCORING["competition"]):
    """Interpolate timing-line crossings and score plans on complete flying laps."""
    truth = data["truth_trace"]
    steps = data["trace"]
    clock = channels(truth, ("ms",))[:, 0]
    stations = station_on_reference(channels(truth, ("s",))[:, 0], track, reference)
    lap_length = reference.length
    relative = np.unwrap((stations - scoring.lap_line) * (2 * np.pi / lap_length)) * (lap_length / (2 * np.pi))
    # The first crossing after moving off the grid starts the flying-lap clock.
    # Retain short periods of reverse motion in elapsed time, using the first
    # forward crossing of each split.
    reach = np.maximum.accumulate(relative)
    changed = np.r_[True, np.diff(reach) > 0.]
    first = (round(reach[0] / lap_length) + 1 if abs(truth[0]["u"]) < .1
             else int(np.ceil(reach[0] / lap_length)))
    complete = np.arange(first, int(np.floor(reach[-1] / lap_length)))
    edges = np.r_[[edge for edge in scoring.sections if edge < lap_length], lap_length]
    split = complete[:, None] * lap_length + edges
    wall_crossings = np.interp(split, reach[changed], clock[changed])
    physics = np.asarray([row.get("physics_ms", row["ms"]) for row in truth])
    crossings = np.interp(split, reach[changed], physics[changed])
    target = channels(steps, ("target_ms",))[:, 0]
    indices = nearest_indices(clock, target)
    matched = np.abs(clock[indices] - target) <= 7.5
    lap = np.floor(relative[indices] / lap_length).astype(int)
    in_lap = np.isin(lap, complete) & matched
    position = relative[indices] % lap_length
    estimates = station_on_reference(channels(steps, ("estimated_s",))[:, 0], track, reference)
    estimate_lp = (estimates - scoring.lap_line) % lap_length
    plan = np.array([row.get("status") in (0, 3) and isinstance(row.get("reserve"), bool)
                     and row.get("plan_margin") is not None for row in steps])
    gate = in_lap & plan
    metrics = track_gate_summary(lap[gate], estimate_lp[gate],
        np.asarray([row["plan_margin"] for row in steps], dtype=float)[gate],
        np.asarray([row.get("reserve", False) for row in steps])[gate], scoring)
    target_u = np.array([row.get("target_u", np.nan) for row in steps])
    driven_u = channels(truth, ("u",))[indices, 0]
    exit_speed = []
    for lo, hi in scoring.exits:
        use = in_lap & (lo <= position) & (position < hi) & (target_u > 0.)
        exit_speed.append(float(np.mean(driven_u[use] / target_u[use])) if use.any() else None)
    controls = None
    if "steering_target" in truth[0]:
        state = channels(truth, ("steering_target", "throttle"))
        lap_ids = np.floor(relative / lap_length).astype(int)
        paired = (lap_ids[:-1] == lap_ids[1:]) & np.isin(lap_ids[1:], complete)
        delta = np.diff(state, axis=0)[paired]
        if len(delta):
            controls = {"step_rms": np.sqrt(np.mean(delta ** 2, axis=0)).tolist(),
                        "step_p99": np.percentile(np.abs(delta), 99, axis=0).tolist()}
    return {
        "section_edges_m": edges.tolist(),
        "scored_lap_s": (np.ptp(crossings, axis=1) / 1000.).tolist(),
        "wall_lap_s": (np.ptp(wall_crossings, axis=1) / 1000.).tolist(),
        "section_ms": np.diff(crossings, axis=1).tolist(),
        "exit_regions_m": scoring.exits,
        "driven_to_target_exit_ratio": exit_speed,
        "hairpin_plans": metrics,
        "applied_commands": controls,
    }


def score_drive(path, track, clearance, station_reference=None, scoring=SCORING["competition"]):
    """Score the source-plant bench at the same target epochs as a bag."""
    data = json.loads(path.read_text())
    truth = data["truth_trace"]
    steps = data["trace"]
    if not truth or not steps:
        raise ValueError(f"{path}: recorded-packet bench trace has no observations")
    truth_ms = np.asarray([row["ms"] for row in truth])
    target_ms = np.asarray([row["target_ms"] for row in steps])
    indices = nearest_indices(truth_ms, target_ms)
    matched = np.abs(truth_ms[indices] - target_ms) <= 7.5
    if not matched.any():
        raise ValueError(f"{path}: no control epochs match the bench packets")
    indices = indices[matched]
    steps = [row for row, use in zip(steps, matched) if use]
    station = channels(truth, ("s",))[indices, 0]
    reference = station_reference or track
    lap_position = (station_on_reference(station, track, reference) - scoring.lap_line) % reference.length
    truth_pose = channels(truth, POSE)[indices]
    tracking = channels(truth, ("ey", "epsi", "u", "r"))[indices]
    estimated = channels(steps, ("estimated_s", "estimated_ey", "estimated_epsi",
                                 "estimated_u", "estimated_r"))
    predicted = track.world_pose(*estimated[:, :3].T)
    _, heading, _, _ = track.sample(station)
    residual = pose_errors(predicted, truth_pose, heading)
    columns = {
        "lap": np.floor((station - scoring.lap_line) / track.length).astype(int) + 1,
        "lap_position_m": lap_position,
        "truth_clearance_m": clearance(truth_pose),
        "mpc_clearance_m": clearance(predicted),
        "mpc_corridor_clearance_m": track.corridor_clearance(*estimated[:, :3].T),
        "truth_ey_m": tracking[:, 0],
        "mpc_ey_m": estimated[:, 1],
        "mpc_ey_error": estimated[:, 1] - tracking[:, 0],
        "mpc_epsi_error": wrap(estimated[:, 2] - tracking[:, 1]),
        "mpc_u_error": estimated[:, 3] - tracking[:, 2],
        "mpc_r_error": estimated[:, 4] - tracking[:, 3],
        "mpc_pose_along_error": residual[:, 0],
        "mpc_pose_lateral_error": residual[:, 1],
        "mpc_pose_heading_error": residual[:, 2],
    }
    return {
        "run": path.stem, "matched_cycles": int(matched.sum()),
        "total_control_predictions": len(target_ms), "laps": data["laps"],
        "contact_ms": data["contact_ms"], "profile_half_meter": summarize_profile(columns),
        "passes": summarize_passes(columns, REGIONS if scoring is SCORING["competition"] else scoring.corners),
        **drive_sectors(data, track, station_reference or track, scoring),
    }


def hairpin_gate(run, track, station_reference=None, scoring=SCORING["competition"]):
    """Score the plan footprint and reserve on the ten flying laps."""
    analysis = run / "analysis"
    report = json.loads((analysis / "report.json").read_text())
    ends = [lap["bag_receipt_end_s"] for lap in report["per_official_lap_tracking"]]
    cutoff = report["summary"].get("scored_through_first_fault_epoch_s")
    scored = []
    with (analysis / "diag.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            time = record["bag_receipt_epoch_s"]
            if cutoff is not None and time > cutoff:
                break
            lap = bisect_right(ends, time)
            if not 1 <= lap < len(ends):
                continue
            diag = record["payload"]
            progress = diag.get("progress_m")
            if progress is None or not np.isfinite(progress):
                continue
            solver = diag.get("solver", {})
            margin = solver.get("physical_minimum_corner_clearance_m")
            reserve = solver.get("desired_clearance_reserve_satisfied")
            if margin is None or not np.isfinite(margin) or not isinstance(reserve, bool):
                continue
            scored.append((lap, progress, margin, reserve))
    lap, progress, margin, reserve = np.asarray(scored, dtype=float).reshape(-1, 4).T
    reference = station_reference or track
    position = (station_on_reference(progress, track, reference) - scoring.lap_line) % reference.length
    summary = track_gate_summary(lap, position, margin, reserve, scoring)
    times = report["summary"].get("recorded_lap_times_s", [])[1:]
    mean_lap = float(np.mean(times)) if times else None
    practice_time_ok = (scoring is not SCORING["practice"] or
                        mean_lap is not None and len(times) == 10 and mean_lap <= 4.855)
    return {
        "run": run.name, **summary,
        "mean_flying_lap_s": mean_lap,
        "passed": (len(ends) == 11 and summary["scored_laps"] == 10 and cutoff is None
                   and summary["meets_clearance_thresholds"] and practice_time_ok),
    }


def score(run, track, clearance, world_to_map, plant_step, details, gain, reset_m,
          replay_dir=None, scan_shift_ns=0, replay_gain=None, scoring=SCORING["competition"]):
    import evaluate_mpc_bag as bag

    data = bag.read_bag(run / "run", {
        bag.GT, bag.IPS, bag.COLLISION, bag.PLANT, bag.ODOM, bag.EKF,
        bag.AMCL_POSE, bag.CURRENT_MAP_POSE, bag.BRIDGE_TIMING,
    })
    truth = sorted(data[bag.GT], key=lambda row: row["stamp_ns"])
    ips, agreement, ips_valid = paired_ips(data[bag.IPS], truth)
    if not ips_valid.any():
        raise ValueError(f"{run}: IPS cannot be associated with Unity odometry")
    stamps = np.asarray([row["stamp_ns"] for row in truth])
    truth_pose = channels(truth, POSE)
    delta = np.asarray(world_to_map)
    transformed = truth_pose.copy()
    transformed[:, :2] = rotate(ips[:, :2], delta[2]) + delta[:2]
    transformed[:, 2] = wrap(truth_pose[:, 2] + delta[2])
    truth_station, truth_heading, projection_valid = track.project(transformed)
    distance = clearance(transformed)
    truth_motion = channels(truth, MOTION)
    truth_motion[:, 1] -= bag.COM_TO_REAR_AXLE_M * truth_motion[:, 2]

    report = json.loads((run / "analysis/report.json").read_text())
    lap_ends = [round(lap["bag_receipt_end_s"] * 1e9) for lap in report["per_official_lap_tracking"]]
    cutoff = report["summary"].get("scored_through_first_fault_epoch_s")
    collision = next((row["bag_time"] for row in data[bag.COLLISION] if row["value"] > 0), None)
    contact_index = (int(nearest_indices(stamps, np.asarray(round(collision * 1e9))))
                     if collision is not None else None)

    odom = poses_by_stamp(data[bag.ODOM])
    ekf = poses_by_stamp(data[bag.EKF])
    map_poses = poses_by_stamp(data[bag.CURRENT_MAP_POSE])
    blended = map_blend(data[bag.CURRENT_MAP_POSE], odom, gain, reset_m)
    plant = {row["stamp_ns"]: row for row in data[bag.PLANT]}
    requests = {row["json"].get("bridge_request_ros_stamp_ns"): row["json"]
                for row in data[bag.BRIDGE_TIMING]
                if row["json"].get("bridge_request_ros_stamp_ns")}
    request_stamps = np.asarray(sorted(requests))
    anchors = sorted(data[bag.AMCL_POSE], key=lambda row: row["stamp_ns"])
    anchor_stamps = np.asarray([row["stamp_ns"] for row in anchors])
    anchor_poses = channels(anchors, POSE)

    records = []
    with (run / "analysis/diag.jsonl").open() as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            if cutoff is not None and record["bag_receipt_epoch_s"] > cutoff:
                break
            diag = record["payload"]
            prediction = diag.get("control_time_prediction", {})
            source = prediction.get("plant_source_stamp_ns", 0)
            target = diag.get("candidate_command_stamp_ns", 0)
            if prediction.get("plant_state_propagated") and target and source:
                records.append((index, source, target, diag))
    epochs = np.asarray([(source, target) for _, source, target, _ in records], dtype=np.int64)
    if not epochs.size:
        raise ValueError(f"{run}: recording has no control-time predictions")
    source_index, target_index = nearest_indices(stamps, epochs).T
    valid = (ips_valid[source_index] & ips_valid[target_index] &
             projection_valid[target_index] & (stamps[source_index] == epochs[:, 0]) &
             (np.abs(stamps[target_index] - epochs[:, 1]) <= 7_500_000))
    if not valid.any():
        raise ValueError(f"{run}: no control epochs match the IPS packets")
    records = [row for row, use in zip(records, valid) if use]
    source_index, target_index = source_index[valid], target_index[valid]
    raw = np.asarray([diag["state"][:5] for _, _, _, diag in records])
    estimated_station = np.asarray([d["progress_m"] for _, _, _, d in records])
    predicted = track.world_pose(estimated_station, raw[:, 0], raw[:, 1])
    truth_ey = rotate(
        transformed[target_index, :2] - track.sample(truth_station[target_index])[0],
        -truth_heading[target_index])[:, 1]
    truth_epsi = wrap(transformed[target_index, 2] - truth_heading[target_index])
    columns = {
        "cycle": np.asarray([index for index, _, _, _ in records]),
        "lap": np.searchsorted(lap_ends, stamps[target_index], side="right") + 1,
        "lap_position_m": np.remainder(truth_station[target_index] - scoring.lap_line, track.length),
        "target_minus_packet_ms": (epochs[valid, 1] - stamps[target_index]) * 1e-6,
        "truth_clearance_m": distance[target_index],
        "mpc_clearance_m": clearance(predicted),
        "mpc_corridor_clearance_m": track.corridor_clearance(estimated_station, raw[:, 0], raw[:, 1]),
        "truth_ey_m": truth_ey,
        "mpc_ey_m": raw[:, 0],
        "truth_epsi_rad": truth_epsi,
        "mpc_ey_error": raw[:, 0] - truth_ey,
        "mpc_epsi_error": wrap(raw[:, 1] - truth_epsi),
    }
    pose_residual = pose_errors(predicted, transformed[target_index], truth_heading[target_index])
    for key, values in zip(("along", "lateral", "heading"), pose_residual.T):
        columns[f"mpc_pose_{key}_error"] = values
    for key, values in zip(MOTION, (raw[:, 2:] - truth_motion[target_index]).T):
        columns[f"mpc_{key}_error"] = values

    stages = ("source_map", "blended_map", "amcl", "raw_odom_delta", "ekf_delta")
    pose_stages = {name: np.full_like(predicted, np.nan) for name in stages}
    source_motion = np.full((len(raw), 3), np.nan)
    next_error = np.full_like(source_motion, np.nan)
    control_delta_error = np.full_like(source_motion, np.nan)
    output = bag.UnitySourcePlantOutputC()
    if replay_dir is not None:
        replay_odom, replay_plant = replay_snapshots(replay_dir / f"{run.name}.csv")
        replay_maps = replay_map_poses(data[bag.CURRENT_MAP_POSE], data[bag.AMCL_POSE],
                                       ekf, replay_odom, scan_shift_ns)
        replay_blend = map_blend(replay_maps, replay_odom,
                                 gain if replay_gain is None else replay_gain, reset_m)
        replay_pose = np.full_like(predicted, np.nan)
        replay_motion = np.full_like(source_motion, np.nan)
        replay_next = np.full_like(source_motion, np.nan)
        replay_source = np.full_like(source_motion, np.nan)
    for j, ((_, source, target, diag), si, ti) in enumerate(zip(records, source_index, target_index)):
        anchor = diag["map_pose_source_stamp_ns"]
        if anchor in odom and source in odom:
            for name, stream in (("source_map", map_poses), ("blended_map", blended)):
                if anchor in stream:
                    pose_stages[name][j] = transport(stream[anchor], odom[anchor], odom[source])
        if anchor_stamps.size:
            i = np.searchsorted(anchor_stamps, source, side="right") - 1
            if i >= 0 and source - anchor_stamps[i] <= 100_000_000:
                a = interpolated_pose(stamps, transformed, anchor_stamps[i])
                pose_stages["amcl"][j] = transport(anchor_poses[i], a, transformed[si])
        if si > 0 and ips_valid[si - 1]:
            for name, stream in (("raw_odom_delta", odom), ("ekf_delta", ekf)):
                if stamps[si - 1] in stream and source in stream:
                    pose_stages[name][j] = transport(
                        transformed[si - 1], stream[stamps[si - 1]], stream[source])
        if source in plant:
            p = plant[source]
            source_motion[j] = [p["u"], p["v_rear"], p["r"]]
            control_delta_error[j] = raw[j, 2:] - source_motion[j] - (
                truth_motion[ti] - truth_motion[si])
        if ti + 1 == len(stamps) or not diag["plant_state_flags"][0]:
            continue
        command = requests.get(int(stamps[ti]))
        if command is None or not 19e6 <= stamps[ti + 1] - stamps[ti] <= 31e6:
            continue
        state = diagnostic_plant_input(bag, diag)
        state.steering_target_rad = command["sent_steering_norm"] * bag.MAX_STEERING_RAD
        state.throttle_normalized = command["sent_throttle_norm"]
        if plant_step(ctypes.byref(state), .025, ctypes.byref(output)):
            u, v, r = output.state[:3]
            next_error[j] = [u, v - bag.COM_TO_REAR_AXLE_M * r, r] - truth_motion[ti + 1]
        if replay_dir is None or anchor not in replay_blend or source not in replay_plant:
            continue
        pose = transport(replay_blend[anchor], replay_odom[anchor], replay_odom[source])
        snapshot = replay_plant[source]
        u, v, r = snapshot[0][:3]
        replay_source[j] = [u, v - bag.COM_TO_REAR_AXLE_M * r, r]
        prediction = replay_prediction(bag, snapshot, pose, source, target, request_stamps,
                                       requests, plant_step, output)
        if prediction is None:
            continue
        state, replay_pose[j] = prediction
        u, v, r = state.state[:3]
        replay_motion[j] = [u, v - bag.COM_TO_REAR_AXLE_M * r, r]
        state.steering_target_rad = command["sent_steering_norm"] * bag.MAX_STEERING_RAD
        state.throttle_normalized = command["sent_throttle_norm"]
        if plant_step(ctypes.byref(state), .025, ctypes.byref(output)):
            u, v, r = output.state[:3]
            replay_next[j] = [u, v - bag.COM_TO_REAR_AXLE_M * r, r] - truth_motion[ti + 1]

    for key, values in zip(MOTION, (source_motion - truth_motion[source_index]).T):
        columns[f"plant_{key}_error"] = values
    for key, values in zip(MOTION, control_delta_error.T):
        columns[f"control_time_delta_{key}_error"] = values
    for key, values in zip(MOTION, next_error.T):
        columns[f"next_packet_{key}_error"] = values
    for name, poses in pose_stages.items():
        residual = pose_errors(poses, transformed[source_index], truth_heading[source_index])
        for key, values in zip(("along", "lateral", "heading"), residual.T):
            columns[f"{name}_{key}_error"] = values
    if replay_dir is not None:
        for name, residual in (
            ("replay_plant", replay_source - truth_motion[source_index]),
            ("replay_mpc", replay_motion - truth_motion[target_index]),
            ("replay_next_packet", replay_next),
        ):
            for key, values in zip(MOTION, residual.T):
                columns[f"{name}_{key}_error"] = values
        residual = pose_errors(replay_pose, transformed[target_index], truth_heading[target_index])
        for key, values in zip(("along", "lateral", "heading"), residual.T):
            columns[f"replay_mpc_pose_{key}_error"] = values
        have_replay = np.isfinite(replay_pose).all(axis=1)
        replay_station, replay_heading, valid = track.project(replay_pose[have_replay])
        selected = np.flatnonzero(have_replay)[valid]
        replay_xy, _, _, _ = track.sample(replay_station[valid])
        replay_ey = np.full(len(raw), np.nan)
        replay_epsi = replay_ey.copy()
        replay_clearance = replay_ey.copy()
        replay_corridor_clearance = replay_ey.copy()
        replay_ey[selected] = rotate(replay_pose[selected, :2] - replay_xy, -replay_heading[valid])[:, 1]
        replay_epsi[selected] = wrap(replay_pose[selected, 2] - replay_heading[valid])
        replay_clearance[selected] = clearance(replay_pose[selected])
        replay_corridor_clearance[selected] = track.corridor_clearance(
            replay_station[valid], replay_ey[selected], replay_epsi[selected])
        columns["replay_mpc_ey_m"] = replay_ey
        columns["replay_mpc_ey_error"] = replay_ey - truth_ey
        columns["replay_mpc_epsi_error"] = wrap(replay_epsi - truth_epsi)
        columns["replay_mpc_clearance_m"] = replay_clearance
        columns["replay_mpc_corridor_clearance_m"] = replay_corridor_clearance

    if details is not None:
        header = ",".join(columns)
        with gzip.open(details / f"{run.name}.csv.gz", "wt") as stream:
            np.savetxt(stream, np.column_stack(tuple(columns.values())),
                       delimiter=",", header=header, comments="", fmt="%.9g")
    return {
        "run": run.name, "ips_associated": int(ips_valid.sum()), "unity_packets": len(truth),
        "ips_nearest_position_disagreement_m": distribution(agreement),
        "first_collision_epoch_s": collision,
        "clearance_near_first_collision_m": None if contact_index is None else
            float(distance[max(0, contact_index - 2):contact_index + 2].min()),
        "matched_cycles": len(records), "total_control_predictions": len(valid),
        "profile_half_meter": summarize_profile(columns),
        "passes": summarize_passes(columns, REGIONS if scoring is SCORING["competition"] else scoring.corners),
        "station_tracking_scatter": station_tracking_scatter(columns, track.length),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--track", choices=SCORING, default="competition")
    parser.add_argument("--station-reference", type=Path,
                        help="Register lap sections to this physical reference for bench or gate scoring")
    parser.add_argument("--map", type=Path)
    parser.add_argument("--world-to-map", type=float, nargs=3,
                        metavar=("X_M", "Y_M", "YAW_RAD"))
    parser.add_argument("--plant-library", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bench", action="store_true", help="Score recorded-packet bench JSON traces")
    mode.add_argument("--hairpin-gate", action="store_true", help="Check trial plan clearance and reserve")
    parser.add_argument("--gain", type=float, default=1., help="Map-pose gain used in the recording")
    parser.add_argument("--replay-gain", type=float, help="Override the map-pose gain for replay")
    parser.add_argument("--reset-distance-m", type=float, default=.3)
    parser.add_argument("--replay-dir", type=Path,
                        help="Directory with odometry_replay --state-csv files named RUN.csv")
    parser.add_argument("--scan-shift-ms", type=float, default=0.,
                        help="Move each recorded AMCL anchor forward on the request clock")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    track = PathFrame(args.trajectory)
    scoring = SCORING[args.track]
    station_reference = PathFrame(args.station_reference) if args.station_reference else track
    if args.hairpin_gate:
        reports = [hairpin_gate(run, track, station_reference, scoring) for run in args.runs]
        args.output.write_text(json.dumps({"runs": reports}, indent=2, allow_nan=False) + "\n")
        for row in reports:
            print(f"{row['run']}: {'pass' if row['passed'] else 'fail'} "
                  f"({row['scored_laps']} scored flying laps)")
        if not all(row["passed"] for row in reports):
            raise SystemExit(1)
        return
    if args.map is None:
        parser.error("state analysis requires --map")
    clearance = FootprintClearance(args.map)
    if args.bench:
        reports = [score_drive(path, track, clearance, station_reference, scoring) for path in args.runs]
        args.output.write_text(json.dumps({"runs": reports}, indent=2, allow_nan=False) + "\n")
        return
    if args.world_to_map is None or args.plant_library is None:
        parser.error("bag analysis requires --world-to-map and --plant-library")
    import evaluate_mpc_bag as bag

    library = ctypes.CDLL(str(args.plant_library.resolve()))
    step = library.unity_source_plant_step_c
    step.argtypes = [ctypes.POINTER(bag.UnitySourcePlantInputC), ctypes.c_double,
                     ctypes.POINTER(bag.UnitySourcePlantOutputC)]
    step.restype = ctypes.c_int
    if args.details is not None:
        args.details.mkdir(parents=True, exist_ok=True)
    reports = []
    for run in args.runs:
        report = score(run, track, clearance, args.world_to_map, step,
                       args.details, args.gain, args.reset_distance_m, args.replay_dir,
                       round(args.scan_shift_ms * 1e6), args.replay_gain, scoring)
        reports.append(report)
        print(f"{run.name}: {report['matched_cycles']} aligned control epochs", flush=True)
    args.output.write_text(json.dumps({"world_to_map": args.world_to_map, "runs": reports},
                                      indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
