#!/usr/bin/env python3
"""Build a footprint-safe, constant-speed initial raceline from a ROS occupancy map.

Example:
    python3 f1tenth_planning/map_tools/generate_geometric_raceline.py --map f1tenth_planning/maps/practice.yaml --output-dir /tmp/practice_seed --direction auto
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from centerline import (DEFAULT_WALL_MARGIN_M, Track, footprint_clearances, load_grid,  # noqa: E402
                        map_to_track, skeleton_cycle, validated_track)
from raceline_optimizer.track.authority import BODY_LIMITS, MapGrid  # noqa: E402
from raceline_optimizer.track.direction import OFFICIAL_DIRECTIONS, canonical_raster, map_identity  # noqa: E402


from raceline_optimizer.track.footprint import geos_footprint_session  # noqa: E402


STEERING_LIMIT_RAD = 0.523598
STEERING_WHEELBASE_M = 0.324
CSV_HEADER = ("s_m", "x_m", "y_m", "psi_rad", "kappa_radpm", "vx_mps",
              "ax_mps2", "d_left_m", "d_right_m")
ERODED_CENTERLINE_CLEARANCE_M = 0.20


def _trace_xy(path: Path, columns: tuple[int, int] | None = None) -> np.ndarray:
    """Read map-frame x/y columns, including headers commented with `#`.

    Headerless x,y is accepted; other headerless layouts require --trace-cols.
    The trace selects travel direction without changing extracted geometry.
    """
    rows: list[list[str]] = []
    commented_headers: list[list[str]] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                header_text = stripped.lstrip("# ").strip()
                if "," in header_text:
                    commented_headers.append(next(csv.reader([header_text])))
                continue
            rows.extend(csv.reader([line]))
    x_names = ("x", "x_m", "position.x", "pose.position.x", "odom_x")
    y_names = ("y", "y_m", "position.y", "pose.position.y", "odom_y")
    headers = commented_headers + (rows[:1] if rows else [])
    header = None
    indices = None
    for candidate in headers:
        normalized = [value.strip().lower() for value in candidate]
        xi = next((normalized.index(n) for n in x_names if n in normalized), None)
        yi = next((normalized.index(n) for n in y_names if n in normalized), None)
        if xi is not None and yi is not None:
            header, indices = candidate, (xi, yi)
            break
    start = 1 if header is not None and rows and rows[0] == header else 0
    if columns is not None:
        if min(columns) < 0 or columns[0] == columns[1]:
            raise ValueError("--trace-cols requires two distinct nonnegative column indexes")
        indices = columns
    elif indices is None and rows:
        # Headerless 2-column x,y is unambiguous. Timestamped/multi-field data
        # must declare its fields instead of silently reading stamp as x.
        try:
            [float(value.strip()) for value in rows[0]]
        except ValueError:
            start = 1
        else:
            if len(rows[0]) > 2:
                raise ValueError(
                    "Headerless multi-column driven trace is ambiguous; provide "
                    "a named x,y header or --trace-cols X_INDEX Y_INDEX")
            if len(rows[0]) < 2:
                raise ValueError("Driven trace rows need x,y columns")
        indices = (0, 1)
    if not rows:
        raise ValueError(f"Driven trace has no data rows: {path}")

    points_list: list[list[float]] = []
    for row in rows[start:]:
        try:
            assert indices is not None
            point = [float(row[indices[0]].strip()), float(row[indices[1]].strip())]
            if len(point) == 2 and np.all(np.isfinite(point)):
                points_list.append(point)
        except (ValueError, IndexError):
            continue
    points = np.asarray(points_list, dtype=float)
    if len(points) < 4:
        raise ValueError(f"Driven trace needs at least 4 finite x,y rows: {path}")
    # Drop stationary duplicates, which otherwise make progress direction noisy.
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1.e-4]
    points = points[keep]
    if len(points) < 4:
        raise ValueError(f"Driven trace has fewer than 4 distinct poses: {path}")
    return points


def _resample_trace(trace: np.ndarray, spacing: float = .1) -> np.ndarray:
    segment = np.linalg.norm(np.diff(trace, axis=0), axis=1)
    distance = np.r_[0., np.cumsum(segment)]
    keep = np.r_[True, np.diff(distance) > 1.e-8]
    distance, trace = distance[keep], trace[keep]
    if len(distance) < 2 or distance[-1] < .3:
        raise ValueError("Driven trace has insufficient traveled distance to infer direction")
    query = np.arange(0., distance[-1], spacing)
    if not len(query) or distance[-1] - query[-1] > .02 * spacing:
        query = np.r_[query, distance[-1]]
    return np.column_stack((np.interp(query, distance, trace[:, 0]),
                            np.interp(query, distance, trace[:, 1])))


def _infer_trace_direction(track: Track, trace: np.ndarray) -> tuple[str, dict]:
    trace = _resample_trace(trace)
    projections = []
    previous_s = None
    for x, y in trace:
        projection = track.project(float(x), float(y), previous_s=previous_s)
        if projection is not None:
            previous_s = projection
            projections.append(previous_s)
    if len(projections) < 4:
        raise ValueError("Driven trace does not project reliably onto the extracted loop")
    progress = np.diff(projections)
    # Trace was spatially resampled, so this cutoff removes projection jitter
    # while retaining ordinary 40 Hz odometry motion after distance resampling.
    moving = progress[np.abs(progress) >= .035]
    if len(moving) < 3 or abs(float(np.sum(moving))) < .02 * track.length:
        raise ValueError("Driven trace is too short or directionally ambiguous")
    forward = float(np.sum(np.maximum(moving, 0.)))
    backward = float(np.sum(np.maximum(-moving, 0.)))
    current = _signed_direction(track.xy)
    confidence = float(max(forward, backward) / max(forward + backward, 1.e-12))
    if confidence < .55:
        raise ValueError("Driven trace progress is directionally ambiguous")
    direction = current if forward > backward else (
        "clockwise" if current == "counterclockwise" else "counterclockwise")
    return direction, {
        "trace_points_projected": len(projections),
        "trace_resampling_spacing_m": .1,
        "track_extractor_direction": current,
        "trace_forward_progress_m": forward,
        "trace_backward_progress_m": backward,
        "trace_direction_confidence": confidence,
        "trace_coordinate_note": "sensor odometry treated as approximate map-frame x,y",
    }


def _signed_direction(xy: np.ndarray) -> str:
    x, y = xy[:, 0], xy[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return "counterclockwise" if area2 >= 0. else "clockwise"


def _dense_footprint_check(grid: MapGrid, track: Track, *, conservative: bool = False) -> dict:
    # Check poses no farther apart than one third of a map cell. Subtract a
    # motion bound between poses (translation plus corner rotation), in addition
    # to the conservative correction between the footprint probes.
    ds = min(.02, grid.resolution / 3.)
    count = max(1, int(math.ceil(track.length / ds)))
    query_s = np.arange(count, dtype=float) * (track.length / count)
    pose = np.asarray([track.at(float(s)) for s in query_s])
    heading = pose[:, 2]
    pose_step = track.length / count
    if conservative:
        translation, yaw = _pose_rates(track)
        radius = math.hypot(max(map(abs, BODY_LIMITS[:2])), max(map(abs, BODY_LIMITS[2:])))
        motion_bound = .5 * pose_step * (translation + radius * yaw)
        with geos_footprint_session(grid.free, grid.resolution, grid.origin, grid.yaw,
                                    BODY_LIMITS, binary_candidates=True) as distance:
            clearance = distance(pose[:, :2], heading) - DEFAULT_WALL_MARGIN_M - motion_bound
    else:
        next_heading = np.roll(heading, -1)
        yaw_step = np.abs((next_heading - heading + math.pi) % (2. * math.pi) - math.pi)
        motion_bound = .5 * (pose_step + .5 * np.max(yaw_step))
        clearance = footprint_clearances(grid, pose) - motion_bound
    min_clearance = float(np.min(clearance))
    if not math.isfinite(min_clearance) or min_clearance < 0.:
        raise ValueError(
            "rear-axle footprint plus 0.050 m wall margin is unsafe on the "
            f"dense map-resolution sweep (minimum signed clearance {min_clearance:.4f} m)")
    return {
        "rear_axle_footprint_margin_safe": True,
        "footprint_margin_m": DEFAULT_WALL_MARGIN_M,
        "minimum_signed_footprint_clearance_m": min_clearance,
        "footprint_check_pose_spacing_m": pose_step,
        "footprint_check_poses": count,
        "footprint_source": ("filled map cells against rear-axle rectangle" if conservative else
                             "centerline production rear-axle footprint probes; 0.510 x 0.273 m body"),
        "between_pose_motion_bound_m": motion_bound,
    }


def _pose_rates(track: Track) -> tuple[float, float]:
    ds = np.diff(np.r_[track.s, track.length])
    delta = np.roll(track.xy, -1, axis=0) - track.xy
    yaw = (np.roll(track.heading, -1) - track.heading + math.pi) % (2. * math.pi) - math.pi
    if not np.all(np.isfinite(ds)) or np.any(ds <= 0.):
        raise ValueError("invalid station spacing in reshaped line")
    rates = float(np.max(np.linalg.norm(delta, axis=1) / ds)), float(np.max(np.abs(yaw) / ds))
    if not all(map(math.isfinite, rates)):
        raise ValueError("nonfinite motion in reshaped line")
    return rates


def _continuous_steering_bound(track: Track) -> float:
    # Bound curvature of the same periodic cubic used for exported node
    # headings. On each interval the quadratic velocity and linear
    # acceleration lie in the convex hulls of their Bernstein controls.
    stations = np.r_[track.s, track.length]
    cs = CubicSpline(stations, np.vstack((track.xy, track.xy[0])), bc_type="periodic")
    v, a = cs(stations, 1), cs(stations, 2)
    v0, v2 = v[:-1], v[1:]
    a0, a1 = a[:-1], a[1:]
    v1 = v0 + .5 * np.diff(stations)[:, None] * a0
    forward = (v0 + v2)
    length = np.linalg.norm(forward, axis=1)
    if np.any(length <= 0.) or not np.all(np.isfinite(length)):
        return math.inf
    forward /= length[:, None]
    speed_lb = np.minimum.reduce([(w*forward).sum(axis=1) for w in (v0, v1, v2)])
    if not np.all(np.isfinite(speed_lb)) or np.any(speed_lb <= 0.):
        return math.inf
    def cross(u, w):
        return u[:, 0]*w[:, 1] - u[:, 1]*w[:, 0]
    # The bilinear product of degree 2 and degree 1 has degree 3.
    c0, c3 = cross(v0, a0), cross(v2, a1)
    c1 = (cross(v0, a1) + 2.*cross(v1, a0)) / 3.
    c2 = (cross(v2, a0) + 2.*cross(v1, a1)) / 3.
    kappa_bound = np.max(np.maximum.reduce([np.abs(c) for c in (c0, c1, c2, c3)]) / speed_lb**3)
    return math.atan(STEERING_WHEELBASE_M * kappa_bound)


def _curvature_candidate(grid: MapGrid, track: Track, spacing: float) -> Track:
    """Propose a gentler loop by moving the centerline across the corridor."""
    # Fix the solve order by position so cyclic reindexing does not change it.
    start = int(np.lexsort(track.xy.T[::-1])[0])
    xy = np.roll(track.xy, -start, axis=0)
    heading = np.roll(track.heading, -start)
    normals = np.column_stack((-np.sin(heading), np.cos(heading)))
    left, right = grid.side_clearances(xy, heading).T
    # Limit how far the proposal can leave the original corridor. These are
    # search bounds only; the rear-axle footprint is checked on the final line.
    travel = np.clip(np.column_stack((right, left)) - STEERING_WHEELBASE_M, 0., STEERING_WHEELBASE_M)
    travel[:, 0] *= -1.
    target = .87 * math.tan(STEERING_LIMIT_RAD) / STEERING_WHEELBASE_M

    def objective(offset):
        points = xy + normals * offset[:, None]
        w = np.roll(points, -1, axis=0) - points
        v = np.roll(w, 1, axis=0)
        z = v + w
        v2, w2, z2 = ((edge * edge).sum(axis=1) + 1.e-10 for edge in (v, w, z))
        inv = 2. / np.sqrt(v2 * w2 * z2)
        k = inv * (v[:, 0]*w[:, 1] - v[:, 1]*w[:, 0])
        excess = np.maximum(0., np.abs(k) - target)
        dk = (2. * excess * np.sign(k))[:, None]
        gv = dk * (inv[:, None]*np.column_stack((w[:, 1], -w[:, 0]))
                   - k[:, None]*(v/v2[:, None] + z/z2[:, None]))
        gw = dk * (inv[:, None]*np.column_stack((-v[:, 1], v[:, 0]))
                   - k[:, None]*(w/w2[:, None] + z/z2[:, None]))
        grad = gv - gw - np.roll(gv, -1, axis=0) + np.roll(gw, 1, axis=0)
        return (excess @ excess + .001*(offset @ offset),
                (grad * normals).sum(axis=1) + .002*offset)

    result = minimize(objective, np.zeros(len(xy)), jac=True, method="L-BFGS-B",
                      bounds=travel,
                      options={"ftol": 1.e-11, "gtol": 1.e-7, "maxcor": 20})
    if not np.all(np.isfinite(result.x)) or not math.isfinite(float(result.fun)):
        raise ValueError("curvature reshaping produced a nonfinite candidate")
    # Smooth the residual grid-scale ripples before checking exported geometry.
    sigma = spacing / (track.length / len(xy))
    points = gaussian_filter1d(xy + normals*result.x[:, None], sigma, axis=0, mode="wrap")
    candidate = validated_track(grid, points, spacing, "curvature reshaping", smoothing=0.)
    # Conservative topology screen: potentially overlapping non-neighbor
    # chord boxes are rejected rather than relying on near-collinear predicates.
    xy = candidate.xy
    end = np.roll(xy, -1, axis=0)
    max_chord = np.linalg.norm(end - xy, axis=1).max()
    for i, j in cKDTree((xy + end) / 2.).query_pairs(max_chord + 1.e-9):
        if j - i in (1, len(xy) - 1):
            continue
        if ((np.minimum(xy[i], end[i]) <= np.maximum(xy[j], end[j]) + 1.e-9).all()
                and (np.minimum(xy[j], end[j]) <= np.maximum(xy[i], end[i]) + 1.e-9).all()):
            raise ValueError("curvature reshaping could create a loop crossing")
    return candidate


def _extract_centerline(grid: MapGrid, spacing: float):
    """Use the normal skeleton extraction, then a wall-eroded skeleton fallback."""
    try:
        return map_to_track(grid, spacing=spacing), {
            "method": "centerline.map_to_track",
            "eroded_clearance_threshold_m": None,
        }
    except ValueError as primary_error:
        try:
            # Removing wall-adjacent pixels before skeletonization prevents
            # one-cell gaps and wall tips from joining the medial skeleton.
            pixels = skeleton_cycle(
                grid.clearance >= ERODED_CENTERLINE_CLEARANCE_M)
            centerline_xy = grid.pixel_to_world(pixels[:, 0], pixels[:, 1])
            track = validated_track(
                grid, centerline_xy, spacing,
                f"eroded-free-space skeleton ({ERODED_CENTERLINE_CLEARANCE_M:.2f} m)")
            return track, {
                "method": "clearance-eroded free-space skeleton",
                "eroded_clearance_threshold_m": ERODED_CENTERLINE_CLEARANCE_M,
                "centerline_rejection": str(primary_error),
            }
        except (ValueError, nx.NetworkXException) as fallback_error:
            raise ValueError(
                "centerline extraction rejected its raw-free-space cycle and the "
                f"{ERODED_CENTERLINE_CLEARANCE_M:.2f} m eroded skeleton failed: "
                f"{fallback_error}; original: {primary_error}") from fallback_error


def _save_map_plot(grid: MapGrid, track: Track, path: Path, direction: str) -> None:
    import cv2

    image = cv2.cvtColor(grid.image, cv2.COLOR_GRAY2BGR)
    rc = grid.world_to_pixel(np.vstack([track.xy, track.xy[0]]))
    points = np.rint(rc[:, ::-1]).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(image, [points], isClosed=True, color=(35, 45, 230),
                  thickness=max(1, int(round(.045 / grid.resolution))),
                  lineType=cv2.LINE_AA)
    start_rc = grid.world_to_pixel(track.xy[0])
    start = tuple(np.rint(start_rc[::-1]).astype(int))
    cv2.circle(image, start, max(2, int(round(.10 / grid.resolution))),
               (230, 100, 25), -1, lineType=cv2.LINE_AA)
    label = f"Initial raceline | {direction} | rear axle"
    font_scale = .65
    thickness = 2
    (text_width, text_height), _ = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    if text_width > image.shape[1] - 20:
        font_scale *= (image.shape[1] - 20) / text_width
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    baseline = text_height + 8
    cv2.putText(image, label, (10, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (30, 30, 30), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, label, (10, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write map plot: {path}")


def build(args: argparse.Namespace) -> dict:
    yaml_path = args.map.expanduser().resolve()
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    image_path = Path(config["image"])
    if not image_path.is_absolute():
        image_path = yaml_path.parent / image_path
    grid = load_grid(image_path, config)
    metric = dict(resolution=grid.resolution, origin=[*(0. if x == 0. else float(x) for x in grid.origin),
                0. if grid.yaw == 0. else grid.yaw], negate=int(bool(config.get("negate", 0))),
                  occupied_thresh=float(config.get("occupied_thresh", .65)),
                  free_thresh=float(config.get("free_thresh", .25)), mode="trinary")
    certified = OFFICIAL_DIRECTIONS.get(map_identity(canonical_raster(grid.image), metric))
    if certified and args.direction not in ("auto", certified):
        raise ValueError(f"The approved driving direction for this map is {certified}.")
    if not certified and args.direction == "auto" and not args.driven_trace:
        raise ValueError("No approved direction for this map. Supply a driven trace or the known direction.")
    spacing = min(.12, grid.resolution * 2.4)
    track, extraction = _extract_centerline(grid, spacing)

    direction_evidence: dict = {}
    if args.direction == "auto":
        if args.driven_trace:
            chosen, direction_evidence = _infer_trace_direction(
                track, _trace_xy(
                    args.driven_trace.expanduser().resolve(),
                    tuple(args.trace_cols) if args.trace_cols else None))
            if certified and chosen != certified:
                raise ValueError(f"The driven trace disagrees with the approved {certified} direction.")
            direction_reason = "inferred from projected sensor odometry trace"
        else:
            chosen = certified
            direction_reason = "approved racing direction of this map"
    else:
        chosen = args.direction
        direction_reason = "explicit --direction selection"
    original = track
    if _signed_direction(track.xy) != chosen:
        track = track.reversed()

    def steering(line):
        return math.atan(STEERING_WHEELBASE_M * float(np.max(np.abs(line.kappa))))

    max_steering = steering(track)
    if not math.isfinite(max_steering) or max_steering > STEERING_LIMIT_RAD + 1.e-9:
        candidate = _curvature_candidate(grid, original, spacing)
        if _signed_direction(candidate.xy) != _signed_direction(original.xy):
            raise ValueError("curvature reshaping changed loop winding")
        if _signed_direction(candidate.xy) != chosen:
            candidate = candidate.reversed()
        bound = _continuous_steering_bound(candidate)
        _, yaw_rate = _pose_rates(candidate)
        interpolated_steering = math.atan(STEERING_WHEELBASE_M * yaw_rate)
        if (not math.isfinite(bound)
                or max(bound, interpolated_steering) > STEERING_LIMIT_RAD - 1.e-9):
            raise ValueError(
                f"extracted geometry requires {max_steering:.6f} rad steering, "
                f"source limit is {STEERING_LIMIT_RAD:.6f} rad; curvature reshaping could not meet it")
        extraction["curvature_reshaped"] = True
        extraction["continuous_steering_upper_bound_rad"] = bound
        track = candidate
        max_steering = steering(track)
    max_abs_kappa = float(np.max(np.abs(track.kappa)))
    clearance_result = _dense_footprint_check(grid, track, conservative=bool(extraction.get("curvature_reshaped")))

    side = grid.side_clearances(track.xy, track.heading)
    speed = float(args.speed)
    samples = np.column_stack((track.s, track.xy, track.heading, track.kappa,
                               np.full(len(track.s), speed), np.zeros(len(track.s)), side))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "initial_raceline.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("# " + CSV_HEADER[0], *CSV_HEADER[1:]))
        writer.writerows((f"{v:.9f}" for v in row) for row in samples)
    plot_path = output_dir / "map.png"
    _save_map_plot(grid, track, plot_path, chosen)

    report = {
        "result": "completed",
        "map_yaml": str(yaml_path),
        "map_image": str(image_path.resolve()),
        "raceline_csv": str(csv_path),
        "map_plot_png": str(plot_path),
        "direction": chosen,
        "direction_reason": direction_reason,
        "direction_evidence": direction_evidence,
        "geometry_extraction": extraction,
        "track_length_m": float(track.length),
        "sample_count": int(len(track.s)),
        "map_resolution_m": float(grid.resolution),
        "speed_mps": speed,
        "speed_profile": "constant requested baseline; not a lap-time optimum",
        "ax_mps2": 0.0,
        "wall_distances": "raw map distances along path normals; no car width or margin subtracted",
        "steering_check": {
            "source_steering_limit_rad": STEERING_LIMIT_RAD,
            "source_steering_wheelbase_m": STEERING_WHEELBASE_M,
            "equivalent_abs_curvature_limit_inv_m": math.tan(STEERING_LIMIT_RAD) / STEERING_WHEELBASE_M,
            "maximum_abs_curvature_inv_m": max_abs_kappa,
            "maximum_required_bicycle_steering_rad": max_steering,
            "within_source_steering_limit": True,
        },
        "physical_limits": "No tire, acceleration, friction, or lap-time limits guessed or applied.",
        **clearance_result,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, required=True,
                        help="ROS map YAML (its image path is resolved relative to it)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="directory for initial_raceline.csv, map.png, report.json")
    parser.add_argument("--speed", type=float, default=1.2,
                        help="constant baseline speed in m/s (default: 1.2)")
    parser.add_argument("--direction", choices=("auto", "clockwise", "counterclockwise"),
                        default="auto", help="auto uses the approved direction or a driven trace; explicit values must agree on official maps")
    parser.add_argument("--driven-trace", type=Path,
                        help="optional sensor odometry CSV with approximate map-frame x,y")
    parser.add_argument("--trace-cols", nargs=2, type=int,
                        metavar=("X_INDEX", "Y_INDEX"),
                        help="0-based x,y columns for a headerless trace")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0.:
        parser.error("--speed must be finite and positive")
    if args.trace_cols and not args.driven_trace:
        parser.error("--trace-cols requires --driven-trace")
    if args.driven_trace and args.direction != "auto":
        parser.error("--driven-trace is only used with --direction auto")
    try:
        report = build(args)
    except (OSError, ImportError, KeyError, RuntimeError, TypeError,
            ValueError, yaml.YAMLError) as exc:
        print(f"build_mapped_raceline: rejected map: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
