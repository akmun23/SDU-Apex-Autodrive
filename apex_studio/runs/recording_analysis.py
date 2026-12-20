"""Read-only comparisons derived from recording geometry and native ROS headers."""
from __future__ import annotations

import csv
import math

import numpy as np

from apex_studio.core.paths import ApiError, read_bounded
from apex_studio.core.telemetry import columns
from apex_studio.maps.catalog import MAX_CSV, parse_raceline
from apex_studio.runs import bags
from apex_studio.runs.catalog import GROUND_TRUTH_TOPIC, _mapping

ESTIMATE = '/current_map_pose'
TRUTH = GROUND_TRUTH_TOPIC
MAX_DRAW = 1600
MAX_TRACK_POINTS = 512
MAX_COORDINATE_M = 1_000_000  # Defensive bound for malformed recorded geometry.
MAX_TRUTH_GAP_NS = 50_000_000
TRACK_METHOD = 'Unsigned shortest XY distance to any recorded raceline segment, from up to 512 points spread across the available path.'
LOC_METHOD = 'XY position difference at native ROS Header time. Ground truth is matched exactly or interpolated only between adjacent samples no more than 50 ms apart. No extrapolation or recorder-time matching.'


def _transform(runtime, manifest, raw):
    if raw is not None:
        fields = raw.split(',') if len(raw) <= 150 else []
        try:
            vals = tuple(float(v) for v in fields)
        except ValueError:
            vals = ()
        if len(vals) != 3 or not all(math.isfinite(v) and abs(v) <= 100_000 for v in vals):
            raise ApiError(400, 'invalid_world_to_map', 'Use three finite numbers: x and y in metres, yaw in radians.')
        return vals, 'User-provided world-to-map alignment for this view'
    if manifest.get('sealed_before_launch') is not True:
        return None, None
    entry = _mapping(runtime.get('world_to_map'))
    values = tuple(entry.get(k) for k in ('x_m', 'y_m', 'yaw_rad'))
    source = entry.get('source')
    if (isinstance(source, str) and 0 < len(source.strip()) <= 160
            and all(type(v) in (int, float) and abs(v) <= 100_000 for v in values)):
        return values, f"Run manifest: {source.strip()}"
    return None, None


def _sample(length, max_points=MAX_DRAW):
    return np.linspace(0, length - 1, min(length, max_points), dtype=np.int64)


def _path(raw, topic, epoch, transform=None, source=None):
    if not raw or not raw['frame'] or not len(raw['x']):
        return None, None
    xy = np.column_stack((raw['x'], raw['y']))
    if np.any(np.abs(xy) > MAX_COORDINATE_M):
        return None, None
    frame = raw['frame']
    if frame == 'world' and transform is not None:
        x, y, yaw = transform
        c, s = math.cos(yaw), math.sin(yaw)
        xy = xy @ np.array([[c, s], [-s, c]]) + [x, y]
        frame = 'map'
    else:
        source = None
    ns = raw['recorder_ns']
    picks = _sample(len(xy))
    gaps = np.r_[False, (np.diff(ns) > 250_000_000) | (np.diff(ns) < 0)]
    break_count = np.cumsum(gaps)[picks]
    path = dict(topic=topic, frame=frame, native_frame=raw['frame'], transform_source=source,
                t_s=columns((ns[picks] - epoch) / 1e9), x=columns(xy[picks, 0]), y=columns(xy[picks, 1]),
                break_at=np.r_[False, np.diff(break_count) > 0].tolist(), samples=len(xy), limited=raw['limited'])
    return path, xy


def _reference(runs, manifest):
    runtime = _mapping(manifest.get('runtime'))
    original = _mapping(runtime.get('trajectory'))
    sha = original.get('sha256') or manifest.get('trajectory_sha256')
    if not isinstance(sha, str) or len(sha) != 64:
        return None, None, 'This recording does not identify its run raceline by SHA-256.'
    try:
        record, path = runs.reference(manifest)
        if path is None:
            return None, None, 'The recorded raceline is not available in this checkout or workspace.'
        roots = (runs.maps.repo, runs.maps.workspace)
        root = next(r for r in roots if path.is_relative_to(r))
        stats, values = parse_raceline(read_bounded(root, path.relative_to(root).as_posix(), MAX_CSV))
    except (ApiError, OSError, StopIteration, ValueError, csv.Error):
        return None, None, 'The recorded raceline could not be read.'
    if stats['sha256'] != sha:
        return None, None, 'The available raceline no longer matches the recording.'
    vertices = np.column_stack((values['x'], values['y']))
    if np.any(np.abs(vertices) > MAX_COORDINATE_M):
        return None, None, 'The recorded raceline geometry is outside the supported coordinate range.'
    picks = _sample(len(vertices))
    return (dict(name=record.get('name') or path.name, map_id=record.get('map_id'),
                 x=columns(vertices[picks, 0]), y=columns(vertices[picks, 1]), sha256=sha), vertices, None)


def _summary(series, times, *, source, method, xy):
    if not len(series):
        return dict(status='unavailable', reason='No usable samples for this comparison.', source=source, method=method)
    picks = _sample(len(series))
    peak = int(np.argmax(series))
    return dict(status='ready', reason=None, source=source, method=method, samples=len(series),
                t_s=columns(times[picks]), error_m=columns(series[picks]), median_m=float(np.median(series)),
                p95_m=float(np.percentile(series, 95)), max_m=float(series[peak]),
                peak_point=dict(x=float(xy[peak, 0]), y=float(xy[peak, 1]), t_s=float(times[peak])))


def _polyline_distance(vertices, poses):
    sx, sy = np.ascontiguousarray(vertices.T)
    dx, dy = np.roll(sx, -1) - sx, np.roll(sy, -1) - sy
    length = dx * dx + dy * dy
    nonzero = length > 0  # Duplicate endpoints still represent their vertex.
    output = np.empty(len(poses))
    for i, (px, py) in enumerate(poses):
        x, y = px - sx, py - sy
        fraction = np.clip(np.divide(x*dx + y*dy, length, out=np.zeros_like(length), where=nonzero), 0, 1)
        output[i] = math.sqrt(float(np.min((x - fraction*dx)**2 + (y - fraction*dy)**2)))
    return output


def _unique_stamps(raw):
    positive = np.flatnonzero(raw['stamps'] > 0)
    stamps, first, count = np.unique(raw['stamps'][positive], return_index=True, return_counts=True)
    return stamps[count == 1], positive[first[count == 1]]


def _directional_error(yaw_a, yaw_b, weight, delta, times, yaw_offset):
    # Interpolate on the circle. An antipodal pair has no unique shorter arc.
    arc = np.arctan2(np.sin(yaw_b - yaw_a), np.cos(yaw_b - yaw_a))
    valid = np.isfinite(arc) & (np.abs(arc) < math.pi - 1e-12)
    yaw = yaw_a[valid] + weight[valid]*arc[valid] + yaw_offset
    if not len(yaw):
        return None
    dx, dy = delta[valid].T
    c, s = np.cos(yaw), np.sin(yaw)
    forward, left = c*dx + s*dy, -s*dx + c*dy
    picks = _sample(len(yaw))

    def stats(error):
        return dict(signed_m=columns(error[picks]), signed_median_m=float(np.median(error)),
                    p95_abs_m=float(np.percentile(np.abs(error), 95)))

    return dict(samples=len(yaw), t_s=columns(times[valid][picks]),
                forward=stats(forward), left=stats(left))


def _localization(estimate, truth, estimate_xy, truth_xy, epoch, truth_yaw_offset=0.0):
    for raw in (estimate, truth):
        headers = raw['stamps'][raw['stamps'] > 0]
        if np.any(np.diff(headers) < 0):
            return dict(status='unavailable',
                        reason='A pose stream went backwards in native ROS time; different clock epochs were not mixed.',
                        method=LOC_METHOD)
    left_clock, left = _unique_stamps(estimate)
    right_clock, right = _unique_stamps(truth)
    if not len(left_clock) or not len(right_clock):
        return dict(status='unavailable', reason='No usable, unambiguous ROS Header timestamps in both streams.', method=LOC_METHOD)
    # Conflicting GT stamps may not be interpolated across. Use the complete
    # set (ambiguities carry sentinel index -1) to select adjacent samples.
    raw_clock = truth['stamps'][truth['stamps'] > 0]
    all_clock, count = np.unique(raw_clock, return_counts=True)
    right_samples = np.full(len(all_clock), -1, dtype=np.int64)
    right_samples[count == 1] = right
    next_idx = np.searchsorted(all_clock, left_clock).clip(0, len(all_clock) - 1)
    prev_idx = (next_idx - 1).clip(0)
    exact = all_clock[next_idx] == left_clock
    time_a, time_b = all_clock[prev_idx], all_clock[next_idx]
    valid_pair = (time_a < left_clock) & (left_clock < time_b) & (time_b - time_a <= MAX_TRUTH_GAP_NS)
    sampled = (right_samples[next_idx] >= 0) & (exact | (valid_pair & (right_samples[prev_idx] >= 0)))
    if not sampled.any():
        return dict(status='unavailable', reason='No exact matches or sufficiently close bracketing ground-truth samples at native ROS Header times.', method=LOC_METHOD,
                    matched_estimates=0, matched_truth=0, eligible_estimates=len(left_clock), eligible_truth=len(right_clock))
    lo, hi = prev_idx[sampled], next_idx[sampled]
    lo = np.where(exact[sampled], hi, lo)
    duration = all_clock[hi] - all_clock[lo]
    weight = np.divide(left_clock[sampled] - all_clock[lo], duration,
                       out=np.zeros(len(lo)), where=duration > 0)
    a, b = truth_xy[right_samples[lo]], truth_xy[right_samples[hi]]
    points = a + weight[:, None]*(b - a)
    chosen = left[sampled]
    ordering = np.argsort(estimate['recorder_ns'][chosen], kind='stable')
    delta = (estimate_xy[chosen] - points)[ordering]
    times = (estimate['recorder_ns'][chosen][ordering] - epoch) / 1e9
    answer = _summary(np.linalg.norm(delta, axis=1), times, source='estimate', method=LOC_METHOD, xy=points[ordering])
    yaw = truth.get('yaw')
    directional = None if yaw is None else _directional_error(
        yaw[right_samples[lo]][ordering], yaw[right_samples[hi]][ordering],
        weight[ordering], delta, times, truth_yaw_offset)
    return dict(answer, directional=directional, matched_estimates=len(chosen), matched_truth=len(np.unique(np.r_[lo, hi])),
                eligible_estimates=len(left_clock), eligible_truth=len(right_clock))


def analyze_recording(runs, run, override=None):
    with runs._data_lock:
        manifest, *_ = runs._inputs(run)
        runtime = _mapping(manifest.get('runtime'))
        transform, source = _transform(runtime, manifest, override)
        reference, vertices, reference_reason = _reference(runs, manifest)
        bag, _ = runs._recording(run)
        try:
            poses = bag.stamped_poses((ESTIMATE, TRUTH))
        except (OSError, bags.BagError) as exc:
            raise ApiError(422, 'invalid_bag', str(exc)) from exc
        epoch = bag.recording.start_ns
        estimate, truth = poses.get(ESTIMATE), poses.get(TRUTH)
        ep, exy = _path(estimate, ESTIMATE, epoch)
        tp, txy = _path(truth, TRUTH, epoch, transform, source)
        tracking = dict(status='unavailable', reason=reference_reason or 'No pose path in the raceline map frame.', method=TRACK_METHOD)
        if reference:
            for name, path, raw, xy in (('ground_truth', tp, truth, txy), ('estimate', ep, estimate, exy)):
                if path and path['frame'] == 'map':
                    picks = _sample(len(xy), MAX_TRACK_POINTS)
                    tracking = _summary(_polyline_distance(vertices, xy[picks]),
                                        (raw['recorder_ns'][picks] - epoch) / 1e9, source=name, method=TRACK_METHOD, xy=xy[picks])
                    break
        if not ep or not tp:
            localization = dict(status='unavailable', reason='This recording needs both usable map-estimate and Unity ground-truth poses.', method=LOC_METHOD)
        elif ep['frame'] != 'map' or tp['frame'] != 'map':
            localization = dict(status='unavailable', reason='The estimate and Unity ground truth are not in a verified common map frame. Ground truth is shown separately.', method=LOC_METHOD)
        else:
            yaw_offset = transform[2] if tp['transform_source'] else 0.0
            localization = _localization(estimate, truth, exy, txy, epoch, yaw_offset)
        return dict(reference=reference, reference_reason=reference_reason, estimate=ep, ground_truth=tp,
                    map=runs.recorded_map(manifest),
                    tracking=tracking, localization=localization,
                    notes=['All usable samples are eligible, including warm-up and stops. Chart time is elapsed recorder time; only native ROS Header time is used for pairing.'])
