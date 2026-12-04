"""Read and verify source-model export evidence for an input revision."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import stat

if __package__:
    from .optimizer_input_catalog import MAX_INPUT_SEED
    from .optimizer_session import _regular, read_json
else:
    from optimizer_input_catalog import MAX_INPUT_SEED
    from optimizer_session import _regular, read_json


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=2048)
def _export_digest(path: Path, stamp: tuple[int, ...], limit: int) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or _stamp(info) != stamp:
            raise ValueError('source evidence changed during read')
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            if stream.tell() > limit:
                raise ValueError('oversized source evidence')
            digest.update(chunk)
        if stream.tell() != info.st_size or _stamp(os.fstat(fd)) != stamp:
            raise ValueError('source evidence changed during read')
    return digest.hexdigest()


def export_digest(path: Path, limit: int) -> str:
    """Cache hashes of bounded regular artifacts by their file identity."""
    info = _regular(path).stat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
        raise ValueError('invalid source evidence size')
    return _export_digest(path, _stamp(info), limit)


def input_route_contract(inputs: dict) -> tuple[dict, str]:
    route = dict(schema='sdu-selected-map-route/v1', csv_sha256=inputs['files']['selected_route.csv'],
                 direction=inputs['direction'], gates=[[float(value) for value in gate]
                                                       for gate in inputs['route_gates']])
    raw = json.dumps(route, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    return route, hashlib.sha256(raw).hexdigest()


def read_export_evidence(work: Path, manifest: Path, inputs: dict, contract: dict) -> tuple[dict, dict]:
    """Bind the independent source report and proof to this input revision."""
    if manifest.parent.parent != work / 'exports' or manifest.name != 'manifest.json':
        raise ValueError('foreign source evidence')
    record = read_json(manifest)
    files = record['files']
    witness, report_path = (Path(files[key]) for key in ('witness', 'validation'))
    if witness != manifest.with_name('witness.npz') or report_path != manifest.with_name('report.json'):
        raise ValueError('foreign exported proof')
    report = read_json(report_path)
    route = report.get('map_route_validation', {})
    rollout = report.get('rollout', {})
    slack = rollout.get('minimum_1ms_footprint_slack_m')
    lap = record.get('lap_s')
    expected_route, route_sha = input_route_contract(inputs)
    if (contract.get('map_route') != expected_route or contract.get('map_route_sha256') != route_sha
            or type(lap) not in (float, int) or not math.isfinite(lap) or lap <= 0
            or any(record.get(k) is not False for k in ('unity_validated', 'mpc_validated', 'runtime_promoted'))
            or record.get('source_only') is not True or report.get('status') != 'source_witness_passed'
            or not record.get('source_plant_sha256') == report.get('source_plant_sha256') == contract['source_sha256']
            or type(slack) not in (int, float) or not math.isfinite(slack) or slack < -1e-6
            or report.get('required_margin_m') != .05 or report.get('map_sha256') != inputs['files']['map.pgm']
            or route.get('schema') != 'sdu-native-map-route-proof/v1' or route.get('status') != 'passed'
            or route.get('direction') != inputs['direction'] or route.get('route_sha256') != route_sha
            or record.get('map_route_sha256') != route_sha or record.get('direction') != inputs['direction']
            or not isinstance(route.get('crossing_ticks'), list)
            or len(route['crossing_ticks']) != len(inputs['route_gates'])
            or lap != report.get('trial_lap_s')):
        raise ValueError('export is not bound to independently checked source evidence')
    trace = Path(rollout.get('source_trace', ''))
    if (not trace.is_relative_to(work / 'starts') or trace.name != 'source_trace.npz'
            or export_digest(trace, 64 << 20) != route.get('trace_sha256')
            or export_digest(witness, MAX_INPUT_SEED) != record.get('witness_sha256')):
        raise ValueError('source evidence digest differs')
    return record, report
