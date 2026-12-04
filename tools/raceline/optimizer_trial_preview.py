"""Offline-only Practice planning and display of reported trial observations."""
from dataclasses import dataclass
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import struct

from apex_studio.bags import BagError, local_file

PRACTICE_CSV = Path('f1tenth_planning/trajectories/practice/raceline.csv')
PRACTICE_SHA = '03433092578e36f2dc143b3272c6bce507bef10675c1a2b96989c7757653e03b'
DEFAULT_CONFIG = Path('f1tenth_mpc/config/mpc_practice.yaml')
WEIGHTS = tuple('weight_e_y weight_e_psi weight_u weight_u_overspeed weight_grip_loss weight_v weight_r '
                'weight_steering_command weight_steering_target weight_throttle_command '
                'weight_steering_slew weight_throttle_slew'.split())
TIMING = 'Clean timing (plan only)'
ANALYSIS = 'Recorded analysis (plan only)'
PROFILE_NOTES = {
    TIMING: 'No MPC diagnostic capture or bag intended. No qualified no-logging Unity runner is connected.',
    ANALYSIS: 'MPC diagnostics + bag, as used by the current Practice trial runner. Not comparable to clean timing.',
}
MAX_CASES = 16
DECIMAL = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
# Conventional explicit ROS double spelling, deliberately not all YAML scalars.
CONFIG_DOUBLE = re.compile(r'[+-]?[0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?')


class PreviewError(ValueError):
    pass


def read_artifact(path, limit, label):
    path = Path(os.path.abspath(path))
    try:
        with local_file(path, limit) as (f, start):
            raw = f.read(limit + 1)
            if len(raw) != start.st_size:
                raise PreviewError(f'{label} changed or exceeded its limit.')
    except (OSError, BagError) as exc:
        raise PreviewError(f'{label}: choose a stable local regular file (maximum {limit:,} bytes, no symlinks).') from exc
    return raw


def practice_reference(root):
    digest = hashlib.sha256(read_artifact(root/PRACTICE_CSV, 4<<20, 'Practice reference')).hexdigest()
    if digest != PRACTICE_SHA:
        raise PreviewError('The bundled Practice reference has changed. This preview will not substitute another line.')
    return digest


def weight(raw):
    if not isinstance(raw, str) or len(raw)>40 or not DECIMAL.fullmatch(raw.strip()):
        raise PreviewError('Weight values must be finite nonnegative numbers.')
    text = raw.strip()
    number = float(text)
    if not 0<=number<=1e6 or (number==0 and any(c in '123456789' for c in text.lower().split('e')[0])):
        raise PreviewError('Weight values must be finite, representable and between 0 and 1,000,000.')
    # The controller declares ROS double parameters, then static_cast<float>.
    # Quantize both base YAML and hand-entered variants before equality/counting.
    try:
        effective = struct.unpack('=f', struct.pack('=f', number))[0]
    except OverflowError as exc:
        raise PreviewError('Weight overflows the MPC float32 field.') from exc
    if number != 0 and effective == 0:
        raise PreviewError('A nonzero weight rounds to zero in the MPC float32 field.')
    return effective if effective else 0.0


def read_config(path):
    """Extract only supported weight fields, not a ROS deployability check."""
    import yaml
    from yaml.events import AliasEvent, MappingStartEvent, SequenceStartEvent, MappingEndEvent, SequenceEndEvent
    raw = read_artifact(path, 64<<10, 'MPC config')
    try:
        depth = 0
        for i,event in enumerate(yaml.parse(raw, Loader=yaml.BaseLoader)):
            if (i>=1024 or isinstance(event,AliasEvent) or getattr(event,'anchor',None)
                    or getattr(event,'tag',None)):
                raise PreviewError('MPC config must be plain bounded YAML, without aliases, anchors or tags.')
            if isinstance(event,(MappingStartEvent,SequenceStartEvent)): depth += 1
            if isinstance(event,(MappingEndEvent,SequenceEndEvent)): depth -= 1
            if depth>8:
                raise PreviewError('MPC config YAML is too deeply nested.')
        tree = yaml.compose(raw, Loader=yaml.BaseLoader)
    except (UnicodeError,yaml.YAMLError) as exc:
        raise PreviewError('Invalid MPC YAML.') from exc

    def mapping(node):
        if not isinstance(node,yaml.MappingNode):
            raise PreviewError('Expected a ROS MPC parameter mapping.')
        result = {}
        for k,v in node.value:
            if not isinstance(k,yaml.ScalarNode) or k.value in result or k.value=='<<':
                raise PreviewError('MPC config contains a duplicate or unsupported YAML key.')
            result[k.value]=v
        return result

    scopes=mapping(tree)
    if len(scopes)!=1 or next(iter(scopes)) not in ('/**','mpc_controller_node','/mpc_controller_node'):
        raise PreviewError('Select one ROS YAML scope for the MPC node.')
    params=mapping(mapping(next(iter(scopes.values()))).get('ros__parameters'))
    parsed={}
    for name in WEIGHTS:
        value=params.get(name)
        if value is None:
            raise PreviewError(f'Base YAML must declare all preview weights. Missing {name}.')
        if not (isinstance(value,yaml.ScalarNode) and value.style is None and CONFIG_DOUBLE.fullmatch(value.value)):
            raise PreviewError(f'{name} must be an unquoted decimal ROS double, for example 4500.0, not an integer or string.')
        parsed[name]=weight(value.value)
    return parsed,hashlib.sha256(raw).hexdigest()


def preview_cases(base, axes):
    if len(axes)>2:
        raise PreviewError('Choose at most two sweep weights.')
    names=[]
    values=[]
    for name, raw in axes:
        if len(raw)>320:
            raise PreviewError('Use up to eight comma-separated values per axis.')
        if not raw.strip():
            continue
        if name not in WEIGHTS or name not in base or name in names:
            raise PreviewError('Choose distinct, supported weights for the sweep axes.')
        parts=raw.split(',')
        if len(parts)>8:
            raise PreviewError('Use up to eight comma-separated values per axis.')
        names.append(name)
        values.append(tuple(dict.fromkeys(weight(p) for p in parts)))
    baseline=tuple(base[name] for name in names)
    choices=(baseline,*tuple(row for row in product(*values) if row!=baseline))
    if len(choices)>MAX_CASES:
        raise PreviewError(f'Preview is limited to {MAX_CASES} cases including baseline. Reduce the number of values.')
    return tuple(names),choices


def _mapping(value, label):
    if not isinstance(value,dict):
        raise PreviewError(f'Missing or malformed {label}.')
    return value


def _json_file(path, cap, label):
    def pairs(items):
        value={}
        for k,v in items:
            if k in value:
                raise PreviewError(f'{label} has a duplicate key.')
            value[k]=v
        return value

    def reject(value):
        raise PreviewError(f'{label} contains a nonfinite number.')

    try:
        return _mapping(json.loads(read_artifact(path, cap, label),object_pairs_hook=pairs,parse_constant=reject),label)
    except (ValueError,RecursionError) as exc:
        if isinstance(exc,PreviewError): raise
        raise PreviewError(f'{label} is not bounded, valid JSON.') from exc


def _number(value, label, low=0., high=1e6):
    if type(value) not in (int,float) or not low<=value<=high:
        raise PreviewError(f'Invalid {label}.')
    return float(value)


def _count(value,label,limit=20_000_000):
    if type(value) is not int or not 0<=value<=limit:
        raise PreviewError(f'Invalid {label}.')
    return value


@dataclass(frozen=True)
class ReportView:
    run_id: str
    lap_times_s: tuple[float,...]
    cycles: int
    published: int
    gate_p95_ms: float | None
    gate_max_ms: float | None
    gate_misses: int | None
    cutoff: str | None


def read_trial(report_path, manifest_path):
    manifest=_json_file(manifest_path,1<<20,'Run manifest')
    if manifest.get('schema')!='sdu-apex-mpc-run-manifest/v1' or manifest.get('sealed_before_launch') is not True:
        raise PreviewError('Expected a pre-launch MPC run manifest.')
    run_id=manifest.get('run_id')
    if type(run_id) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',run_id):
        raise PreviewError('Invalid manifest run ID.')
    runtime=_mapping(manifest.get('runtime'),'manifest runtime')
    if (runtime.get('track')!='practice' or runtime.get('diagnostics')!='on'
            or _mapping(runtime.get('trajectory'),'manifest trajectory').get('sha256')!=PRACTICE_SHA
            or manifest.get('trajectory_sha256')!=PRACTICE_SHA):
        raise PreviewError('Only recorded analysis for the pinned Practice reference is supported.')
    report=_json_file(report_path,2<<20,'MPC run report')
    if report.get('schema')!='sdu_apex_mpc_run_report/v4' or report.get('experiment_regime')!='live_closed_loop':
        raise PreviewError('Expected a v4 live_closed_loop MPC report export.')
    metadata=_mapping(report.get('metadata'),'report metadata')
    if metadata.get('trajectory_sha256')!=PRACTICE_SHA:
        raise PreviewError('Report trajectory hash does not match the pinned Practice reference/manifest.')
    # The current summary exporter may not attach a manifest. Without it, the
    # viewer cannot check that these files claim the same run, only same line.
    supplied=metadata.get('operator_supplied_run_metadata',{})
    if not isinstance(supplied,dict):
        raise PreviewError('Malformed attached report metadata.')
    if supplied.get('run_id') not in (None,run_id):
        raise PreviewError('Attached report run ID differs from the selected manifest.')
    if supplied.get('trajectory_sha256') not in (None,PRACTICE_SHA):
        raise PreviewError('Attached report trajectory disagrees with the pinned Practice reference.')
    if 'runtime' in supplied:
        claimed=_mapping(supplied['runtime'],'attached report runtime')
        if claimed.get('track') not in (None,'practice') or claimed.get('diagnostics') not in (None,'on'):
            raise PreviewError('Attached report runtime conflicts with recorded Practice analysis.')
        if 'trajectory' in claimed:
            claimed_line=_mapping(claimed['trajectory'],'attached runtime trajectory')
            if claimed_line.get('sha256') != PRACTICE_SHA:
                raise PreviewError('Attached runtime trajectory hash differs from the pinned Practice reference.')
    view=_mapping(report.get('summary'),'report summary')
    laps=view.get('recorded_lap_times_s')
    if (not isinstance(laps,list) or len(laps)>200
            or (laps and view.get('lap_time_event_source')!='lap_counter_transition')):
        raise PreviewError('Report must provide up to 200 ordered counter-derived lap durations.')
    lap_times=tuple(_number(lap,'reported lap duration',1e-6,3600.) for lap in laps)
    cycles=_count(view.get('cycles_scored'),'reported eligible diagnostic cycles')
    published=_count(view.get('published_commands'),'reported published commands',cycles)
    gate=view.get('gate_ms')
    p95=maximum=misses=None
    if gate is not None:
        gate=_mapping(gate,'publication gate distribution')
        n=_count(gate.get('count'),'reported publication gate samples',cycles)
        if not n:
            raise PreviewError('Reported timing distribution has no samples.')
        p95=_number(gate.get('p95'),'publication gate P95')
        maximum=_number(gate.get('max'),'publication gate maximum',p95)
        misses=_count(gate.get('at_or_over_budget'),'reported gate budget misses',n)
    cutoff=view.get('score_cutoff_reason')
    if cutoff is not None and (type(cutoff) is not str or len(cutoff)>160 or not cutoff.isprintable()):
        raise PreviewError('Invalid reported cutoff reason.')
    return ReportView(run_id,lap_times,cycles,published,p95,maximum,misses,cutoff)
