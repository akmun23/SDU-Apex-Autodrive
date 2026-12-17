"""Process-local margin proposal worker; only the coordinator may prove or promote."""
from dataclasses import dataclass
import math
import time
from types import SimpleNamespace

import numpy as np

from raceline_optimizer.track.footprint import geos_footprint_session
from raceline_optimizer.search.shooting import LiteralPrefixKernel
from raceline_optimizer.search.shooting import condition, projection


@dataclass(frozen=True)
class FloorLaneRequest:
    """Plain data for multiprocessing spawn; deadline is the campaign's clock."""
    library: str
    ticks: tuple
    q: np.ndarray
    free: np.ndarray
    resolution: float
    origin: tuple
    map_yaw: float
    body_limits: tuple
    gates: tuple
    winding: int
    workers: int
    deadline: float
    clearance_goal: float | None = None
    proof_reserve_s: float = 0.
    wall_guide_by_hold: np.ndarray | None = None
    condition_seed: bool = False
    direct: bool = False


def floor_worker(request, sink):
    """Run one margin proposal, sending small updates and one terminal result.

    Supply a dedicated, drained Pipe endpoint (or an object with send(dict)).
    A terminal proposal or draft is unverified, including locally exact states.
    """
    started = last_report = time.monotonic()
    last_checkpoint = float('-inf')
    stage = 'preparing'
    stats = {}
    draft = None

    def poll():
        nonlocal last_report
        now = time.monotonic()
        if now >= request.deadline:
            raise TimeoutError('campaign deadline reached')
        if now - last_report >= 30.:
            last_report = now
            sink.send(dict(event='progress', stage=stage, seconds=now-started, **stats))

    def observe(iteration, defect, clearance):
        stats.update(iterations=iteration, defect=defect,
                     sampled_extra_mm=1000.*(clearance-.05))

    def remember(q):
        nonlocal draft,last_checkpoint
        draft = q.copy()
        now=time.monotonic()
        if now-last_checkpoint>=10.:
            last_checkpoint=now
            sink.send(dict(event='checkpoint',draft=draft))

    try:
        if (not math.isfinite(request.deadline) or
                not math.isfinite(request.proof_reserve_s) or request.proof_reserve_s < 0.):
            raise ValueError('invalid campaign deadline or proof reserve')
        if request.direct:
            if request.clearance_goal is not None or request.wall_guide_by_hold is not None:
                raise ValueError('direct sidecar keeps the normal direct wall objective')
            options = {}
        else:
            if (request.clearance_goal is None) == (request.wall_guide_by_hold is None):
                raise ValueError('exactly one margin guide is required')
            options = dict(clearance_goal=request.clearance_goal)
        if request.wall_guide_by_hold is not None:
            options = dict(wall_guide_by_hold=np.array(request.wall_guide_by_hold, dtype=float, copy=True))
        poll()
        sink.send(dict(event='stage', stage=stage))
        q = np.array(request.q, dtype=float, copy=True)
        with geos_footprint_session(request.free, request.resolution, request.origin,
                                    request.map_yaw, request.body_limits,
                                    binary_candidates=True) as footprint:
            road = SimpleNamespace(footprint=footprint, gates=request.gates, winding=request.winding)
            poll()
            kernel = LiteralPrefixKernel(request.library, request.ticks, workers=request.workers)
            poll()
            if request.condition_seed:
                stage = 'conditioning'
                sink.send(dict(event='stage', stage=stage))
                q = condition(q, request.ticks, kernel.raw, poll)
            stage = 'projection'
            sink.send(dict(event='stage', stage=stage))
            q, info = projection(
                q, kernel, road, poll,
                lambda: time.monotonic() >= request.deadline-request.proof_reserve_s,
                remember=remember, observe=observe, **options,
            )
        poll()
        result = dict(event='result', q=q, info=info)
        if request.direct:result['ticks']=request.ticks
    except TimeoutError as error:
        result = dict(event='timeout', draft=draft, error=str(error), stats=stats)
    except Exception as error:
        result = dict(event='failure', draft=draft, error=str(error),
                      error_type=type(error).__name__, stats=stats)
    result.update(stage=stage, seconds=time.monotonic()-started)
    try:
        sink.send(result)
    except (OSError, EOFError):
        # The coordinator closed its endpoint. The direct caller can still
        # inspect the result; a spawned lane must not wait for a new receiver.
        pass
    return result
