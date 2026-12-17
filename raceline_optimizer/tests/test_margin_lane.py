from contextlib import contextmanager
from dataclasses import replace
import multiprocessing as mp
import pickle
import time

import numpy as np

import optimizer_margin_lane as lane


def request(**changes):
    return replace(lane.FloorLaneRequest(
        library='/prebuilt/model.so', ticks=(10, 11),
        q=np.zeros((2, 23)), free=np.ones((2, 3), dtype=bool),
        resolution=.1, origin=(1., 2.), map_yaw=.4, body_limits=(1., 2., 3., 4.),
        gates=((1., 0., 0., 1.),)*4, winding=-1, workers=2,
        deadline=100., clearance_goal=.053,
    ), **changes)


class Events(list):
    send = list.append


def setup_lane(monkeypatch, req):
    clock = [0.]
    monkeypatch.setattr(lane.time, 'monotonic', lambda: clock[0])
    wall = object()
    kernel = object()
    closed = []

    @contextmanager
    def geos(free, resolution, origin, yaw, body_limits, *, binary_candidates):
        np.testing.assert_array_equal(free, req.free)
        assert (resolution, origin, yaw, body_limits, binary_candidates) == (
            req.resolution, req.origin, req.map_yaw, req.body_limits, True
        )
        try:
            yield wall
        finally:
            closed.append(True)

    def build(library, ticks, *, workers):
        assert (library, ticks, workers) == (req.library, req.ticks, req.workers)
        return kernel

    monkeypatch.setattr(lane, 'geos_footprint_session', geos)
    monkeypatch.setattr(lane, 'LiteralPrefixKernel', build)
    return clock, wall, kernel, closed


def test_worker_uses_local_objects_and_reports_proposal_not_proof(monkeypatch):
    req = pickle.loads(pickle.dumps(request()))
    clock, wall, model, closed = setup_lane(monkeypatch, req)
    events = Events()

    def project(q, kernel, road, poll, reserve, *, clearance_goal, remember, observe):
        assert kernel is model and road.footprint is wall and road.winding == req.winding
        assert road.gates == req.gates and clearance_goal == req.clearance_goal
        q[0, 0] = 4.
        remember(q)
        observe(5, .003, .051)
        for t in (29., 30., 31., 58., 60., 99.):
            clock[0] = t
            poll()
            assert not reserve()
        return q, dict(solver='bounded local stall', last_defect=.003, iterations=5)

    monkeypatch.setattr(lane, 'projection', project)
    result = lane.floor_worker(req, events)
    assert req.q[0, 0] == 0.
    assert closed == [True]
    assert [item['seconds'] for item in events if item['event'] == 'progress'] == [30., 60., 99.]
    assert result is events[-1] and result['event'] == 'result'
    assert result['q'][0, 0] == 4. and result['info']['last_defect'] == .003
    assert {item['event'] for item in events} == {'stage', 'progress', 'checkpoint', 'result'}


def test_timeout_persists_last_accepted_not_mutated_working_state(monkeypatch):
    req = request()
    clock, _, _, closed = setup_lane(monkeypatch, req)

    def project(q, kernel, road, poll, reserve, *, clearance_goal, remember, observe):
        q[0, 0] = 5.
        remember(q)
        q[0, 0] = 9.
        clock[0] = req.deadline
        poll()

    monkeypatch.setattr(lane, 'projection', project)
    events = Events()
    result = lane.floor_worker(req, events)
    assert closed == [True]
    assert result is events[-1] and result['event'] == 'timeout'
    assert result['draft'][0, 0] == 5.


def test_spawn_entry_reports_expired_deadline_over_pipe():
    ctx = mp.get_context('spawn')
    read, write = ctx.Pipe(duplex=False)
    process = ctx.Process(target=lane.floor_worker, args=(request(deadline=time.monotonic()-1.), write))
    process.start()
    write.close()
    try:
        assert read.poll(12)
        result = read.recv()
        assert result['event'] == 'timeout' and result['draft'] is None
        process.join(12)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        read.close()


def test_vector_lane_conditions_once_only_when_requested(monkeypatch):
    guide = np.array([.05, .055])
    model = type('Model', (), {'raw': object()})()
    for fresh in (True, False):
        req = request(clearance_goal=None, wall_guide_by_hold=guide, condition_seed=fresh)
        _, _, _, closed = setup_lane(monkeypatch, req)
        monkeypatch.setattr(lane, 'LiteralPrefixKernel', lambda *args, **kwargs: model)
        conditioned = []

        def condition(q, ticks, raw, poll):
            assert ticks == req.ticks and raw is model.raw
            poll()
            conditioned.append(True)
            q[0, 0] = 4.
            return q

        def project(q, kernel, road, poll, reserve, *, wall_guide_by_hold, remember, observe):
            assert q[0, 0] == (4. if fresh else 0.)
            np.testing.assert_array_equal(wall_guide_by_hold, guide)
            assert wall_guide_by_hold is not guide
            return q, dict(last_defect=0.)

        monkeypatch.setattr(lane, 'condition', condition)
        monkeypatch.setattr(lane, 'projection', project)
        assert lane.floor_worker(req, Events())['event'] == 'result'
        assert conditioned == ([True] if fresh else [])
        assert closed == [True]


def test_conflicting_guides_fail_before_allocating_native_objects():
    req = request(wall_guide_by_hold=np.array([.05, .055]), deadline=time.monotonic()+10.)
    result = lane.floor_worker(req, Events())
    assert result['event'] == 'failure' and result['stage'] == 'preparing'
    assert 'exactly one margin guide' in result['error']
