import os
import time

import pytest
from optimizer_portfolio_lane import PortfolioLane


def _result(request, sink):
    sink.send({'event': 'stage', 'stage': 'projection'})
    sink.send({'event': 'result', 'q': request})


def _silent(request, sink):
    started, release = request
    started.set()
    release.wait()
    sink.send({'event': 'timeout', 'draft': 'last accepted'})


def _crash(request, sink):
    os._exit(17)


def _wait(lane):
    events = []
    end = time.monotonic()+8.
    while time.monotonic() < end:
        live, terminal = lane.drain()
        events.extend(live)
        if terminal is not None:
            return events, terminal
        time.sleep(.005)
    pytest.fail('floor lane did not deliver terminal status')


def test_spawn_delivers_live_and_terminal_with_parent_only_metadata():
    lane = PortfolioLane(target=_result)
    opaque_metadata = lambda: None  # intentionally not spawn-picklable
    try:
        lane.start(b'q'*262_144, opaque_metadata)
        assert lane.active
        with pytest.raises(RuntimeError, match='outstanding'):
            lane.start(None, None)
        events, terminal = _wait(lane)
        assert events == [{'event': 'stage', 'stage': 'projection'}]
        assert terminal.metadata is opaque_metadata
        assert terminal.message == {'event': 'result', 'q': b'q'*262_144}
        assert not lane.active
        assert lane.drain() == ([], None)
    finally:
        lane.close()


def test_silence_is_live_and_close_retains_a_terminal_draft():
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    started, release = ctx.Event(), ctx.Event()
    lane = PortfolioLane(target=_silent, context=ctx)
    try:
        lane.start((started, release), 'floor')
        assert started.wait(8.)
        assert lane.drain() == ([], None)
        assert lane.active
        release.set()
        _, terminal = lane.close(grace=3.)
        assert terminal.metadata == 'floor'
        assert terminal.message == {'event': 'timeout', 'draft': 'last accepted'}
        assert not lane.active
        assert lane.close() == ([], None)
    finally:
        release.set()
        lane.close()


def test_crash_without_terminal_frees_slot_and_can_start_again():
    lane = PortfolioLane(target=_crash)
    try:
        for token in ('first', 'second'):
            lane.start(None, token)
            events, terminal = _wait(lane)
            assert not events
            assert terminal.metadata == token
            assert terminal.message['event'] == 'failure'
            assert 'without a terminal' in terminal.message['error']
            assert not lane.active
    finally:
        lane.close()


def _ignores_shutdown(request, sink):
    ready = request
    ready.set()
    time.sleep(20.)


def test_explicit_close_does_not_wait_for_unresponsive_native_work():
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    ready = ctx.Event()
    lane = PortfolioLane(target=_ignores_shutdown, context=ctx)
    try:
        lane.start(ready, 'floor')
        assert ready.wait(8.)
        start = time.monotonic()
        _, terminal = lane.close(grace=0.)
        assert time.monotonic()-start < 3.
        assert terminal.metadata == 'floor'
        assert terminal.message['event'] == 'failure'
        assert not lane.active
        assert lane.drain() == ([], None)
    finally:
        lane.close()
