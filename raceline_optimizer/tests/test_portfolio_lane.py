import os
import time

import pytest
from raceline_optimizer.proposals.portfolio_lane import PortfolioLane


def _result(request, sink):
    sink.send({'event': 'stage', 'stage': 'projection'})
    sink.send({'event': 'result', 'q': request})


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
