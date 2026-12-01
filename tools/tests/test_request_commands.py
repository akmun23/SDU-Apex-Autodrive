"""Exercise the 40 Hz command scheduler without ROS or Unity."""

import math
from pathlib import Path
import runpy
from types import SimpleNamespace

SCHEDULE = runpy.run_path(str(
    Path(__file__).resolve().parents[2] / "sdu_apex_autodrive" /
    "sdu_apex_autodrive" / "request_commands.py"))
RequestCommands = SCHEDULE["RequestCommands"]
PERIOD = SCHEDULE["REQUEST_PERIOD_NS"]
BRAKE = (*SCHEDULE["BRAKE"], None)
START = 1_000_000_000


def command(issued, start, steering, throttle):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(
            sec=issued // 1_000_000_000, nanosec=issued % 1_000_000_000)),
        plan_start_ns=start, steering_angle_rad=steering[0] * math.pi / 6,
        throttle_normalized=throttle[0],
        steering_tail_rad=[s * math.pi / 6 for s in steering[1:]],
        throttle_tail_normalized=throttle[1:])


def test_timed_plan_bridges_a_missed_solve_and_brakes_at_expiry():
    schedule = RequestCommands()
    schedule.update(command(START - 2 * PERIOD, START, [.2, .3, .4, .5],
                            [.4, .3, .2, .1]), 100)
    assert schedule.select(START - PERIOD) == BRAKE
    assert schedule.select(START - 1_000_000) == ("0.2", "0.4", 100)
    assert schedule.select(START + PERIOD + 2_000_000) == ("0.3", "0.3", 100)
    assert schedule.select(START + 3 * PERIOD) == ("0.5", "0.1", 100)
    assert schedule.select(START + 4 * PERIOD) == BRAKE
    assert schedule.select(START + 5 * PERIOD) == BRAKE


def test_future_plan_replaces_only_its_own_epochs_and_rejects_late_or_invalid_updates():
    schedule = RequestCommands()
    schedule.update(command(START - 2 * PERIOD, START, [.1, .2, .3], [.5, .5, .5]), 100)
    schedule.update(command(START - PERIOD, START + PERIOD, [-.2, -.3], [.2, .1]), 101)
    assert schedule.select(START) == ("0.1", "0.5", 100)
    schedule.update(command(START, START, [.9, .8], [.7, .8]), 102)
    schedule.update(command(START + 1, START + PERIOD, [.9, .8], [.7, float("nan")]), 103)
    assert schedule.select(START + PERIOD) == ("-0.2", "0.2", 101)
    assert schedule.select(START + 2 * PERIOD) == ("-0.3", "0.1", 101)


def test_scalar_lease_uses_the_issue_timestamp_and_clear_drops_a_plan():
    schedule = RequestCommands()
    schedule.update(command(START, 0, [-.397], [.079]), 100)
    assert schedule.select(START + PERIOD) == ("-0.397", "0.079", 100)
    assert schedule.select(START + 2 * PERIOD) == BRAKE
    schedule.update(command(START + 2 * PERIOD, START + 4 * PERIOD, [.1], [.3]), 101)
    schedule.clear()
    assert schedule.select(START + 4 * PERIOD) == BRAKE
