"""The bridge keeps a usable plan through a missed cycle and brakes when it expires."""
import math
from pathlib import Path
import runpy
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2]


def test_bridge_keeps_usable_plan_through_missed_cycle_and_brakes_at_expiry():
    ns = runpy.run_path(str(ROOT / 'sdu_apex_autodrive/sdu_apex_autodrive/request_commands.py'))
    schedule, step = ns['RequestCommands'](), ns['REQUEST_PERIOD_NS']
    start, brake = 1_000_000_000, (*ns['BRAKE'], None)

    def plan(issued, epoch, steer, throttle):
        sec, nanosec = divmod(issued, 10**9)
        return NS(header=NS(stamp=NS(sec=sec, nanosec=nanosec)), plan_start_ns=epoch,
                  steering_angle_rad=steer * math.pi / 6, throttle_normalized=throttle,
                  steering_tail_rad=[.3 * math.pi / 6], throttle_tail_normalized=[.5])

    schedule.update(plan(start - 2*step, start, .1, .6), 100)
    schedule.update(plan(start - step, start + step, -.2, .4), 101)
    assert schedule.select(start - step) == brake
    assert schedule.select(start - 1_000_000) == ('0.1', '0.6', 100)
    schedule.update(plan(start, start + step, .8, float('nan')), 102)
    schedule.update(plan(start, start, .9, .8), 103)
    assert schedule.select(start + step) == ('-0.2', '0.4', 101)
    assert schedule.select(start + 2*step + 2_000_000) == ('0.3', '0.5', 101)
    assert schedule.select(start + 3*step) == brake
