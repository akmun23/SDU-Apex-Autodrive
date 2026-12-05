"""Every relative link and repository path mentioned in the Markdown files must exist."""

import re
import math
import runpy
from types import SimpleNamespace
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACKED = subprocess.check_output(["git", "ls-files", "-z", "*.md"], cwd=ROOT, text=True).split("\0")
DOC_FILES = sorted(ROOT / name for name in TRACKED
                   if name and not name.startswith("third_party/") and (ROOT / name).is_file())

LINK = re.compile(r"\]\(([^)\s]+)\)")
CODE_PATH = re.compile(
    r"`((?:tools|docs|f1tenth_[a-z]+|sdu_apex_[a-z]+|raceline_optimizer|third_party|docker|config)"
    r"/[A-Za-z0-9_./-]+)`")
RUNTIME_ROOTS = ("live_runs/", "build/", "install/")


class DocumentationPathTests(unittest.TestCase):
    def test_markdown_links_resolve(self):
        missing = []
        for doc in DOC_FILES:
            for target in LINK.findall(doc.read_text()):
                if re.match(r"[a-z]+:", target) or target.startswith("#"):
                    continue
                path = (doc.parent / target.split("#")[0]).resolve()
                if not path.exists():
                    missing.append(f"{doc.relative_to(ROOT)}: {target}")
        self.assertEqual(missing, [])

    def test_repository_paths_in_code_spans_exist(self):
        missing = []
        for doc in DOC_FILES:
            for target in CODE_PATH.findall(doc.read_text()):
                if target.startswith(RUNTIME_ROOTS) or "*" in target or ".venv" in target:
                    continue
                if re.fullmatch(r"sdu_apex_msgs/[A-Z]\w+", target):  # ROS message type, not a path
                    continue
                if not (ROOT / target.rstrip("/")).exists():
                    missing.append(f"{doc.relative_to(ROOT)}: {target}")
        self.assertEqual(missing, [])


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
