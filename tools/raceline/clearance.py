"""Read the clearance tolerance used by the dashboard and witness catalog."""
from __future__ import annotations

import json
import math
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[2]/'raceline_optimizer/clearance_policy.json'
POLICY = json.loads(POLICY_PATH.read_text())
NUMERICAL_TOLERANCE_M = float(POLICY['numerical_tolerance_m'])
if (POLICY.get('schema') != 'sdu-apex-raceline-clearance/v1' or
        not math.isfinite(NUMERICAL_TOLERANCE_M) or not 0. <= NUMERICAL_TOLERANCE_M <= 1.e-4):
    raise ValueError('invalid raceline numerical-clearance policy')


def declared_tolerance(report):
    """Require an explicit numerical tolerance within the clearance policy."""
    value = report.get('clearance_numerical_tolerance_m')
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and 0. <= value <= NUMERICAL_TOLERANCE_M else None
