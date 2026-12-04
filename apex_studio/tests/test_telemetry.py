from __future__ import annotations

import numpy as np
import pytest

from apex_studio.telemetry import sampled_speed, smoothed_pose_speed


def test_sampled_speed_skips_missing_samples_and_rejects_distant_matches():
    times = np.array([0, 100, 200])
    target = np.array([-100, 10, 100, 193, 500])
    result = sampled_speed(target, times, np.array([2, np.nan, -8]), 50)
    assert result == pytest.approx([np.nan, 2, np.nan, 8, np.nan], nan_ok=True)


def test_smoothed_pose_speed_suppresses_sample_to_sample_position_jitter():
    times = np.arange(101, dtype=np.int64) * 25_000_000
    x = times / 1e9 * 6 + np.where(np.arange(len(times)) % 2, 0.1, -0.1)
    speed = smoothed_pose_speed(times, x, np.zeros_like(x))
    assert speed[5:-5] == pytest.approx(np.full(len(times) - 10, 6.0))
    assert np.isnan(smoothed_pose_speed(times[:1], x[:1], x[:1])).all()
