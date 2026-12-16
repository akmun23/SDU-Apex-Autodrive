"""Check the compiled prefix and its tangent against the production plant."""
from pathlib import Path

import numpy as np
import pytest

from optimizer_literal_kernel import LiteralPrefixKernel
from optimizer_native_orbit import NativeOrbit


@pytest.fixture(scope="module")
def plant(tmp_path_factory):
    return NativeOrbit(Path(__file__).resolve().parents[2], tmp_path_factory.mktemp("native"))


@pytest.mark.parametrize("speed,rack,throttle", [(3., -.25, .08), (8., .35, .12)])
def test_literal_prefixes_match_unreset_millisecond_steps(plant, speed, rack, throttle):
    initial = plant.initial_state(speed, rack, .059)
    start = (1., -2., .7, *initial[3:])
    step = plant._spawn(start)
    ticks = tuple(range(1, 26))
    kernel = LiteralPrefixKernel(plant.library, ticks, workers=1)
    command = (-.1, throttle)
    packed = np.tile((*start, *command), (len(ticks), 1))
    expected = [step(command).x for _ in ticks]
    np.testing.assert_allclose(kernel.run(packed)[:, :21], expected, atol=1.e-10, rtol=1.e-10)


def test_native_prefix_tangent_and_worker_order(plant):
    ticks = (10, 25, 10, 15)
    start = plant.initial_state(6., .1, .059)
    z = np.tile((*start, .15, .1), (len(ticks), 1))
    z[:, 2] = np.arange(len(ticks)) * .2
    serial, threaded = (LiteralPrefixKernel(plant.library, ticks, workers=w)
                        for w in (1, 2))
    y = serial.run(z)
    jac = serial.tangent(z, y)
    parallel = threaded.run(z)
    np.testing.assert_array_equal(y, parallel)
    np.testing.assert_array_equal(jac, threaded.tangent(z, parallel))
    for column in (0, 1, 2, 3, 4, 5, 6, 12, 16, 17, 21, 22):
        dz = np.zeros_like(z)
        dz[:, column] = 1.e-6
        finite = (serial.run(z + dz) - serial.run(z - dz)) / 2.e-6
        np.testing.assert_allclose(jac[:, :, column], finite, rtol=.005, atol=.003)
