"""Exercise the real CasADi callback boundary without launching IPOPT."""
import json

import casadi as ca
import numpy as np
import pytest

from optimizer_solver import STOP_MESSAGES, SolverCallback


def _problem():
    opti = ca.Opti()
    x = opti.variable(2)
    opti.set_linear_scale(x, ca.DM([3., .2]), ca.DM([2., -1.]))
    opti.set_initial(x, ca.DM([9., .5]))
    opti.minimize(ca.sumsqr(x))
    opti.subject_to(x[0] + 2*x[1] >= -10.)
    return opti, x


def _count_input_conversions(monkeypatch, raw):
    iteration_by_id = {id(value): i for i, value in enumerate(raw)}
    converted = []
    original = ca.DM.__array__

    def counted(value, *args, **kwargs):
        if id(value) in iteration_by_id:
            converted.append(iteration_by_id[id(value)])
        return original(value, *args, **kwargs)

    monkeypatch.setattr(ca.DM, '__array__', counted)
    return converted


def test_each_event_checks_control_but_only_sampled_primals_are_materialized(
        monkeypatch, capsys):
    opti, x = _problem()
    callbacks, recorded = [], []
    raw = [ca.DM([float(i), float(2*i+1)]) for i in range(12)]
    conversions = _count_input_conversions(monkeypatch, raw)

    def observe(i, get):
        callbacks.append(i)
        if i == 11:
            return 'campaign_interrupted'
        if i % 5 == 0:
            flat = np.asarray(get(opti.x)).ravel()
            objective = float(get(opti.f))
            constraint = float(get(opti.g))
            recorded.append((flat, objective, constraint))
            # The observer owns its snapshots. Never reuse a reader's
            # mutable DM result as a shared writable result.
            returned = get(x)
            returned[0] = -999.
            np.testing.assert_array_equal(np.asarray(get(x)).ravel(), flat)

    cb = SolverCallback(opti, observe, lazy_primal=True)
    for i, value in enumerate(raw):
        assert cb.eval([value]) == [int(i == 11)]
    assert callbacks == list(range(12))
    assert conversions == [0, 5, 10]
    for i, (flat, objective, constraint) in zip((0, 5, 10), recorded):
        expected = np.array([2.+3.*i, -1.+.2*(2*i+1)])
        np.testing.assert_array_equal(flat, expected)
        assert objective == expected[0]**2 + expected[1]**2
        assert constraint == expected[0] + 2*expected[1]
    expected_shift = np.abs((np.array([2., -.8])-np.array([9., .5]))/[3., .2])
    assert cb.initialization == {
        'scaled_primal_shift_max': float(expected_shift.max()),
        'largest_shift_coordinate': int(expected_shift.argmax()),
    }
    assert json.loads(capsys.readouterr().out) == {
        'event': 'solver_automatic_stop', 'iteration': 11,
        'reason': 'campaign_interrupted', 'message': STOP_MESSAGES['campaign_interrupted'],
    }


def test_initialization_even_if_first_event_cancels_without_getting_values(
        monkeypatch):
    opti, _ = _problem()
    first = ca.DM([0., 1.])
    conversions = _count_input_conversions(monkeypatch, [first])
    cb = SolverCallback(opti, lambda i, get: 'campaign_interrupted', lazy_primal=True)
    assert cb.eval([first]) == [1]
    assert conversions == [0]
    assert cb.initialization['largest_shift_coordinate'] == 1


@pytest.mark.parametrize('bad_reason', [False, True])
def test_unsampled_observer_errors_are_not_normalized_to_a_controlled_stop(
        monkeypatch, bad_reason):
    opti, _ = _problem()
    raw = [ca.DM([0., 1.]), ca.DM([1., 2.])]
    conversions = _count_input_conversions(monkeypatch, raw)

    def observe(i, get):
        if i:
            if bad_reason:
                return 'unknown'
            raise LookupError('observer failed independently of sampling')

    cb = SolverCallback(opti, observe, lazy_primal=True)
    assert cb.eval([raw[0]]) == [0]
    with pytest.raises((ValueError if bad_reason else LookupError),
                       match=('unknown controlled solver stop' if bad_reason else 'observer failed')):
        cb.eval([raw[1]])
    assert cb.reason is None
    assert conversions == [0]


def test_default_preserves_an_unread_getter_snapshot_after_raw_dm_is_mutated(monkeypatch):
    opti, x = _problem()
    raw = [ca.DM([0., 1.]), ca.DM([1., 2.])]
    getters = []
    conversions = _count_input_conversions(monkeypatch, raw)
    cb = SolverCallback(opti, lambda i, get: getters.append(get))
    for value in raw:
        assert cb.eval([value]) == [0]
    assert conversions == [0, 1]

    # Reuse the same input buffer, without ever having called its getter.
    raw[1][0], raw[1][1] = 100., 100.
    assert cb.eval([raw[1]]) == [0]
    np.testing.assert_array_equal(np.asarray(getters[1](x)).ravel(), [5., -.6])
    np.testing.assert_array_equal(np.asarray(getters[2](x)).ravel(), [302., 19.])
    assert conversions == [0, 1, 1]


def test_opt_in_through_native_casadi_boundary_still_observes_each_event(monkeypatch):
    opti, x = _problem()
    visits, samples, conversions = [], [], []
    original = SolverCallback._physical_primal

    def counted(self, raw):
        conversions.append(self.iteration)
        return original(self, raw)

    def observe(i, get):
        visits.append(i)
        if i == 6:
            return 'campaign_interrupted'
        if i % 5 == 0:
            samples.append(np.asarray(get(x)).ravel())
            assert np.isfinite(float(get(opti.f)))

    monkeypatch.setattr(SolverCallback, '_physical_primal', counted)
    cb = SolverCallback(opti, observe, lazy_primal=True)
    args = [ca.DM.zeros(cb.get_sparsity_in(i)) for i in range(cb.get_n_in())]
    for i in range(7):
        args[0][0], args[0][1] = float(i), float(2*i+1)
        assert float(cb.call(args)[0]) == float(i == 6)
    assert visits == list(range(7))
    assert conversions == [0, 5]
    np.testing.assert_array_equal(samples[0], [2., -.8])
    np.testing.assert_array_equal(samples[1], [17., -1.+.2*11.])
