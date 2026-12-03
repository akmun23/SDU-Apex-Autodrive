"""Integration boundaries for the unattended policy in the exact campaign journal."""
import json
from pathlib import Path

import pytest

from command_campaign import file_hash
from spatial_chain import read, run_chain
from test_spatial_chain_adaptive import _factory, factory, _metrics  # noqa: F401


def test_new_profile_requires_audited_recovery_and_does_not_create_output(factory):
    settings, calls = factory
    with pytest.raises(ValueError, match='audited adaptive recovery'):
        run_chain(**settings, autonomous=True)
    with pytest.raises(ValueError, match='turn-boundary callbacks'):
        run_chain(**settings, adaptive=True, on_turn=lambda data: None)
    assert not calls and not settings['output'].exists()


def test_committed_callback_pause_and_restart_with_policy_pin(factory):
    settings, calls = factory
    _metrics(settings, defect=.07, slack=-.0727, drift=1.3)
    output = settings['output']
    snapshots = []

    def boundary(result):
        turn = result['turns']
        # A listener sees only already committed decisions. Its view is detached.
        assert (output/f'turn-{turn-1:02d}.json').is_file()
        assert result['global_optimum_proven'] is False
        snapshots.append(json.loads(json.dumps(result)))
        result['best']['count'] = 1

    first = run_chain(**settings, adaptive=True, autonomous=True, jobs_per_run=3,
                      on_turn=boundary, yield_requested=lambda: bool(snapshots))
    assert first['turns'] == 1 and len(calls) == 1
    assert first['best']['count'] >= 188 and first['best']['count'] != 1
    assert first['next_decision']['reason'] == first['next_decision']['turn']['rationale']
    campaign = read(output/'campaign.json')
    assert campaign['autonomous']['max_turns'] == campaign['max_turns']
    import autonomous_policy
    assert campaign['code']['autonomous_policy.py'] == file_hash(Path(autonomous_policy.__file__))
    with pytest.raises(ValueError, match='manifest differs'):
        run_chain(**settings, adaptive=True, resume=True, jobs_per_run=1)
    result = run_chain(**settings, adaptive=True, autonomous=True, resume=True,
                       jobs_per_run=1, on_turn=boundary)
    assert result['turns'] == 2 and len(calls) == 2
    assert read(output/'turn-01.json')['turn'] == first['next_decision']['turn']
    assert [s['turns'] for s in snapshots] == [1, 2]


def test_listener_failure_preserves_fully_committed_turn_for_resume(factory):
    settings, calls = factory
    _metrics(settings, defect=.07, slack=-.0727, drift=1.3)
    def failed_listener(_):
        raise RuntimeError('observer stopped')
    with pytest.raises(RuntimeError, match='observer stopped'):
        run_chain(**settings, adaptive=True, autonomous=True, jobs_per_run=2,
                  on_turn=failed_listener)
    assert len(calls) == 1 and (settings['output']/'turn-00.json').exists()
    resume = run_chain(**settings, adaptive=True, autonomous=True, resume=True, jobs_per_run=1)
    assert resume['turns'] == 2 and len(calls) == 2
