"""Presentation-only observations, never a phased-policy receipt or an action."""
import re

_OBS_SCHEMA = 'sdu-legacy-search-stop-observation/v1'
_TRACK_SCHEMA = 'sdu-track-search-observation/v1'
_SCOPE = 'local-command-starts-and-parent-predictor'
_BUDGET = {'iteration_limit', 'cpu_limit', 'wall_limit', 'stagnation_limit'}
_OTHER = {'interrupted', 'ambiguous_stop', 'refinement_requested', 'checkpoint_reported'}
_TERMINAL = {'plateau', 'search_domain_reached', 'no_validated_raceline'}
_PIN = re.compile(r'[0-9a-f]{64}\Z')


def _campaign_stop(raw):
    """Validate visible shape/scope. Producer observations remain unverified."""
    keys = {'schema', 'incumbent_sha256', 'scope', 'attempted_count', 'limited_counts',
            'predictor_stop', 'disposition', 'independent_goal_conclusion'}
    if (type(raw) is not dict or set(raw) != keys or raw['schema'] != _OBS_SCHEMA
            or raw['scope'] != _SCOPE or raw['independent_goal_conclusion'] is not False
            or type(raw['incumbent_sha256']) is not str or not _PIN.fullmatch(raw['incumbent_sha256'])
            or type(raw['attempted_count']) is not int or not 0 <= raw['attempted_count'] <= 2**31
            or type(raw['limited_counts']) is not dict or type(raw['disposition']) is not str):
        raise ValueError('unsupported campaign stop observation')
    counts, predictor = raw['limited_counts'], raw['predictor_stop']
    if (not all(type(k) is str and k in _BUDGET | _OTHER and type(v) is int and
                0 < v <= raw['attempted_count'] for k, v in counts.items())
            or sum(counts.values()) > raw['attempted_count']
            or (predictor is not None and (type(predictor) is not str or predictor not in _BUDGET | _OTHER))
            or raw['disposition'] != ('limited' if counts or predictor is not None else 'unverified')):
        raise ValueError('inconsistent campaign stop observation')
    return set(counts) | ({predictor} if predictor is not None else set())


def summarize_legacy_track(terminal, reports):
    """Project only a bounded set of reasons; omit paths, hashes and raw messages."""
    reasons = set()
    invalid = False
    for report in reports:
        if report is None:  # Archived or target/domain result without staged telemetry.
            continue
        try:
            reasons |= _campaign_stop(report)
        except ValueError:
            invalid = True
    if terminal not in _TERMINAL:
        raise ValueError('not a legacy track stop')
    return dict(schema=_TRACK_SCHEMA, terminal=terminal,
                producer_reasons=sorted(reasons) if not invalid else [],
                invalid_observation=invalid)


def _track_reasons(summary, stage):
    if (type(summary) is not dict or set(summary) != {
            'schema', 'terminal', 'producer_reasons', 'invalid_observation'}
            or summary['schema'] != _TRACK_SCHEMA or summary['terminal'] != stage
            or summary['invalid_observation'] is not False
            or type(summary['producer_reasons']) is not list or
            not all(type(reason) is str and reason in _BUDGET | _OTHER
                    for reason in summary['producer_reasons'])):
        return None
    reasons = summary['producer_reasons']
    return set(reasons) if sorted(set(reasons)) == reasons else None


def legacy_display(phase, stage, summary):
    """Compact status-card payload; no Resume authorization or proof fields."""
    if phase == 'paused':
        return dict(code='interrupted_unknown', reasons=[])
    if phase != 'finished' or stage not in _TERMINAL:
        return None
    reasons = set() if summary is None else _track_reasons(summary, stage)
    if reasons is None or 'ambiguous_stop' in reasons:
        return dict(code='outcome_unverified', reasons=[])
    if 'interrupted' in reasons:
        return dict(code='interrupted_unknown', reasons=[])
    if reasons & _BUDGET:
        return dict(code='budget_limit_reported', reasons=sorted(reasons & _BUDGET))
    if stage == 'no_validated_raceline':
        return dict(code='no_validated_lap', reasons=[])
    if stage == 'search_domain_reached' and not reasons:
        return dict(code='configured_boundary', reasons=[])
    return dict(code='outcome_unverified', reasons=[])
