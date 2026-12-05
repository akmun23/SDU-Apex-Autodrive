'''Native Studio integration with the existing offline optimizer catalog.

Nothing opens at import. The repo backend alone defines allowed actions,
verifies the chosen revision, writes state and manages its detached worker.
'''
from pathlib import Path
import math


ACTIONS = ('start', 'pause', 'resume')
PHASES = {'empty':'No prepared inputs', 'ready':'Prepared', 'running':'Running',
          'pausing':'Pausing at checkpoint', 'paused':'Paused', 'finished':'Finished',
          'failed':'Failed'}
OUTCOMES = {
    'budget_limit_reported':'The engine reported a budget limit, not a proved plateau.',
    'interrupted_unknown':'The attempt was interrupted; the outcome is unknown.',
    'outcome_unverified':'The search outcome is not independently verified.',
    'no_validated_lap':'No validated lap was available in this attempt.',
    'configured_boundary':'The configured boundary was reached, not a proof of optimality.',
}


def open_catalog(path=None, *, workspace=None):
    '''Explicit GUI/CLI action only; the checkout itself is never job storage.'''
    from optimizer_input_catalog import InputCampaignCatalog
    if workspace is not None:
        from optimizer_input_campaign import SCHEMA
        workspace.require_current()
        version = SCHEMA.rsplit('/',1)[-1]
        if version not in ('v3','v4'):
            raise ValueError('Unrecognized catalog version; no existing data will be adopted.')
        path = workspace.root / ('optimizer-' + version)
    elif path is None or not Path(path).is_absolute():
        raise ValueError('Choose an absolute existing catalog path.')
    path = Path(path)
    if workspace is None and not path.is_dir():
        raise ValueError('The selected catalog directory does not exist.')
    catalog = InputCampaignCatalog(path)
    return catalog, catalog.status()


def status_text(snapshot):
    if snapshot is None:
        return 'Status unavailable. Refresh before taking an action.'
    lines = [PHASES.get(snapshot.get('phase'), 'Unavailable')]
    if snapshot.get('id'):
        lines.append('Revision ' + str(snapshot['id'])[:8])
    if snapshot.get('direction'):
        lines.append(str(snapshot['direction']))
    lap = snapshot.get('best_lap_s')
    if type(lap) in (float,int) and math.isfinite(lap) and lap>0:
        lines.append(f'Best verified source-model lap: {lap:.3f} s (not Unity)')
        reserve = snapshot.get('best_reserve_m')
        if type(reserve) in (float,int) and math.isfinite(reserve):
            lines.append(f'Reserve above 50 mm gate: {reserve*1000:.2f} mm')
    outcome = snapshot.get('search_outcome')
    if isinstance(outcome,dict) and type(outcome.get('code')) is str and outcome['code'] in OUTCOMES:
        lines.append(OUTCOMES[outcome['code']])
    return '\n'.join(lines)
