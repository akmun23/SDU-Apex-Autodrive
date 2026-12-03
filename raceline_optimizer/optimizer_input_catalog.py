"""Atomic active map revision for the local offline optimizer.

Selecting a new revision never overwrites a previous run or starts a worker.
The HTTP caller supplies upload bytes and the last observed opaque run ID,
never a local path, process command, or run directory.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import uuid

if __package__:
    from .optimizer_session import (
        _canonical, _hex, _open_private, _private_dir, _same_inode, _uid, read_json, write_json,
    )
else:
    from optimizer_session import (
        _canonical, _hex, _open_private, _private_dir, _same_inode, _uid, read_json, write_json,
    )

_REPO = Path(__file__).resolve().parents[1]
_SCHEMA = 'sdu-optimizer-input-catalog/v1'
_PHASES = {'ready', 'running', 'pausing', 'paused', 'finished', 'failed'}
_LIVE = {'running', 'pausing'}
_ACTIONS = {'start', 'pause', 'resume'}


def _campaign_class():
    if __package__:
        from .optimizer_input_campaign import InputCampaignManager
    else:
        from optimizer_input_campaign import InputCampaignManager
    return InputCampaignManager


def _manager(path):
    return _campaign_class()(path)


class InputCampaignCatalog:
    """One current revision, many private archives; no automatic adoption."""

    def __init__(self, root: Path):
        root = _canonical(Path(root).absolute(), exists=False)
        if root.is_relative_to(_REPO) or _REPO.is_relative_to(root):
            raise ValueError('choose a private input catalog outside this checkout')
        self.root = _private_dir(root)
        self._identity = self.root.stat()
        self._active = self.root/'active.json'
        self._control = self.root/'catalog.lock'

    @contextmanager
    def _locked(self):
        if not _same_inode(_canonical(self.root).stat(), self._identity):
            raise ValueError('input catalog directory changed')
        fd = _open_private(self._control)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if (not _same_inode(_canonical(self.root).stat(), self._identity)
                    or not _same_inode(os.fstat(fd), self._control.stat(follow_symlinks=False))):
                raise ValueError('input catalog lock or directory changed')
            yield
        finally:
            os.close(fd)

    @staticmethod
    def _empty():
        return dict(phase='empty', mode=None, actions=[], id=None, best_lap_s=None,
                    source_only=True, stage=None, can_create=True)

    @staticmethod
    def _check(state, expected, campaign):
        if (not isinstance(state, dict) or state.get('phase') not in _PHASES
                or state.get('source_only') is not True
                or state.get('mode') not in {'cold', 'seeded'} or state.get('id') != expected):
            raise ValueError('unexpected or changed active input campaign')
        return dict(state, can_create=state['phase'] not in _LIVE and campaign.can_replace is True)

    def _current(self):
        if not self._active.exists() and not self._active.is_symlink():
            return None, None, self._empty()
        record = read_json(self._active)
        if (set(record) != {'schema', 'slot', 'id', 'device', 'inode'}
                or record['schema'] != _SCHEMA or not _uid(record['slot']) or not _uid(record['id'])
                or any(type(record[k]) is not int or record[k] < 0 for k in ('device', 'inode'))):
            raise ValueError('invalid active input catalog receipt')
        leaf = _canonical(self.root/('run-'+record['slot']))
        identity = leaf.stat()
        if (identity.st_dev, identity.st_ino) != (record['device'], record['inode']):
            raise ValueError('active input campaign directory changed')
        campaign = _manager(leaf)
        return campaign, leaf, self._check(campaign.status(), record['id'], campaign)

    @staticmethod
    def _expect(expected_revision, state):
        if expected_revision is not None and not _uid(expected_revision):
            raise ValueError('invalid active revision ID')
        if expected_revision != state['id']:
            raise RuntimeError('The selected input revision changed. Refresh before continuing.')

    @property
    def workspace(self):
        with self._locked():
            campaign, leaf, _ = self._current()
            raw = getattr(campaign, 'workspace', None) if campaign is not None else None
            if raw is None:
                return None
            path = _canonical(raw, exists=False)
            if not path.is_relative_to(leaf):
                raise ValueError('active output workspace escaped its private campaign')
            return path

    def status(self):
        with self._locked():
            return self._current()[2]

    @staticmethod
    def preview(pgm, yaml):
        # Pure geometry: no state allocation, file path from HTTP, or worker.
        return _campaign_class().preview(pgm, yaml)

    def create(self, pgm, yaml, npz_or_none=None, *, expected_revision, route_id, direction):
        if not _hex(route_id) or direction not in ('clockwise', 'counterclockwise'):
            raise ValueError('Select a physical route and driving direction before preparing.')
        with self._locked():
            _, _, old = self._current()
            self._expect(expected_revision, old)
            if not old['can_create']:
                raise RuntimeError('Pause the active run before selecting new inputs.')
            slot = uuid.uuid4().hex
            leaf = self.root/('run-'+slot)
            leaf.mkdir(mode=0o700)
            created = leaf.stat(follow_symlinks=False)
            try:
                # The single-run manager must leave this in ready state.
                # A partially written revision is never the active revision.
                campaign = _manager(leaf)
                result = campaign.create(pgm, yaml, npz_or_none, route_id=route_id, direction=direction)
                new_id = result.get('id') if isinstance(result, dict) else None
                if not _uid(new_id) or new_id == old['id']:
                    raise ValueError('input campaign did not create an independent revision')
                state = self._check(campaign.status(), new_id, campaign)
                if state['phase'] != 'ready' or state.get('best_lap_s') is not None:
                    raise ValueError('input preparation must not start a search or claim a result')
            except Exception:
                # This handle has never been published or started by the
                # catalog. Only delete the private directory just created.
                if leaf.exists() and not leaf.is_symlink() and _same_inode(
                        leaf.stat(follow_symlinks=False), created):
                    shutil.rmtree(leaf)
                raise
            s = _canonical(leaf).stat()
            if not _same_inode(s, created):
                raise ValueError('input directory changed before publication')
            write_json(self._active, dict(schema=_SCHEMA, slot=slot, id=new_id,
                                          device=s.st_dev, inode=s.st_ino))
            return state

    def action(self, name, *, expected_revision):
        if name not in _ACTIONS:
            raise ValueError('unrecognized input campaign action')
        with self._locked():
            campaign, _, current = self._current()
            self._expect(expected_revision, current)
            if campaign is None or name not in current['actions']:
                raise RuntimeError('That action is not available for the active revision.')
            return self._check(campaign.action(name), current['id'], campaign)
