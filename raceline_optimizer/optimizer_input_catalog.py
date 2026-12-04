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
import threading
import time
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
MAX_INPUT_SEED = 4 << 20
INPUT_SOURCE_FILES = ('f1tenth_mpc/src/unity_source_plant.cpp','f1tenth_mpc/src/unity_source_plant_c.cpp',
                'f1tenth_mpc/include/unity_source_plant.hpp','f1tenth_mpc/include/unity_source_plant_c.h',
                'tools/raceline/build_mapped_raceline.py','raceline_optimizer/command_ocp_kernel.cpp')
_SCHEMA = 'sdu-optimizer-input-catalog/v1'
_PHASES = {'ready', 'running', 'pausing', 'paused', 'finished', 'failed'}
_LIVE = {'running', 'pausing'}
_ACTIONS = {'start', 'pause', 'resume'}


# Small maps prepare in tens of milliseconds. Do not retain small uploads or
# pay for a source/context fingerprint on the overwhelmingly cheap path.
_MIN_PREVIEW_BYTES = 256 * 1024
_PREVIEW_SECONDS = 60.0


def _input_storage(value: Path, repo: Path = _REPO) -> Path:
    """Keep input workers outside source trees or in Studio's dedicated data directory."""
    path = _canonical(value, exists=False)
    studio = repo / 'studio-data'
    if ('.git' in path.parts or repo.is_relative_to(path) or
            (path.is_relative_to(repo) and (path == studio or not path.is_relative_to(studio)))):
        raise ValueError('choose a private input directory outside source trees')
    return path


def _campaign_module():
    if __package__:
        from . import optimizer_input_campaign
    else:
        import optimizer_input_campaign
    return optimizer_input_campaign


def _manager(path):
    return _campaign_module().InputCampaignManager(path)


class InputCampaignCatalog:
    """One current revision, many private archives; no automatic adoption."""

    def __init__(self, root: Path):
        root = _input_storage(Path(root).absolute(), _REPO)
        self.root = _private_dir(root)
        self._identity = self.root.stat()
        self._active = self.root/'active.json'
        self._control = self.root/'catalog.lock'
        self._preview_lock = threading.Lock()
        self._preview_generation = None
        self._preview_entry = None
        self._preview_timer = None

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

    def observation(self) -> tuple[dict, Path | None]:
        """Resolve the current status and its output workspace under one lock."""
        with self._locked():
            campaign, leaf, status = self._current()
            raw = getattr(campaign, 'workspace', None) if campaign is not None else None
            if raw is None:
                return status, None
            path = _canonical(raw, exists=False)
            if not path.is_relative_to(leaf):
                raise ValueError('active output workspace escaped its private campaign')
            return status, path

    @property
    def workspace(self):
        return self.observation()[1]

    def status(self):
        with self._locked():
            return self._current()[2]

    def _drop_preview(self):
        # Caller holds _preview_lock. Cancelled timers and overlapping previews
        # may still finish; neither can overwrite a subsequent generation.
        self._preview_entry = None
        self._preview_generation = None
        if self._preview_timer is not None:
            self._preview_timer.cancel()
            self._preview_timer = None

    def _expire_preview(self, generation):
        with self._preview_lock:
            if generation is self._preview_generation:
                self._drop_preview()

    def _preview_context(self, module):
        # An atomic catalog revision replacement (including by another process)
        # or change to the trusted code/source snapshot requires fresh geometry.
        try:
            try:
                st = self._active.lstat()
                revision = (st.st_dev, st.st_ino, st.st_ctime_ns, st.st_size)
            except FileNotFoundError:
                revision = None
            return os.getpid(), revision, module._routes.prepare_map, module._files_digest()
        except (OSError, ValueError):
            return None  # optional optimization; ordinary create still does its own checks

    @staticmethod
    def _eligible(module, pgm, yaml):
        return (type(pgm) is bytes and _MIN_PREVIEW_BYTES <= len(pgm) <= module.MAX_PGM
                and type(yaml) is bytes and 0 < len(yaml) <= module.MAX_YAML)

    @staticmethod
    def preview(pgm, yaml):
        # Pure geometry: no state allocation, file path from HTTP, or worker.
        return _campaign_module().InputCampaignManager.preview(pgm, yaml)

    def preview_for_create(self, pgm, yaml):
        # Local front ends sharing this catalog with a later create may opt in.
        module = _campaign_module()
        with self._preview_lock:
            self._drop_preview()
            token = self._preview_generation = object()
        context = self._preview_context(module) if self._eligible(module, pgm, yaml) else None
        prepared = module._routes.prepare_map(pgm, yaml)
        view = prepared.public()  # mutable, detached view; never put it back into create
        if context is not None and prepared.routes and not prepared.route_error:
            with self._preview_lock:
                if self._preview_generation is token:
                    self._preview_entry = (pgm, yaml, context, time.monotonic() + _PREVIEW_SECONDS, prepared)
                    timer = self._preview_timer = threading.Timer(_PREVIEW_SECONDS, self._expire_preview, (token,))
                    timer.daemon = True
                    try:
                        timer.start()
                    except RuntimeError:
                        self._drop_preview()  # thread unavailable: return the normal uncached preview
        return view

    def _take_preview(self):
        # Atomically detach the only entry and invalidate any in-flight producer.
        # A miss (including stale context or expiry) takes the normal full path.
        with self._preview_lock:
            entry = self._preview_entry
            self._drop_preview()
        if entry is None:
            return None

        def match(pgm, yaml):
            module = _campaign_module()
            old_pgm, old_yaml, context, deadline, prepared = entry
            if (self._eligible(module, pgm, yaml) and pgm == old_pgm and yaml == old_yaml
                    and time.monotonic() < deadline and self._preview_context(module) == context
                    and time.monotonic() < deadline):
                return prepared
            return None
        return match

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
                previous = self._take_preview()
                if previous is None:
                    result = campaign.create(pgm, yaml, npz_or_none, route_id=route_id, direction=direction)
                else:
                    result = campaign._create(pgm, yaml, npz_or_none, route_id, direction, previous)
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
