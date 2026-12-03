"""Catalog lifecycle tests use a file-backed fake single-run manager."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import uuid

import pytest

import optimizer_input_catalog as catalog
from optimizer_session import read_json, write_json


@pytest.fixture
def library(tmp_path, monkeypatch):
    class Session:
        def __init__(self, path):
            self.path = path
            self.file = path/'state.json'
            self.workspace = path/'offline'
        def create(self, pgm, yaml, npz, *, route_id, direction):
            if pgm != b'map' or yaml != b'metric':
                raise ValueError('unsupported upload')
            state = dict(phase='ready', mode='cold' if npz is None else 'seeded',
                         actions=['start'], id=uuid.uuid4().hex, best_lap_s=None,
                         selected_route_id=route_id, direction=direction,
                         source_only=True, stage='input_ready')
            write_json(self.file, state, new=True)
            return state
        @property
        def can_replace(self):
            return not (self.path/'fake-live-owner').exists()
        def status(self):
            return read_json(self.file)
        def action(self, name):
            state = self.status()
            phase, actions = {'start': ('running', ['pause']), 'pause': ('paused', ['resume']),
                              'resume': ('running', ['pause'])}[name]
            state.update(phase=phase, actions=actions)
            write_json(self.file, state)
            return state

    monkeypatch.setattr(catalog, '_manager', Session)
    return catalog.InputCampaignCatalog(tmp_path/'catalog')


def test_input_choice_persists_without_start_and_new_revision_archives_old(library):
    assert library.status()['phase'] == 'empty' and library.workspace is None
    a = library.create(b'map', b'metric', expected_revision=None, route_id='a'*64, direction='clockwise')
    assert a['phase'] == 'ready' and a['mode'] == 'cold' and a['best_lap_s'] is None
    previous = library.workspace
    copy = catalog.InputCampaignCatalog(library.root)
    assert copy.status() == a
    b = copy.create(b'map', b'metric', b'seed', expected_revision=a['id'], route_id='a'*64, direction='clockwise')
    assert b['id'] != a['id'] and b['mode'] == 'seeded' and b['phase'] == 'ready'
    assert copy.workspace != previous and previous.parent.exists()
    with pytest.raises(RuntimeError, match='selected input revision changed'):
        library.action('start', expected_revision=a['id'])
    assert library.status() == b


def test_new_upload_requires_prior_worker_safe_checkpoint(library):
    a = library.create(b'map', b'metric', expected_revision=None, route_id='a'*64, direction='clockwise')
    assert not library.action('start', expected_revision=a['id'])['can_create']
    with pytest.raises(RuntimeError, match='Pause the active run'):
        library.create(b'map', b'metric', expected_revision=a['id'], route_id='a'*64, direction='clockwise')
    assert library.action('pause', expected_revision=a['id'])['phase'] == 'paused'
    b = library.create(b'map', b'metric', expected_revision=a['id'], route_id='a'*64, direction='clockwise')
    assert b['id'] != a['id']
    with pytest.raises(RuntimeError, match='selected input revision changed'):
        library.action('resume', expected_revision=a['id'])


def test_failed_create_does_not_change_active_or_leave_archived_inputs(library):
    old = library.create(b'map', b'metric', expected_revision=None, route_id='a'*64, direction='clockwise')
    with pytest.raises(ValueError, match='unsupported upload'):
        library.create(b'garbage', b'metric', expected_revision=old['id'], route_id='a'*64, direction='clockwise')
    assert library.status() == old
    assert len(list(library.root.glob('run-*'))) == 1


def test_competing_uploads_serialize_and_cannot_switch_new_revision(library):
    def upload(_):
        same = catalog.InputCampaignCatalog(library.root)
        try:
            return same.create(b'map', b'metric', expected_revision=None, route_id='a'*64, direction='clockwise')['phase']
        except RuntimeError as err:
            return str(err)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(upload, range(6)))
    assert results.count('ready') == 1
    assert all(result == 'ready' or 'selected input revision changed' in result for result in results)
    assert len(list(library.root.glob('run-*'))) == 1


def test_changed_active_directory_is_rejected(library):
    library.create(b'map', b'metric', expected_revision=None, route_id='a'*64, direction='clockwise')
    previous = library.workspace.parent
    previous.rename(library.root/'moved')
    previous.mkdir(mode=0o700)
    with pytest.raises(ValueError, match='campaign directory changed'):
        library.status()


def test_never_pass_a_path_from_request(library):
    with pytest.raises(ValueError, match='invalid active revision ID'):
        library.create(b'map', b'metric', expected_revision='../../foo', route_id='a'*64, direction='clockwise')
    with pytest.raises(ValueError, match='unrecognized'):
        library.action('cat /foo', expected_revision=None)


def test_status_cannot_hide_active_owner_during_failed_evidence(library):
    run = library.create(b'map', b'metric', expected_revision=None, route_id='a'*64, direction='clockwise')
    owner = library.workspace.parent/'fake-live-owner'
    owner.touch()
    assert library.status()['phase'] == 'ready' and not library.status()['can_create']
    with pytest.raises(RuntimeError, match='Pause the active run'):
        library.create(b'map', b'metric', expected_revision=run['id'], route_id='a'*64, direction='clockwise')
    assert library.status()['id'] == run['id']


def test_create_requires_explicit_direction_and_route(library):
    with pytest.raises(ValueError, match='Select a physical route'):
        library.create(b'map', b'metric', expected_revision=None,
                       route_id='a'*64, direction=None)
    with pytest.raises(ValueError, match='Select a physical route'):
        library.create(b'map', b'metric', expected_revision=None,
                       route_id='../../other', direction='clockwise')
    assert library.status()['id'] is None
