"""Private synthetic local data only. No simulator, solver, process jobs or ROS."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import studio_workspace as lib
from test_optimizer_desktop import files
from test_optimizer_bags import make_bag
import optimizer_bags as bags
from test_desktop_entry import launch


def put(root, rel, raw=b'unreadable as data'):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


def test_portable_catalog_never_reads_or_grants_acceptance(tmp_path, monkeypatch):
    root = tmp_path / 'project data'
    for zone, name in [('racelines/accepted', 'sample.csv'), ('racelines/candidates', 'sample.csv'),
                       ('jobs', 'job.json'), ('replays', 'bag.mcap'), ('reports', 'summary.json')]:
        put(root, zone + '/' + name)
    put(root, 'maps/course one.yaml')
    put(root, 'maps/course one.pgm')
    put(root, 'maps/broken.pgm')
    put(root, 'maps/two.yaml'); put(root, 'maps/two.yml'); put(root, 'maps/two.pgm')
    put(root, 'jobs/subdir/not-deep.json')
    put(root, 'foreign/ignore.json')
    (root/'jobs/link.json').symlink_to(root/'jobs/job.json')
    os.mkfifo(root/'jobs/fifo.json')
    os.link(root/'jobs/job.json', root/'jobs/second.json')
    put(root, 'jobs/real.json')
    monkeypatch.setattr(os, 'fdopen', lambda *args, **kw: pytest.fail('must not open file contents'))
    catalog = lib.discover(root)
    assert not catalog.absent
    assert catalog.ignored == 5  # two hardlink names, directory, symlink, FIFO
    assert catalog.incomplete_maps == ('broken', 'two')
    assert [a.display for a in catalog.assets] == [
        'jobs/real.json', 'maps/course one.pgm + course one.yaml', 'racelines/accepted/sample.csv',
        'racelines/candidates/sample.csv', 'replays/bag.mcap', 'reports/summary.json']
    other = tmp_path / 'renamed'
    root.rename(other)
    assert [a.display for a in lib.discover(other).assets] == [a.display for a in catalog.assets]


def test_empty_and_over_budget_fail_without_partial_list(tmp_path, monkeypatch):
    catalog = lib.discover(tmp_path)
    assert not catalog.assets and catalog.absent == tuple(lib.ZONE)
    monkeypatch.setattr(lib, 'MAX_ENTRIES', 2)
    for n in range(3):
        put(tmp_path, 'reports/' + str(n) + '.txt')
    with pytest.raises(lib.WorkspaceError, match='No partial index'):
        lib.discover(tmp_path)


def test_linked_workspace_and_zone_are_rejected(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    target = tmp_path / 'external'
    target.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(OSError):
        lib.discover(link)
    (real / 'reports').symlink_to(target, target_is_directory=True)
    with pytest.raises(OSError):
        lib.discover(real)


@pytest.mark.parametrize('replace', [False, True])
def test_map_must_be_same_files_as_discovered(tmp_path, replace):
    put(tmp_path, 'maps/a.yaml', b'image: a.pgm')
    pgm = put(tmp_path, 'maps/a.pgm', b'abcdef')
    workspace = lib.discover(tmp_path)
    asset = workspace.assets[0]
    assert workspace.map_payload(asset) == (b'abcdef', b'image: a.pgm')
    if replace:
        replacement = pgm.with_suffix('.other')
        replacement.write_bytes(b'abcdef')
        replacement.replace(pgm)
    else:
        pgm.write_bytes(b'changed')
    with pytest.raises((ValueError, OSError)):
        workspace.map_payload(asset)


def test_map_name_binding_and_real_preview(tmp_path):
    (tmp_path/'maps').mkdir(); pair = files(tmp_path/'maps')
    w = lib.discover(tmp_path); approved_shape=lib.preview_map(w, w.assets[0])
    assert len(approved_shape['routes']) == 2  # synthetic two-loop geometry only
    yaml = pair['Map metadata']
    yaml.write_text(yaml.read_text().replace('circuit.pgm', 'other.pgm'))
    w = lib.discover(tmp_path)
    with pytest.raises(lib.WorkspaceError, match='does not match'):
        lib.preview_map(w, w.assets[0])


def recording(root, name='test spaced.mcap'):
    path = root/'replays'/name
    path.parent.mkdir(parents=True)
    make_bag(path)
    w = lib.discover(root)
    return path, w, w.assets[0]


def test_workspace_mcap_uses_existing_decoder_without_reopening_by_path(tmp_path, monkeypatch):
    path,w,a = recording(tmp_path)
    expected = bags.read_bag(path)
    content = path.read_bytes()
    def no_path(*args, **kwargs):
        pytest.fail('A workspace recording must not be reopened from a path.')
    monkeypatch.setattr(bags, 'local_file', no_path)
    monkeypatch.setattr(bags, 'declared_paths', no_path)
    got = lib.replay_mcap(w,a)
    assert got.paths == (path.name,)
    assert got.count == 3 and got.kind == 'MCAP' and path.read_bytes() == content
    assert got == expected
    with pytest.raises(bags.BagError, match='cancelled'):
        lib.replay_mcap(w,a,lambda:True)


def test_workspace_mcap_cannot_be_substituted_with_a_symlink(tmp_path):
    path, workspace, asset = recording(tmp_path / 'studio')
    replacement = path.with_suffix('.copy')
    path.rename(replacement)
    path.symlink_to(replacement)
    with pytest.raises((bags.BagError, lib.WorkspaceError)):
        lib.replay_mcap(workspace, asset)


@pytest.mark.parametrize('change', ['same_inode', 'replay_folder', 'workspace_folder'])
def test_workspace_mcap_never_returns_parsed_data_if_identity_changes(tmp_path, monkeypatch, change):
    path,w,a=recording(tmp_path/'studio')
    dec=bags.read_mcap
    def changed(*args, source, **kwargs):
        @contextmanager
        def mutated():
            with source() as opened:
                yield opened
                if change=='same_inode':
                    path.write_bytes(b'changed during import')
                elif change=='workspace_folder':
                    w.root.rename(tmp_path/'old')
                    path.parent.mkdir(parents=True)
                else:
                    path.parent.rename(w.root/'old')
                    path.parent.mkdir()
                    path.write_bytes(b'different recording now')
        return dec(*args,source=mutated,**kwargs)
    monkeypatch.setattr(bags,'read_mcap',changed)
    with pytest.raises(lib.WorkspaceError, match='Refresh before opening'):
        lib.replay_mcap(w,a)


def test_summary_from_actual_launcher_is_pure_and_explicit(launch, tmp_path):
    run,home = launch
    root = tmp_path/'studio with spaces'
    report = put(root,'reports/a report.json',b'not parsed or verified')
    census = set(tmp_path.rglob('*')); snapshot = report.stat()
    ok = run('--workspace-summary', str(root))
    assert ok.returncode == 0, ok.stderr
    result = json.loads(ok.stdout)
    assert result['mode'] == 'workspace-inventory-only'
    assert result['assets'] == ['reports/a report.json'] and 'maps' in result['missing_folders']
    assert snapshot.st_mtime_ns == report.stat().st_mtime_ns and set(tmp_path.rglob('*')) == census
    bad = run('--workspace-summary', str(tmp_path/'missing'))
    assert bad.returncode == 1 and 'Could not open workspace' in bad.stderr and not list(home.iterdir())
    collision = run('--status', '--workspace-summary', str(root))
    assert collision.returncode == 2
