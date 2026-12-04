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
from apex_studio.tests.test_bags import make_bag
from apex_studio import bags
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


@pytest.mark.parametrize('which', ['ancestor', 'root', 'parent-zone', 'leaf-zone'])
def test_linked_directories_fail_closed(tmp_path, which):
    real = tmp_path/'real'; real.mkdir()
    target = tmp_path/'external'; target.mkdir()
    if which == 'ancestor':
        (target/'nested').mkdir()
        (real/'link').symlink_to(target, target_is_directory=True)
        path = real/'link/nested'
    elif which == 'root':
        (real/'link').symlink_to(target, target_is_directory=True)
        path = real/'link'
    else:
        rel = 'racelines' if which == 'parent-zone' else 'reports'
        (real/rel).symlink_to(target, target_is_directory=True)
        path = real
    with pytest.raises(OSError):
        lib.discover(path)


@pytest.mark.parametrize('path', [Path('/'), Path('../data'), Path('/tmp/data/../nested')])
def test_bad_root_syntax(path):
    with pytest.raises(lib.WorkspaceError):
        lib.discover(path)


@pytest.mark.parametrize('substitute', ['rewrite', 'inode', 'symlink', 'fifo', 'directory', 'workspace'])
def test_map_must_be_same_files_as_discovered(tmp_path, substitute):
    root = tmp_path/'data'
    meta = put(root, 'maps/a.yaml', b'image: a.pgm')
    pgm = put(root, 'maps/a.pgm', b'abcdef')
    w = lib.discover(root); a = w.assets[0]
    assert w.map_payload(a) == (b'abcdef', b'image: a.pgm')
    if substitute == 'rewrite':
        pgm.write_bytes(b'changed')
    elif substitute == 'inode':
        other = pgm.with_suffix('.other'); other.write_bytes(b'abcdef'); other.replace(pgm)
    elif substitute == 'symlink':
        pgm.unlink(); pgm.symlink_to(meta)
    elif substitute == 'directory':
        pgm.unlink(); pgm.mkdir()
    elif substitute == 'fifo':
        pgm.unlink(); os.mkfifo(pgm)
    else:
        root.rename(tmp_path/'old')
        # Original inodes kept, but the folder is now a different workspace.
        (root/'maps').mkdir(parents=True); old=tmp_path/'old/maps'
        for f in old.iterdir():
            f.rename(root/'maps'/f.name)
    with pytest.raises((ValueError, OSError)):
        w.map_payload(a)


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


@pytest.mark.parametrize('name', ['test spaced.mcap', 'test uppercase.MCAP'])
def test_workspace_mcap_uses_existing_decoder_without_reopening_by_path(tmp_path, monkeypatch, name):
    path,w,a = recording(tmp_path,name)
    expected = bags.read_bag(path) if path.suffix=='.mcap' else None
    content = path.read_bytes()
    def no_path(*args, **kwargs):
        pytest.fail('A workspace recording must not be reopened from a path.')
    monkeypatch.setattr(bags, 'local_file', no_path)
    monkeypatch.setattr(bags, 'declared_paths', no_path)
    got = lib.replay_mcap(w,a)
    assert got.paths == (name,)
    assert got.count == 3 and got.kind == 'MCAP' and path.read_bytes() == content
    if expected is not None:
        assert got == expected
    with pytest.raises(bags.BagError, match='cancelled'):
        lib.replay_mcap(w,a,lambda:True)


@pytest.mark.parametrize('substitute', ['rewrite','inode','symlink','fifo','hardlink','workspace'])
def test_workspace_mcap_fails_closed_before_import(tmp_path, substitute):
    path,w,a = recording(tmp_path/'studio')
    raw = path.read_bytes()
    if substitute == 'rewrite':
        path.write_bytes(raw + b'new')
    elif substitute == 'inode':
        other = path.with_suffix('.copy'); other.write_bytes(raw); other.replace(path)
    elif substitute == 'symlink':
        other = path.with_suffix('.copy'); path.rename(other); path.symlink_to(other)
    elif substitute == 'fifo':
        path.unlink(); os.mkfifo(path)
    elif substitute == 'hardlink':
        os.link(path,path.with_suffix('.copy'))
    else:
        w.root.rename(tmp_path/'old-studio')
        path.parent.mkdir(parents=True); path.write_bytes(raw)
    with pytest.raises((bags.BagError, lib.WorkspaceError)):
        lib.replay_mcap(w,a)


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
