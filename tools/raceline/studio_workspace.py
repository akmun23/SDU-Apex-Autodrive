"""Portable, opt-in, read-only discovery of Raceline Studio's local data folders.

Opening a workspace never opens a solver catalog, imports a job, certifies a line,
or walks the checkout. The six known leaves are flat; arbitrary files are not opened.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
import stat


DEFAULT_DIR = 'studio-data'
ZONE = {
    'maps': ('.pgm', '.yaml', '.yml'),
    'racelines/accepted': ('.csv',),
    'racelines/candidates': ('.csv',),
    'jobs': ('.json',),
    'replays': ('.mcap', '.db3'),
    'reports': ('.json',),
}
MAX_ENTRIES = 2048  # Includes unsupported files, directories, symlinks and incomplete pairs.
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW


class WorkspaceError(ValueError):
    pass


@contextmanager
def _directory(parts, parent=None):
    """Walk every component through an already opened directory; never follow links."""
    with ExitStack() as stack:
        fd = parent
        if fd is None:
            fd = os.open('/', DIR_FLAGS)
            stack.callback(os.close, fd)
        for part in parts:
            if not part or part in ('.', '..') or '/' in part:
                raise WorkspaceError('Invalid workspace path component.')
            fd = os.open(part, DIR_FLAGS, dir_fd=fd)
            stack.callback(os.close, fd)
        yield fd


def _root(path):
    path = Path(path)
    if not path.is_absolute() or path.anchor != '/' or '..' in path.parts or path == Path('/'):
        raise WorkspaceError('Choose an absolute local workspace folder, not / or a path containing "..".')
    return _directory(path.parts[1:])


def _identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@dataclass(frozen=True)
class Member:
    name: str
    stamp: tuple[int, ...]

    @property
    def size(self):
        return self.stamp[2]


@dataclass(frozen=True)
class Asset:
    zone: str
    members: tuple[Member, ...]

    @property
    def relative(self):
        return self.zone + '/' + self.members[0].name

    @property
    def display(self):
        return self.relative + (' + ' + self.members[1].name if len(self.members) == 2 else '')


@dataclass(frozen=True)
class Workspace:
    root: Path
    root_id: tuple[int, int]
    assets: tuple[Asset, ...]
    absent: tuple[str, ...]
    ignored: int
    incomplete_maps: tuple[str, ...]

    def require_current(self):
        with _root(self.root) as fd:
            if _identity(os.fstat(fd))[:2] != self.root_id:
                raise WorkspaceError('The workspace was replaced. Refresh before opening.')

    @contextmanager
    def mcap_source(self, asset, limit):
        '''Stream the exact indexed local file, not a path looked up by the decoder.'''
        if (asset not in self.assets or asset.zone != 'replays' or len(asset.members) != 1
                or Path(asset.members[0].name).suffix.lower() != '.mcap'):
            raise WorkspaceError('Choose an indexed MCAP recording from this workspace.')
        member = asset.members[0]
        with _root(self.root) as root_fd, _directory(('replays',), root_fd) as replay_fd:
            if _identity(os.fstat(root_fd))[:2] != self.root_id:
                raise WorkspaceError('The workspace was replaced. Refresh before opening.')
            directory_id = _identity(os.fstat(replay_fd))[:2]
            fd = os.open(member.name, FILE_FLAGS, dir_fd=replay_fd)
            with os.fdopen(fd, 'rb') as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                        or _identity(info) != member.stamp):
                    raise WorkspaceError('Recording changed after discovery. Refresh before opening.')
                if not 0 < info.st_size <= limit:
                    raise WorkspaceError('Select a nonempty finalized MCAP within the import size limit.')
                yield stream, info
                # A strong check at both ends: pin the inode while reading; do
                # not publish results after writes, renames or folder removal.
                with _root(self.root) as current_root_fd:
                    if _identity(os.fstat(current_root_fd))[:2] != self.root_id:
                        raise WorkspaceError('The workspace was replaced. Refresh before opening.')
                    with _directory(('replays',), current_root_fd) as current_fd:
                        current = os.stat(member.name, dir_fd=current_fd, follow_symlinks=False)
                        if (_identity(os.fstat(current_fd))[:2] != directory_id
                                or _identity(os.fstat(stream.fileno())) != member.stamp
                                or _identity(current) != member.stamp or current.st_nlink != 1):
                            raise WorkspaceError('Recording changed while reading. Refresh before opening.')

    def map_payload(self, asset):
        if asset.zone != 'maps' or asset not in self.assets:
            raise WorkspaceError('Choose a listed map pair from this workspace.')
        from optimizer_map_routes import MAX_PGM, MAX_YAML
        with _root(self.root) as root_fd, _directory(('maps',), root_fd) as maps_fd:
            if _identity(os.fstat(root_fd))[:2] != self.root_id:
                raise WorkspaceError('The workspace was replaced. Refresh before opening.')
            image, metadata = (_snapshot(maps_fd, m, cap) for m, cap in zip(asset.members, (MAX_PGM, MAX_YAML)))
        return image, metadata


def _snapshot(dir_fd, member, limit):
    fd = os.open(member.name, FILE_FLAGS, dir_fd=dir_fd)
    try:
        s = os.fstat(fd)
        if _identity(s) != member.stamp or not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
            raise WorkspaceError('Asset changed after discovery. Refresh before opening.')
        if not 0 < s.st_size <= limit:
            raise WorkspaceError(f'{member.name} is empty or larger than {limit:,} bytes.')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            content = stream.read(limit + 1)
        if len(content) != s.st_size or _identity(os.fstat(fd)) != member.stamp:
            raise WorkspaceError('Asset changed during reading. Refresh before opening.')
        return content
    finally:
        os.close(fd)


def discover(path):
    """Take a bounded metadata snapshot. Missing zones are reported, never created."""
    path = Path(path)
    assets, absent, incomplete = [], [], []
    visited = ignored = 0
    with _root(path) as root_fd:
        root_id = _identity(os.fstat(root_fd))[:2]
        for zone, extensions in ZONE.items():
            maps = {}
            with ExitStack() as stack:
                try:
                    zfd = stack.enter_context(_directory(zone.split('/'), root_fd))
                except FileNotFoundError:
                    absent.append(zone)
                    continue
                # Other failures (permissions, symlinked leaves, etc.) invalidate the
                # entire index; don't display a partially inaccessible project as empty.
                before = _identity(os.fstat(zfd))
                with os.scandir(zfd) as entries:
                    for e in entries:
                        visited += 1
                        if visited > MAX_ENTRIES:
                            raise WorkspaceError(f'More than {MAX_ENTRIES} directory entries. No partial index shown.')
                        name = e.name
                        suffix = Path(name).suffix.lower()
                        if (not name.isprintable() or name.startswith('.') or suffix not in extensions):
                            ignored += 1
                            continue
                        info = e.stat(follow_symlinks=False)
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                            ignored += 1
                            continue
                        member = Member(name, _identity(info))
                        if zone == 'maps':
                            maps.setdefault(Path(name).stem, []).append(member)
                        else:
                            assets.append(Asset(zone, (member,)))
                if before != _identity(os.fstat(zfd)):
                    raise WorkspaceError(f'{zone} changed during discovery. Refresh to try again.')
            for stem, members in maps.items():
                image = [m for m in members if m.name.lower().endswith('.pgm')]
                metadata = [m for m in members if m.name.lower().endswith(('.yaml', '.yml'))]
                if len(image) == len(metadata) == 1:
                    assets.append(Asset(zone, (image[0], metadata[0])))
                else:
                    incomplete.append(stem)
    return Workspace(path, root_id, tuple(sorted(assets, key=lambda a: a.relative)),
                     tuple(absent), ignored, tuple(sorted(incomplete)))


def replay_mcap(workspace, asset, cancel=None):
    '''Share the existing bounded MCAP decoder without asking it to reopen a path.'''
    from apex_studio.bags import MAX_FILE, read_mcap_source
    return read_mcap_source(asset.members[0].name, lambda: workspace.mcap_source(asset, MAX_FILE), cancel)


def preview_map(workspace, asset):
    """Use exactly the two captured inputs; never follow the YAML's image path."""
    image, metadata = workspace.map_payload(asset)
    return preview_map_pair(asset, image, metadata)


def preview_map_pair(asset, image, metadata):
    import yaml
    from optimizer_preview_catalog import PreviewCatalog

    # The existing adapter rejects anchors, large YAML, aliases, dangerous tags and
    # nonlocal image names before normalization. Check original image identity too.
    proposal = PreviewCatalog.preview(image, metadata)
    if yaml.safe_load(metadata)['image'] != asset.members[0].name:
        raise WorkspaceError('The YAML image name does not match the catalogued PGM. No preview loaded.')
    if not proposal.get('routes'):
        raise WorkspaceError(proposal.get('route_error') or 'No supported closed route in this map.')
    return proposal
