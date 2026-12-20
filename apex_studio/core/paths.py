"""Workspace layout and bounded file reads inside approved roots."""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager, ExitStack
from pathlib import Path
from typing import BinaryIO, Iterator

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORKSPACE = REPO / "studio-data"
OPTIMIZER_DIR = "optimizer-searches"
WORKSPACE_DIRS = ("maps", "racelines/accepted", "racelines/candidates", "jobs", "replays", "overlays", "mapping", OPTIMIZER_DIR)
TEXT_LIMIT = 1024 * 1024
IMAGE_LIMIT = 16 * 1024 * 1024
FileVersion = tuple[int, int, int, int, int]


class ApiError(Exception):
    """An HTTP error with a stable code and a display message."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class FileChangedError(ValueError):
    """The selected file version changed before or during a bounded read."""


def display_path(root: Path, raw: object) -> str | None:
    """Return repository-relative provenance or an external file's basename."""
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        if not path.is_relative_to(root):
            return path.name or None
        path = path.relative_to(root)
    if ".." in path.parts or ".git" in path.parts:
        return path.name or None
    return path.as_posix() if path.name else None


def safe_join(root: Path, rel: str, *, follow_links: bool = True) -> Path:
    """Resolve a relative path inside root and reject Git internals."""
    relative = Path(rel)
    if relative.is_absolute() or "\0" in rel or ".." in relative.parts:
        raise ApiError(400, "invalid_path", "Choose a relative path inside the root.")
    if ".git" in relative.parts:
        raise ApiError(403, "forbidden_path", "Git internals are private.")
    root = root.resolve()
    if ".git" in root.parts:
        raise ApiError(403, "forbidden_path", "Git internals are private.")
    try:
        path = (root / relative).resolve(strict=True)
    except FileNotFoundError as exc:
        # Even a dangling link can point outside the root.
        try:
            path = (root / relative).resolve()
        except (OSError, RuntimeError) as error:
            raise ApiError(403, "forbidden_path", "Unable to resolve this path.") from error
        if path.is_relative_to(root) and ".git" not in path.relative_to(root).parts:
            raise ApiError(404, "path_not_found", "Path does not exist.") from exc
    except (OSError, RuntimeError) as exc:
        raise ApiError(403, "forbidden_path", "Unable to resolve this path.") from exc
    if (not path.is_relative_to(root) or ".git" in path.relative_to(root).parts
            or (not follow_links and path != root / relative)):
        raise ApiError(403, "forbidden_path", "Path is outside the accessible root.")
    return path


def init_workspace(workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    for name in WORKSPACE_DIRS:
        path = workspace
        for part in Path(name).parts:
            path /= part
            if path.is_symlink():
                raise OSError(f"Workspace directory must not be a symlink: {path}")
            path.mkdir(exist_ok=True)


@contextmanager
def _directory_fd(root: Path, directory: Path) -> Iterator[int]:
    with ExitStack() as stack:
        try:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            parent = os.open(root, flags)
            stack.callback(os.close, parent)
            for part in directory.relative_to(root).parts:
                parent = os.open(part, flags, dir_fd=parent)
                stack.callback(os.close, parent)
        except NotADirectoryError as exc:
            raise ApiError(400, "not_a_directory", "Choose a directory.") from exc
        except OSError as exc:
            raise ApiError(403, "unreadable_directory", "Unable to open this directory.") from exc
        yield parent


@contextmanager
def open_directory(root: Path, rel: str, *, follow_links: bool = True) -> Iterator[tuple[int, Path]]:
    """Pin a directory and return its descriptor and resolved path."""
    root = root.resolve()
    path = safe_join(root, rel, follow_links=follow_links)
    with _directory_fd(root, path) as fd:
        yield fd, path


@contextmanager
def _open_regular_file_at(parent: int, name: str, *, checked: bool = False) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    with ExitStack() as stack:
        try:
            if not checked and not stat.S_ISREG(os.stat(name, follow_symlinks=False, dir_fd=parent).st_mode):
                raise ApiError(403, "not_a_file", "Choose a regular file.")
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
        except OSError as exc:
            raise ApiError(403, "unreadable_file", "Unable to open this file.") from exc
        if not stat.S_ISREG(info.st_mode):
            raise ApiError(403, "not_a_file", "Choose a regular file.")
        stream = stack.enter_context(os.fdopen(fd, "rb", closefd=False))
        yield stream, info


@contextmanager
def _open_resolved_file(root: Path, rel: str, *, follow_links: bool = True) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    path = safe_join(root, rel, follow_links=follow_links)
    if path == root:
        raise ApiError(403, "not_a_file", "Choose a regular file.")
    with _directory_fd(root, path.parent) as parent, _open_regular_file_at(parent, path.name) as opened:
        yield opened


@contextmanager
def open_file(root: Path, rel: str, *, follow_links: bool = True) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    """Pin a regular file before reading, even if a path changes during lookup."""
    with _open_resolved_file(root.resolve(), rel, follow_links=follow_links) as opened:
        yield opened


@contextmanager
def open_child_file(root: Path, name: str) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    """Open direct regular children without resolving the same directory repeatedly."""
    root = root.resolve()
    if name and name not in (".", "..", ".git") and "/" not in name and "\0" not in name and ".git" not in root.parts:
        with _directory_fd(root, root) as parent:
            try:
                mode = os.stat(name, follow_symlinks=False, dir_fd=parent).st_mode
            except OSError:
                pass
            else:
                if stat.S_ISREG(mode):
                    with _open_regular_file_at(parent, name, checked=True) as opened:
                        yield opened
                    return
    # Resolve in-root symlinks without reselecting a replaced root.
    with _open_resolved_file(root, name) as opened:
        yield opened


def file_version(info: os.stat_result) -> FileVersion:
    """Identify a pinned file even across same-size edits with preserved mtime."""
    return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size


def read_bounded(root: Path, rel: str, cap: int, *, follow_links: bool = True,
                 expected_version: FileVersion | None = None) -> bytes:
    with open_file(root, rel, follow_links=follow_links) as (stream, info):
        if not 0 < info.st_size <= cap:
            raise ValueError("File exceeds its read limit or is empty.")
        version = file_version(info)
        if expected_version is not None and version != expected_version:
            raise FileChangedError("Input file changed during selection. Select a finalized copy.")
        raw = stream.read(cap + 1)
        if len(raw) != info.st_size or file_version(os.fstat(stream.fileno())) != version:
            raise FileChangedError("Input file changed during read. Select a finalized copy.")
    return raw
