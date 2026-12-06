from __future__ import annotations

import os

import pytest

from apex_studio.paths import ApiError, WORKSPACE_DIRS, init_workspace, open_file, safe_join


def test_workspace_creation(tmp_path):
    root = tmp_path / "workspace"
    init_workspace(root)
    assert all((root / name).is_dir() for name in WORKSPACE_DIRS)
    marker = root / "jobs" / "keep.log"
    marker.write_text("job output")
    init_workspace(root)
    assert marker.read_text() == "job output"


def test_workspace_rejects_linked_layout(tmp_path):
    root = tmp_path / "workspace"
    target = tmp_path / "other"
    root.mkdir()
    target.mkdir()
    (root / "racelines").symlink_to(target, target_is_directory=True)
    with pytest.raises(OSError):
        init_workspace(root)
    assert not list(target.iterdir())


def test_relative_paths_and_link_boundaries(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    regular = root / "data.txt"
    regular.write_text("hello")
    (root / "inside").symlink_to(regular)
    (root / "escape").symlink_to(tmp_path / "missing")
    (root / ".git").mkdir()
    (root / "git-link").symlink_to(root / ".git", target_is_directory=True)
    assert safe_join(root, "") == root
    assert safe_join(root, "inside") == regular
    with open_file(root, "inside") as (stream, info):
        assert info.st_size == 5
        assert stream.read() == b"hello"
    for path, code in [("../data.txt", 400), (str(regular), 400), ("x\0y", 400), (".git", 403),
                       ("escape", 403), ("git-link", 403), ("missing", 404)]:
        with pytest.raises(ApiError) as error:
            safe_join(root, path)
        assert error.value.status == code


def test_file_access_rejects_nonregular_files(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    (tmp_path / "folder").mkdir()
    for path in ("pipe", "folder", ""):
        with pytest.raises(ApiError, match="regular file"), open_file(tmp_path, path):
            pytest.fail("A nonregular file is accessible.")
