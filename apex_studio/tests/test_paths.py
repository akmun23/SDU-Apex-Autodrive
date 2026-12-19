from __future__ import annotations

import os
import pytest
from apex_studio.maps.catalog import MapCatalog
from apex_studio.core.paths import ApiError, init_workspace, open_file, safe_join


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


def test_map_and_line_catalog_reject_symlink_escapes(tmp_path):
    workspace = tmp_path / "workspace"
    init_workspace(workspace)
    assert not (workspace / "reports").exists()
    existing = workspace / "reports" / "saved.txt"
    existing.parent.mkdir()
    existing.write_text("keep")
    init_workspace(workspace)
    assert existing.read_text() == "keep"
    external = tmp_path / "leaf.csv"
    external.write_text("s_m,x_m,y_m\n0,0,0\n1,0,1\n")
    (workspace / "racelines/candidates/escape.csv").symlink_to(external)
    (workspace / "maps/escape.yaml").symlink_to(external)
    catalog = MapCatalog(tmp_path / "repo", workspace)
    assert not catalog.racelines() and not catalog.maps()
