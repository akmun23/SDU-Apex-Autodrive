from __future__ import annotations

import os
import shutil

import pytest

from apex_studio.api import repo
from apex_studio.paths import ApiError, IMAGE_LIMIT, REPO, TEXT_LIMIT
from apex_studio.server import Response


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "tools").mkdir()
    (root / "tools" / "trial.py").write_text("print('apex')\n# apex\n")
    (root / "README.md").write_text("Intro\n# Apex Studio\n# Follow-up\n")
    (root / "tools" / "Guide.md").write_text("# Using the tools\n")
    for name in ("build", "build-test", ".venv", "third_party", "live_runs/path/run", ".git"):
        directory = root / name
        directory.mkdir(parents=True)
        (directory / "secret.md").write_text("# apex secret\n")
    (tmp_path / "outside.txt").write_text("private")
    (root / "escape.txt").symlink_to(tmp_path / "outside.txt")
    return repo.Repository(root)


def test_component_index_docs_and_refresh(repository):
    components, docs = repository.index()
    assert {row["path"]: row["title"] for row in docs} == {
        "README.md": "Apex Studio", "tools/Guide.md": "Using the tools",
    }
    assert docs[0]["group"] == "root" and docs[1]["group"] == "tools"
    tools = next(row for row in components if row["id"] == "tools")
    assert tools["stats"] == {"files": 2, "lines_by_language": {"Python": 2, "Markdown": 1}}
    test = repository.root / "tools" / "test_trial.py"
    test.write_text("assert True\n")
    assert repository.index()[0] is components
    repository.refresh()
    updated = next(row for row in repository.index()[0] if row["id"] == "tools")
    assert updated["stats"]["files"] == 3
    assert updated["tests"]["files"] == 1
    assert updated["tests"]["runner"] == "pytest"


def test_find_files_ranks_names_and_stays_inside_the_walk(repository):
    (repository.root / "tools" / "guide_notes.txt").write_text("x")
    found = repository.find_files("guide", 10)
    assert found["files"] == ["tools/Guide.md", "tools/guide_notes.txt"] and not found["truncated"]
    assert repository.find_files("tools trial", 10)["files"] == ["tools/trial.py"]
    assert repository.find_files("md", 1) == {"query": "md", "files": ["README.md"], "truncated": True}
    assert repository.find_files("secret", 10)["files"] == ["third_party/secret.md"]
    (repository.root / "fresh.py").write_text("x")
    assert "fresh.py" not in repository.find_files("fresh", 5)["files"]
    repository.refresh()
    assert repository.find_files("fresh", 5)["files"] == ["fresh.py"]
    for query, limit in (("", 5), ("a\0b", 5), ("a", 101)):
        with pytest.raises(ApiError):
            repository.find_files(query, limit)


def test_real_component_paths_exist():
    components = repo.Repository(REPO).index()[0]
    assert len(components) == 12
    assert all((REPO / row["path"]).is_dir() for row in components)
    assert all((REPO / item["path"]).exists() for row in components for item in row["entry"] + row["docs"])


def test_tree_text_raw_and_size_limits(repository):
    root = repository.root
    os.mkfifo(root / "pipe")
    assert [entry["name"] for entry in repository.tree("")["entries"]] == ["third_party", "tools", "README.md"]
    assert repository.tree("tools")["entries"][1]["language"] == "Python"
    assert repository.file("README.md")["lines"] == 3
    assert repository.file("README.md", raw=True).headers["Content-Disposition"] == "attachment"
    with pytest.raises(ApiError):
        repository.file("escape.txt", raw=True)
    with pytest.raises(ApiError):
        repository.file("pipe")
    with pytest.raises(ApiError):
        repository.tree("live_runs/path/run")
    (root / "binary.dat").write_bytes(b"binary\0")
    assert repository.file("binary.dat")["binary"]
    with (root / "wide.txt").open("wb") as stream:
        stream.truncate(TEXT_LIMIT + 1)
    assert repository.file("wide.txt") == {"path": "wide.txt", "truncated": True, "size": TEXT_LIMIT + 1}
    download = repository.file("wide.txt", raw=True)
    assert isinstance(download, Response) and download.headers["Content-Disposition"] == "attachment"
    image = root / "img.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    raw = repository.file("img.png", raw=True)
    assert isinstance(raw, Response) and raw.content_type == "image/png"
    with image.open("wb") as stream:
        stream.truncate(IMAGE_LIMIT + 1)
    assert repository.file("img.png", raw=True)["truncated"]


@pytest.mark.parametrize("use_rg", [False, True])
def test_search_bounds_and_excludes_ignored_dirs(repository, monkeypatch, use_rg):
    executable = shutil.which("rg") if use_rg else None
    if use_rg and not executable:
        pytest.skip("rg is unavailable")
    monkeypatch.setattr(repo.shutil, "which", lambda _: executable)
    result = repository.search("apex", 2)
    assert result["truncated"] and len(result["results"]) == 2
    all_hits = repository.search("APEX", 200)
    assert not all_hits["truncated"]
    assert {row["path"] for row in all_hits["results"]} == {"README.md", "third_party/secret.md", "tools/trial.py"}
    with pytest.raises(ApiError):
        repository.search("apex", 201)
    with pytest.raises(ApiError):
        repository.search("", 5)


def test_git_parses_status_renames_and_history(repository, monkeypatch):
    status = (
        "# branch.oid abc\0# branch.head work\0# branch.ab +2 -1\0"
        "2 R. N... 100644 100644 100644 abc def R100 renamed path\0source path\0"
        "? test.txt\0"
    )
    recent = "abcd\0Readiness panel\0Apex Team\0" + "2026-12-04T11:00:00+01:00\0"
    calls = []

    def git(root, *args, timeout=3):
        calls.append(args[0])
        assert root == repository.root and 0 < timeout <= 3
        return status if args[0] == "status" else recent

    monkeypatch.setattr(repo, "_git", git)
    snapshot = repository.git()
    assert snapshot["branch"] == "work" and snapshot["commit"] == "abc"
    assert snapshot["dirty"] and snapshot["ahead"] == 2
    assert snapshot["changed"] == [{"path": "renamed path", "status": "R "}, {"path": "test.txt", "status": "??"}]
    assert snapshot["recent"] == [{"hash": "abcd", "subject": "Readiness panel", "author": "Apex Team",
                                   "date": "2026-12-04T11:00:00+01:00"}]
    assert repository.git() is snapshot
    assert calls == ["status", "log"]
