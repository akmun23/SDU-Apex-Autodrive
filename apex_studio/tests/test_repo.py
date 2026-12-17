from __future__ import annotations

import json
import os
import pytest
import re
from apex_studio.api import register_all, repo
from apex_studio.api.repo import Repository
from apex_studio.component_view import ComponentView, console_scripts, launch_file
from apex_studio.docs import headings
from apex_studio.paths import ApiError, IMAGE_LIMIT, REPO, TEXT_LIMIT
from apex_studio.server import Response, Router
from apex_studio.tests.test_server import local_request
from types import SimpleNamespace


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "tools").mkdir()
    (root / "tools" / "trial.py").write_text("print('apex')\n# apex\n")
    (root / "README.md").write_text("Intro\n# Apex Studio\n# Follow-up\n")
    (root / "tools" / "Guide.md").write_text("# Using the tools\n")
    for name in ("build", "build-test", ".venv", "reference", "live_runs/path/run", ".git"):
        directory = root / name
        directory.mkdir(parents=True)
        (directory / "secret.md").write_text("# apex secret\n")
    (tmp_path / "outside.txt").write_text("private")
    (root / "escape.txt").symlink_to(tmp_path / "outside.txt")
    return repo.Repository(root)


def test_tree_text_raw_and_size_limits(repository):
    root = repository.root
    os.mkfifo(root / "pipe")
    assert [entry["name"] for entry in repository.tree("")["entries"]] == ["reference", "tools", "README.md"]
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


def test_search_bounds_and_excludes_ignored_dirs(repository, monkeypatch):
    monkeypatch.setattr(repo.shutil, "which", lambda _: None)
    result = repository.search("apex", 2)
    assert result["truncated"] and len(result["results"]) == 2
    all_hits = repository.search("APEX", 200)
    assert not all_hits["truncated"]
    assert {row["path"] for row in all_hits["results"]} == {"README.md", "reference/secret.md", "tools/trial.py"}
    with pytest.raises(ApiError):
        repository.search("apex", 201)
    with pytest.raises(ApiError):
        repository.search("", 5)


LAUNCH = '''from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("profile", default_value="competition", description="Which profile"),
        Node(package="demo", executable="driver", name="driver_node"),
        Node(package=PACKAGE, executable="other"),
    ])
'''
SETUP = '''from setuptools import setup
setup(name="demo", entry_points={"console_scripts": ["driver = demo.driver:main", "replay=demo.replay:main"]})
'''
CMAKE = '''project(demo)
add_executable(solver src/solver.cpp)
add_library(core src/core.cpp)
ament_add_gtest(core_test test/core_test.cpp)
add_test(NAME smoke COMMAND solver)
'''
MESSAGE = '''# One drive command.
# Sent at 40 Hz.
std_msgs/Header header
float64 steering_rad  # radians, left positive
uint8 MODE_STOP=0
float64[<=3] tail
'''


def write(root, rel, text, mode=None):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if mode:
        path.chmod(mode)


@pytest.fixture
def mini(tmp_path):
    root = tmp_path / "repo"
    write(root, "sdu_apex_msgs/msg/Drive.msg", MESSAGE)
    write(root, "sdu_apex_autodrive/launch/run.launch.py", LAUNCH)
    write(root, "sdu_apex_autodrive/setup.py", SETUP)
    write(root, "sdu_apex_autodrive/README.md", "# Bridge\nConnects things.\n")
    write(root, "sdu_apex_autodrive/test/test_launch.py", "def test_x():\n    pass\n")
    write(root, "sdu_apex_autodrive/config/params.yaml", "/**:\n  ros__parameters:\n    a: 1\n")
    write(root, "sdu_apex_autodrive/config/other.yaml", "plain: true\n")
    write(root, "f1tenth_mpc/CMakeLists.txt", CMAKE)
    write(root, "f1tenth_mpc/util/plot.py", '"""Plot a run."""\n', 0o755)
    write(root, "f1tenth_mpc/src/solver.cpp", "// Solves the horizon problem.\nint main() {}\n")
    write(root, "raceline_optimizer/search.py", '"""Search for the fastest line."""\n')
    write(root, "raceline_optimizer/policy.json", "{}")
    write(root, "simulation/trials/run_closed_loop_trial.sh", "#!/bin/sh\n# Run one trial.\n", 0o755)
    write(root, "simulation/mapping/run_unity_mapping.sh", "#!/bin/sh\n", 0o755)
    write(root, "analysis/trials/export_trial_performance_report.py", '"""Create report."""\n')
    write(root, "f1tenth_planning/map_tools/clean_ros_occupancy_map.py", '"""Clean map."""\n')
    write(root, "tests/workflows/test_cli_workflows.py", "def test_workflow(): pass\n")
    write(root, "tools/verify_runtime_topic_policy.py", '"""Check topic policy."""\n')
    write(root, "docker/Dockerfile.dev", "FROM ubuntu:22.04 AS base\nFROM base AS tools\n")
    write(root, "docker/start.sh", "echo hi\n")
    write(root, "docs/architecture.md", "# Controller\nSee f1tenth_mpc/config for details.\n")
    write(root, "docs/other.md", "# Elsewhere\nNothing about it.\n")
    return repo.Repository(root)


def test_launch_file_and_setup_are_read_without_running_them():
    parsed = launch_file(LAUNCH)
    assert parsed["nodes"] == [{"package": "demo", "executable": "driver", "name": "driver_node"},
                               {"package": "PACKAGE", "executable": "other", "name": None}]
    assert parsed["arguments"] == [{"name": "profile", "default": "competition", "description": "Which profile"}]
    assert launch_file("def broken(:") == {"nodes": [], "arguments": []}
    assert console_scripts(SETUP) == [{"name": "driver", "target": "demo.driver:main"}, {"name": "replay", "target": "demo.replay:main"}]
    assert console_scripts("print(1)") == []


def test_http_contract(mini, tmp_path):
    from apex_studio.params import Params
    from apex_studio.paths import init_workspace

    init_workspace(tmp_path / "workspace")
    router = Router()
    register_all(router)
    app = SimpleNamespace(repository=mini, components=ComponentView(mini, lambda: router.routes), router=router,
                          params=SimpleNamespace(profiles=lambda: [
                              {"id": "mpc_practice", "name": "mpc practice", "path": "f1tenth_mpc/config/mpc_practice.yaml",
                               "component": "mpc", "count": 3}, {"id": "ekf", "name": "ekf", "path": "x", "component": "localization", "count": 1}]),
                          server_port=8700, token="fixture", web=tmp_path, workspace=tmp_path)
    status, _, body = local_request(app, "GET", "/api/repo/component/mpc", None, b"")
    payload = json.loads(body)
    assert status == 200 and payload["interfaces"]["profiles"] == [
        {"id": "mpc_practice", "name": "mpc practice", "path": "f1tenth_mpc/config/mpc_practice.yaml", "count": 3}]
    assert "profiles" not in json.loads(local_request(app, "GET", "/api/repo/component/msgs", None, b"")[2])["interfaces"]
    assert local_request(app, "GET", "/api/repo/component/missing", None, b"")[0] == 404
    listing = json.loads(local_request(app, "GET", "/api/repo/components", None, b"")[2])
    components = {item["id"]: item for item in listing["components"]}
    assert listing["root"] == str(mini.root) and components.keys() >= {"mpc", "msgs", "simulation", "analysis", "tests"}
    assert "tools" not in components and local_request(app, "GET", "/api/repo/tree?path=tools")[0] == 200
    assert components["simulation"]["stats"]["files"] == 2
    assert components["tests"]["tests"] == {"files": 1, "runner": "pytest", "command": "python3 -m pytest tests/workflows"}

    def component(ident):
        status, _, body = local_request(app, "GET", f"/api/repo/component/{ident}")
        assert status == 200
        return json.loads(body)

    sim = component("simulation")
    assert [row["folder"] for row in sim["interfaces"]["groups"]] == ["simulation/mapping", "simulation/trials"]
    assert {row["path"] for row in sim["entrypoints"]} == {
        "simulation/trials/run_closed_loop_trial.sh", "simulation/mapping/run_unity_mapping.sh",
    }
    assert component("analysis")["interfaces"]["groups"][0]["folder"] == "analysis/trials"
    assert component("planning")["interfaces"]["util"][0]["path"] == "f1tenth_planning/map_tools/clean_ros_occupancy_map.py"
    assert component("tests")["test_files"][0]["path"] == "tests/workflows/test_cli_workflows.py"


SAMPLE = """# Runtime `architecture`

## Packages and launch
```bash
# not a heading
## nor this
```
## Topic policy ##
### See [localization](localization.md)
## Topic policy
~~~
## hidden
~~~
## Topic policy
#hashtag is no heading
## 100% Ünicode & more
"""


def test_anchor_links_between_repository_documents_resolve_against_the_outline():
    repository = Repository(REPO)
    link = re.compile(r"\]\(([^)\s#]+\.md)?#([^)\s]+)\)")
    checked = 0
    for item in repository.index()[1]:
        for target, anchor in link.findall(repository.file(item["path"])["text"]):
            document = (REPO / item["path"]).parent / target if target else REPO / item["path"]
            if document.is_file():
                checked += 1
                assert anchor in {entry["anchor"] for entry in headings(document.read_text(encoding="utf-8-sig"))}, (item["path"], target, anchor)
    assert checked >= 5


def test_doc_endpoint_returns_title_outline_and_text(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/guide.md").write_text("intro\n\n# Guide\n\n## Steps\n")
    (tmp_path / "docs/notes.md").write_text("## only sections\n")
    (tmp_path / "docs/data.txt").write_text("# no\n")
    (tmp_path / "docs/blob.md").write_bytes(b"\xff\xfe\x00\x00")
    repository = Repository(tmp_path)
    router = Router()
    register_all(router)
    app = SimpleNamespace(repository=repository, router=router, server_port=8700, token="x", web=tmp_path, workspace=tmp_path)
    status, _, payload = local_request(app, "GET", "/api/repo/doc?path=docs/guide.md")
    body = json.loads(payload)
    assert status == 200 and body["title"] == "Guide" and [entry["anchor"] for entry in body["toc"]] == ["guide", "steps"]
    assert body["text"].startswith("intro") and len(body["modified"]) == 16
    assert json.loads(local_request(app, "GET", "/api/repo/doc?path=docs/notes.md")[2])["title"] == "notes"
    for path, code in [("docs/data.txt", 400), ("docs/blob.md", 415), ("docs/missing.md", 404), ("../escape.md", 400), ("", 400)]:
        assert local_request(app, "GET", f"/api/repo/doc?path={path}")[0] == code, path
    with pytest.raises(ApiError):
        repository.doc("docs/data.txt")
