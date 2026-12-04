from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from apex_studio.api import register_all, repo
from apex_studio.component_view import ComponentView, cmake_targets, console_scripts, launch_file, message, summary
from apex_studio.paths import REPO, ApiError
from apex_studio.server import Router
from apex_studio.tests.test_server import local_request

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
    write(root, "tools/sim/run.sh", "#!/bin/sh\n# Run one trial.\n", 0o755)
    write(root, "tools/top.py", "x = 1\n")
    write(root, "docker/Dockerfile.dev", "FROM ubuntu:22.04 AS base\nFROM base AS tools\n")
    write(root, "docker/start.sh", "echo hi\n")
    write(root, "docs/mpc.md", "# Controller\nSee f1tenth_mpc/config for details.\n")
    write(root, "docs/other.md", "# Elsewhere\nNothing about it.\n")
    return repo.Repository(root)


def test_summary_reads_docstrings_and_comment_headers():
    assert summary('#!/usr/bin/env python\n"""Plot a run.\n\nMore."""\n', "Python") == "Plot a run."
    assert summary("#!/bin/sh\n\n# Run one trial.\necho\n", "Shell") == "Run one trial."
    assert summary("/**\n * Solves it.\n */\nint x;\n", "C++") == "Solves it."
    assert summary("int x;\n// late\n", "C++") == ""
    assert summary("def broken(:\n", "Python") == ""


def test_message_fields_constants_and_header():
    parsed = message(MESSAGE)
    assert parsed["header_comment"] == "One drive command. Sent at 40 Hz."
    assert parsed["fields"] == [
        {"type": "std_msgs/Header", "name": "header", "comment": ""},
        {"type": "float64", "name": "steering_rad", "comment": "radians, left positive"},
        {"type": "float64[<=3]", "name": "tail", "comment": ""},
    ]
    assert parsed["constants"] == [{"type": "uint8", "name": "MODE_STOP", "value": "0"}]


def test_launch_file_and_setup_are_read_without_running_them():
    parsed = launch_file(LAUNCH)
    assert parsed["nodes"] == [{"package": "demo", "executable": "driver", "name": "driver_node"},
                               {"package": "PACKAGE", "executable": "other", "name": None}]
    assert parsed["arguments"] == [{"name": "profile", "default": "competition", "description": "Which profile"}]
    assert launch_file("def broken(:") == {"nodes": [], "arguments": []}
    assert console_scripts(SETUP) == [{"name": "driver", "target": "demo.driver:main"}, {"name": "replay", "target": "demo.replay:main"}]
    assert console_scripts("print(1)") == []


def test_cmake_targets_with_line_numbers():
    assert cmake_targets(CMAKE) == [
        {"kind": "executable", "name": "solver", "line": 2}, {"kind": "library", "name": "core", "line": 3},
        {"kind": "test", "name": "core_test", "line": 4}, {"kind": "test", "name": "smoke", "line": 5}]


def test_component_record_carries_readme_entrypoints_configs_tests_and_docs(mini):
    detail = ComponentView(mini, lambda: []).detail("bridge")
    assert detail["readme"] == {"path": "sdu_apex_autodrive/README.md", "text": "# Bridge\nConnects things.\n"}
    assert {(item["kind"], item["name"]) for item in detail["entrypoints"]} == {
        ("console script", "driver"), ("console script", "replay"), ("launch", "run")}
    assert detail["configs"] == [{"path": "sdu_apex_autodrive/config/other.yaml", "kind": "yaml"},
                                 {"path": "sdu_apex_autodrive/config/params.yaml", "kind": "ros_params"}]
    assert [item["path"] for item in detail["test_files"]] == ["sdu_apex_autodrive/test/test_launch.py"]
    assert detail["interfaces"]["launch"][0]["path"].endswith("run.launch.py")
    assert [item["name"] for item in detail["interfaces"]["console_scripts"]] == ["driver", "replay"]
    assert ComponentView(mini, lambda: []).detail("mpc")["docs"] == [{"path": "docs/mpc.md", "title": "Controller"}]
    assert detail["stats"]["files"] == 6 and detail["id"] == "bridge"


def test_specialised_interfaces(mini):
    view = ComponentView(mini, lambda: [])
    [item] = view.detail("msgs")["interfaces"]["messages"]
    assert item["name"] == "Drive" and item["fields"][1]["name"] == "steering_rad"
    mpc = view.detail("mpc")
    assert [item["name"] for item in mpc["interfaces"]["targets"]] == ["solver", "core", "core_test", "smoke"]
    assert mpc["interfaces"]["util"] == [{"path": "f1tenth_mpc/util/plot.py", "language": "Python", "summary": "Plot a run.", "executable": True}]
    assert {key: mpc["top_files"][0][key] for key in ("path", "language", "lines", "summary")} == {
        "path": "f1tenth_mpc/src/solver.cpp", "language": "C++", "lines": 2, "summary": "Solves the horizon problem."}
    optimizer = view.detail("optimizer")["interfaces"]
    assert optimizer["modules"] == [{"name": "search", "path": "raceline_optimizer/search.py", "lines": 1, "summary": "Search for the fastest line."}]
    assert optimizer["policies"] == ["raceline_optimizer/policy.json"]
    [group, top] = view.detail("tools")["interfaces"]["groups"]
    assert (group["folder"], top["folder"]) == (".", "sim") and group["scripts"][0]["path"] == "tools/top.py"
    assert top["scripts"] == [{"path": "tools/sim/run.sh", "language": "Shell", "summary": "Run one trial.", "executable": True}]
    docker = view.detail("docker")["interfaces"]
    assert docker["dockerfiles"] == [{"path": "docker/Dockerfile.dev", "stages": [{"base": "ubuntu:22.04", "name": "base"}, {"base": "base", "name": "tools"}]}]
    assert [item["path"] for item in docker["scripts"]] == ["docker/start.sh"]
    assert {item["path"] for item in view.detail("docs")["interfaces"]["index"]} == {"docs/mpc.md", "docs/other.md", "sdu_apex_autodrive/README.md"}


def test_detail_is_cached_until_the_index_refreshes_and_unknown_ids_are_rejected(mini):
    view = ComponentView(mini, lambda: [])
    first = view.detail("mpc")
    assert view.detail("mpc") is first
    mini.refresh()
    assert view.detail("mpc") is not first
    with pytest.raises(ApiError) as error:
        view.detail("nope")
    assert error.value.status == 404


def test_studio_lists_its_own_routes():
    router = Router()
    register_all(router)
    detail = ComponentView(repo.Repository(REPO), lambda: router.routes).detail("studio")
    routes = {(item["method"], item["path"]) for item in detail["interfaces"]["routes"]}
    assert ("GET", "/api/repo/component/<id>") in routes and ("GET", "/api/params/<profile>") in routes


def test_every_registered_component_describes_itself_within_budget():
    repository = repo.Repository(REPO)
    view = ComponentView(repository, lambda: [])
    for record in repository.index()[0]:
        detail = view.detail(record["id"])
        assert detail["id"] == record["id"] and isinstance(detail["interfaces"], dict)
        json.dumps(detail, allow_nan=False)
        assert all(not os.path.isabs(item["path"]) for item in detail["top_files"])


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
    assert listing["root"] == str(mini.root) and {item["id"] for item in listing["components"]} >= {"mpc", "msgs"}
