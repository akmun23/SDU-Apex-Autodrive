from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import yaml

from apex_studio.api import register_all
from apex_studio.paths import REPO, ApiError, init_workspace
from apex_studio.params import Params, comments, list_overlays, split_unit, tuned_groups, tuner_constants
from apex_studio.server import Router
from apex_studio.tests.test_server import local_request


@pytest.fixture
def params(tmp_path):
    init_workspace(tmp_path)
    return Params(REPO, tmp_path)


def rejected(call, code):
    with pytest.raises(ApiError) as error:
        call()
    assert error.value.code == code
    return error.value


def test_every_repository_profile_parses_with_nodes_groups_and_types(params):
    listed = params.profiles()
    assert {item["component"] for item in listed} == {"mpc", "localization", "bridge"}
    assert {"mpc_practice", "mpc_competition", "amcl_iros", "ekf"} <= {item["id"] for item in listed}
    for item in listed:
        profile = params.profile(item["id"])
        assert profile["node_names"] and profile["count"] == item["count"] == len(profile["parameters"]) > 0
        assert profile["path"].endswith(".yaml") and not profile["path"].startswith("/")
        assert {record["group"] for record in profile["parameters"]} == set(profile["groups"])
        assert all(record["type"] in {"bool", "int", "float", "string", "list", "map"} for record in profile["parameters"])
    json.dumps(params.profile("gpu_amcl_cpp_params"), allow_nan=False)


def test_tuner_groups_supply_labels_without_importing_tkinter(params):
    groups = dict(tuned_groups(REPO))
    labels = {key: label for pairs in groups.values() for key, label in pairs}
    practice = {record["key"]: record for record in params.profile("mpc_practice")["parameters"]}
    for key, label in labels.items():
        if key in practice:
            assert practice[key]["label"] == label
            assert practice[key]["group"] in groups
    assert params.profile("mpc_practice")["groups"][: len(groups)] == list(groups)
    assert practice["weight_e_y"]["overlayable"] and practice["weight_e_y"]["tuned"] and not practice["jacobian_threads"]["tuned"]
    assert not practice["odom_topic"]["overlayable"]
    assert not any(record["overlayable"] for record in params.profile("ekf")["parameters"])


def test_optional_tuner_parameters_the_file_leaves_unset_appear_at_their_default(params):
    defaults = tuner_constants(REPO)["OPTIONAL_DEFAULTS"]
    for ident in ("mpc_practice", "mpc_competition"):
        records = {record["key"]: record for record in params.profile(ident)["parameters"]}
        for key, value in defaults.items():
            assert records[key]["overlayable"] and records[key]["tuned"]
            assert records[key]["default"] == (key not in params._read(ident)["sections"]["/**"])
            assert records[key]["value"] == value or not records[key]["default"]
    assert not any(record["default"] for record in params.profile("ekf")["parameters"])


def test_comments_above_a_key_become_its_description():
    text = "# header\n/**:\n  ros__parameters:\n    # First line\n    # second line.\n    gain: 1.0\n\n    # detached\n\n    other: 2\n    plain: 3\n"
    assert comments(text) == {("/**", "gain"): "First line second line."}
    described = [r for r in Params(REPO, REPO).profile("mpc_practice")["parameters"] if r["description"]]
    assert described and all(not r["description"].startswith("#") for r in described)


def test_unit_suffixes_follow_the_naming_convention():
    assert split_unit("max_speed_mps") == ("max_speed", "m/s")
    assert split_unit("cycle_budget_ms") == ("cycle_budget", "ms")
    assert split_unit("process_noise_xy_m2_per_s") == ("process_noise_xy_m2_per_s", None)
    assert split_unit("weight_u") == ("weight_u", None)


def test_practice_and_competition_differ_and_diff_is_symmetric(params):
    result = params.diff("mpc_practice", "mpc_competition")
    assert result["rows"] and result["same"] > 0
    row = next(row for row in result["rows"] if row["key"] == "weight_u")
    assert row["status"] == "changed" and row["a"] != row["b"]
    reverse = params.diff("mpc_competition", "mpc_practice")
    assert len(reverse["rows"]) == len(result["rows"])
    assert {r["key"] for r in reverse["rows"] if r["status"] == "only_a"} == {r["key"] for r in result["rows"] if r["status"] == "only_b"}
    assert params.diff("mpc_practice", "mpc_practice")["rows"] == []
    rejected(lambda: params.diff("mpc_practice", "nope"), "unknown_profile")


def test_overlay_round_trip_is_accepted_by_the_launch_validator(params, tmp_path):
    saved = params.save_overlay({"name": "stiff", "base": "mpc_practice", "values": {"weight_e_y": 5000, "sqp_iterations": 12}})
    assert saved["overlay"]["id"] == "stiff" and saved["overlay"]["path"] == "overlays/stiff.yaml"
    text = (tmp_path / "overlays/stiff.yaml").read_text()
    assert yaml.safe_load(text) == {"/**": {"ros__parameters": {"weight_e_y": 5000.0, "sqp_iterations": 12}}}
    assert "weight_e_y: 5000.0" in text and "sqp_iterations: 12\n" in text and not list((tmp_path / "overlays").glob(".*"))
    [listed] = params.overlays()
    assert listed["values"] == {"weight_e_y": 5000.0, "sqp_iterations": 12} and listed["keys"] == ["sqp_iterations", "weight_e_y"]
    assert [item.id for item in list_overlays(tmp_path)] == ["stiff"]


def test_overlay_is_not_overwritten_without_replace(params):
    body = {"name": "tuned", "base": "mpc_competition", "values": {"weight_u": 100}}
    params.save_overlay(body)
    assert rejected(lambda: params.save_overlay({**body, "values": {"weight_u": 120}}), "overlay_exists").status == 409
    assert params.overlays()[0]["values"] == {"weight_u": 100.0}
    params.save_overlay({**body, "values": {"weight_u": 120}, "replace": True})
    assert params.overlays()[0]["values"] == {"weight_u": 120.0}


@pytest.mark.parametrize("body, code", [
    ({"base": "mpc_practice", "values": {"weight_u": 1}}, "invalid_name"),
    ({"name": "", "base": "mpc_practice", "values": {"weight_u": 1}}, "invalid_name"),
    ({"name": "../escape", "base": "mpc_practice", "values": {"weight_u": 1}}, "invalid_name"),
    ({"name": "a b", "base": "mpc_practice", "values": {"weight_u": 1}}, "invalid_name"),
    ({"name": "x" * 49, "base": "mpc_practice", "values": {"weight_u": 1}}, "invalid_name"),
    ({"name": "ok", "base": "ekf", "values": {"process_noise_scale": 1}}, "unknown_profile"),
    ({"name": "ok", "base": "missing", "values": {"weight_u": 1}}, "unknown_profile"),
    ({"name": "ok", "base": None, "values": {"weight_u": 1}}, "unknown_profile"),
    ({"name": "ok", "base": "mpc_practice", "values": {}}, "invalid_values"),
    ({"name": "ok", "base": "mpc_practice", "values": [1]}, "invalid_values"),
    ({"name": "ok", "base": "mpc_practice", "values": {"not_a_parameter": 1}}, "unknown_parameter"),
    ({"name": "ok", "base": "mpc_practice", "values": {"odom_topic": 1}}, "unknown_parameter"),
    ({"name": "ok", "base": "mpc_practice", "values": {"enabled": 1}}, "unknown_parameter"),
    ({"name": "ok", "base": "mpc_practice", "values": {"weight_u": float("nan")}}, "invalid_value"),
    ({"name": "ok", "base": "mpc_practice", "values": {"weight_u": math.inf}}, "invalid_value"),
    ({"name": "ok", "base": "mpc_practice", "values": {"weight_u": True}}, "invalid_value"),
    ({"name": "ok", "base": "mpc_practice", "values": {"weight_u": "12"}}, "invalid_value"),
    ({"name": "ok", "base": "mpc_practice", "values": {"sqp_iterations": 12.5}}, "invalid_value"),
    ({"name": "ok", "base": "mpc_practice", "values": {"weight_u": 1}, "replace": "yes"}, "invalid_replace"),
    ({"name": "ok", "base": "mpc_practice", "values": {"weight_u": 1}, "path": "/etc"}, "unknown_field"),
])
def test_overlay_rejection_matrix_writes_nothing(params, tmp_path, body, code):
    rejected(lambda: params.save_overlay(body), code)
    assert list((tmp_path / "overlays").iterdir()) == []


def test_delete_removes_only_named_overlays_inside_the_workspace(params, tmp_path):
    params.save_overlay({"name": "gone", "base": "mpc_practice", "values": {"weight_u": 1}})
    (tmp_path / "keep.yaml").write_text("x: 1\n")
    assert params.delete_overlay("gone") == {"deleted": "gone"}
    assert params.overlays() == []
    for name in ("gone", "../keep", "keep.yaml", "", "a/b"):
        rejected(lambda: params.delete_overlay(name), "unknown_overlay")
    assert (tmp_path / "keep.yaml").exists()


def test_listing_skips_what_the_launcher_would_reject(params, tmp_path):
    overlays = tmp_path / "overlays"
    (overlays / "wrong_node.yaml").write_text("/other:\n  ros__parameters:\n    a: 1\n")
    (overlays / "empty.yaml").write_text("/**:\n  ros__parameters: {}\n")
    (overlays / "bad name.yaml").write_text("/**:\n  ros__parameters:\n    a: 1\n")
    (overlays / "link.yaml").symlink_to(tmp_path / "outside.yaml")
    (overlays / "free.yaml").write_text("/**:\n  ros__parameters:\n    anything: 2\n")
    assert [item.id for item in list_overlays(tmp_path)] == ["free"]


def call(app, method, path, body=None):
    raw = json.dumps(body or {}).encode()
    headers = {"Origin": "http://127.0.0.1:8700", "Content-Type": "application/json", "X-Apex-Token": app.token,
               "Content-Length": str(len(raw))}
    status, _, payload = local_request(app, method, path, headers if method != "GET" else None, raw if method != "GET" else b"")
    return status, json.loads(payload)


def test_http_contract(params, tmp_path):
    router = Router()
    register_all(router)
    app = SimpleNamespace(params=params, router=router, server_port=8700, token="fixture", web=tmp_path, workspace=tmp_path)
    status, body = call(app, "GET", "/api/params")
    assert status == 200 and {item["id"] for item in body["profiles"]} >= {"mpc_practice", "ekf"}
    assert call(app, "GET", "/api/params/mpc_practice")[1]["groups"]
    assert call(app, "GET", "/api/params/missing")[0] == 404
    status, body = call(app, "GET", "/api/params/diff?a=mpc_practice&b=mpc_competition")
    assert status == 200 and body["rows"]
    status, body = call(app, "POST", "/api/params/overlay", {"name": "web", "base": "mpc_practice", "values": {"weight_u": 70}})
    assert status == 200 and body["overlay"]["values"] == {"weight_u": 70.0}
    assert call(app, "GET", "/api/params/overlays")[1]["overlays"][0]["id"] == "web"
    assert call(app, "POST", "/api/params/overlay", {"name": "web", "base": "mpc_practice", "values": {"weight_u": 1}})[0] == 409
    assert call(app, "DELETE", "/api/params/overlay/web") == (200, {"deleted": "web"})
    assert call(app, "DELETE", "/api/params/overlay/web")[0] == 404
