from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import yaml

from apex_studio.core.paths import REPO, ApiError, init_workspace
from apex_studio.sim.params import Params, list_overlays
from apex_studio.core.server import register_all, Router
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
    ({"name": "../escape", "base": "mpc_practice", "values": {"weight_u": 1}}, "invalid_name"),
    ({"name": "ok", "base": "missing", "values": {"weight_u": 1}}, "unknown_profile"),
    ({"name": "ok", "base": "mpc_practice", "values": {"not_a_parameter": 1}}, "unknown_parameter"),
    ({"name": "ok", "base": "mpc_practice", "values": {"weight_u": float("nan")}}, "invalid_value"),
])
def test_overlay_rejection_matrix_writes_nothing(params, tmp_path, body, code):
    rejected(lambda: params.save_overlay(body), code)
    assert list((tmp_path / "overlays").iterdir()) == []


def call(app, method, path, body=None):
    raw = json.dumps(body or {}).encode()
    headers = {"Origin": "http://127.0.0.1:8700", "Content-Type": "application/json", "X-Apex-Token": app.token,
               "Content-Length": str(len(raw))}
    status, _, payload = local_request(app, method, path, headers if method != "GET" else None, raw if method != "GET" else b"")
    return status, json.loads(payload)


def test_http_contract(params, tmp_path, monkeypatch):
    router = Router()
    register_all(router)
    app = SimpleNamespace(params=params, router=router, server_port=8700, token="fixture", web=tmp_path, workspace=tmp_path)
    with monkeypatch.context() as patch:
        def no_details(_):
            pytest.fail("The profile index should not parse parameter comments.")

        patch.setattr("apex_studio.sim.params.comments", no_details)
        status, body = call(app, "GET", "/api/params")
    assert status == 200 and {item["id"] for item in body["profiles"]} >= {"mpc_practice", "sensor_odometry", "gpu_amcl_cpp_params"}
    for record in body["profiles"]:
        status, detail = call(app, "GET", f"/api/params/{record['id']}")
        assert status == 200 and detail.pop("groups")
        assert len(detail.pop("parameters")) == record["count"]
        assert detail == record
    assert call(app, "GET", "/api/params/missing")[0] == 404
    status, body = call(app, "GET", "/api/params/diff?a=mpc_practice&b=mpc_competition")
    assert status == 200 and body["rows"]
    status, body = call(app, "POST", "/api/params/overlay", {"name": "web", "base": "mpc_practice", "values": {"weight_u": 70}})
    assert status == 200 and body["overlay"]["values"] == {"weight_u": 70.0}
    assert call(app, "GET", "/api/params/overlays")[1]["overlays"][0]["id"] == "web"
    assert call(app, "POST", "/api/params/overlay", {"name": "web", "base": "mpc_practice", "values": {"weight_u": 1}})[0] == 409
    assert call(app, "DELETE", "/api/params/overlay/web") == (200, {"deleted": "web"})
    assert call(app, "DELETE", "/api/params/overlay/web")[0] == 404
