from __future__ import annotations

import base64
from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from apex_studio.api import register_all
from apex_studio.maps import IMPORT_BODY_LIMIT, MapCatalog
from apex_studio.paths import REPO, ApiError, init_workspace
from apex_studio.server import Router
from apex_studio.tests.test_raceline_analysis import HEADER, stadium
from apex_studio.tests.test_server import local_request
from raceline_optimizer.ros_map_io import decode_pgm, read_ros_yaml

YAML = "image: anything.png\nresolution: 0.1\norigin: [-3.0, -3.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n"


def encode(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def corridor_pixels() -> np.ndarray:
    """An 80 × 60 cell map at 0.1 m whose free band x ∈ [-2.5, 4.5] m, y ∈ [-1.5, 1.5] m is the only drivable space."""
    pixels = np.zeros((60, 80), dtype=np.uint8)
    pixels[15:45, 5:75] = 254
    return pixels


def png(pixels: np.ndarray, mode: str = "L") -> bytes:
    stream = BytesIO()
    Image.fromarray(pixels).convert(mode).save(stream, format="PNG")
    return stream.getvalue()


def pgm(pixels: np.ndarray) -> bytes:
    return b"P5\n%d %d\n255\n" % pixels.shape[::-1] + pixels.tobytes()


def rejected(call, code, status=400):
    with pytest.raises(ApiError) as error:
        call()
    assert (error.value.code, error.value.status) == (code, status)


@pytest.fixture
def workspace(tmp_path):
    init_workspace(tmp_path / "workspace")
    return tmp_path / "workspace"


@pytest.fixture
def catalog(workspace, tmp_path):
    return MapCatalog(tmp_path / "repo", workspace)


def map_body(name="lot", image=None, text=YAML):
    return {"name": name, "image": encode(image if image is not None else png(corridor_pixels())), "yaml": text}


def test_png_import_stores_a_canonical_pgm_and_yaml_the_optimizer_reads(catalog, workspace):
    record = catalog.import_map(map_body())["map"]
    assert (record["id"], record["source"], record["width_px"], record["height_px"]) == ("workspace-lot", "workspace", 80, 60)
    assert record["size_m"] == pytest.approx([8.0, 6.0])
    stored = (workspace / "maps/lot.pgm").read_bytes()
    assert stored.startswith(b"P5\n80 60\n255\n") and np.array_equal(decode_pgm(stored)[0], corridor_pixels())
    config = read_ros_yaml((workspace / "maps/lot.yaml").read_bytes(), require_mode=True)
    assert config["image"] == "lot.pgm" and config["origin"] == [-3.0, -3.0, 0.0] and config["mode"] == "trinary"
    item, image, metadata = catalog.optimizer_input("workspace-lot")
    assert item == record and image == stored and read_ros_yaml(metadata) == config
    assert not list((workspace / "maps").glob(".*"))


def test_pgm_import_and_color_png_become_eight_bit_gray(catalog):
    catalog.import_map(map_body("plain", pgm(corridor_pixels())))
    color = np.dstack([corridor_pixels()] * 3)
    catalog.import_map(map_body("tinted", png(color, "RGB")))
    assert [item["id"] for item in catalog.maps()] == ["workspace-plain", "workspace-tinted"]


@pytest.mark.parametrize("edit, fragment", [
    (lambda text: text.replace("resolution: 0.1\n", ""), "missing resolution"),
    (lambda text: text + "mystery: 1\n", "unexpected mystery"),
    (lambda text: text.replace("0.65", "0.2"), "free_thresh"),
    (lambda text: text.replace("resolution: 0.1", "resolution: -1"), "resolution above 0"),
    (lambda text: text + "mode: scale\n", "mode trinary"),
    (lambda text: text.replace("origin: [-3.0, -3.0, 0.0]", "origin: [0, 0]"), "origin"),
    (lambda text: text.replace("negate: 0", "negate: 2"), "negate 0 or 1"),
    (lambda text: "- a\n- b\n", "metadata"),
    (lambda text: "key: [unclosed", "could not be read"),
])
def test_metadata_is_checked_with_the_optimizers_own_reader(catalog, workspace, edit, fragment):
    with pytest.raises(ApiError) as error:
        catalog.import_map(map_body(text=edit(YAML)))
    assert error.value.status == 400 and fragment in error.value.message
    assert not list((workspace / "maps").iterdir())


def test_image_failures_name_the_problem_and_leave_no_files(catalog, workspace):
    for raw, fragment in [(b"not an image", "neither a PNG"), (b"", "Add the image"),
                          (png(np.zeros((1100, 1000), np.uint8)), "in total"),
                          (png(np.zeros((8, 8), np.uint16), "I;16"), "eight-bit")]:
        body = map_body(image=raw) if raw else {**map_body(), "image": ""}
        with pytest.raises(ApiError) as error:
            catalog.import_map(body)
        assert error.value.status == 400 and fragment in error.value.message
    jpeg = BytesIO()
    Image.fromarray(corridor_pixels()).save(jpeg, format="JPEG")
    rejected(lambda: catalog.import_map(map_body(image=jpeg.getvalue())), "invalid_map_image")
    rejected(lambda: catalog.import_map(map_body(image=b"P5\n4 4\n65535\n" + bytes(32))), "invalid_map_image")
    rejected(lambda: catalog.import_map({**map_body(), "image": "!!"}), "invalid_upload")
    assert not list((workspace / "maps").iterdir())


@pytest.mark.parametrize("name", ["", "a b", "../up", ".hidden", "x" * 49, "ü", None, 4])
def test_names_stay_inside_the_maps_folder(catalog, workspace, name):
    rejected(lambda: catalog.import_map({**map_body(), "name": name}), "invalid_name")
    rejected(lambda: catalog.import_raceline({"name": name, "kind": "candidates", "csv": "x"}), "invalid_name")
    assert not list((workspace / "maps").iterdir())


def test_unknown_fields_and_existing_names_are_refused_without_overwriting(catalog, workspace):
    rejected(lambda: catalog.import_map({**map_body(), "extra": 1}), "unknown_field")
    catalog.import_map(map_body())
    before = {path.name: path.read_bytes() for path in (workspace / "maps").iterdir()}
    rejected(lambda: catalog.import_map(map_body(image=pgm(np.full((6, 6), 254, np.uint8)))), "map_exists", 409)
    assert {path.name: path.read_bytes() for path in (workspace / "maps").iterdir()} == before
    (workspace / "maps/lonely.pgm").write_bytes(b"x")
    rejected(lambda: catalog.import_map(map_body("lonely")), "map_exists", 409)
    assert (workspace / "maps/lonely.pgm").read_bytes() == b"x" and not (workspace / "maps/lonely.yaml").exists()


def test_a_failed_write_removes_everything_it_staged(catalog, workspace, monkeypatch):
    monkeypatch.setattr("apex_studio.maps.os.replace", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        catalog.import_map(map_body())
    assert not list((workspace / "maps").iterdir())


def test_delete_removes_only_workspace_maps_and_keeps_a_shared_image(catalog, workspace):
    catalog.import_map(map_body())
    (workspace / "maps/twin.yaml").write_text((workspace / "maps/lot.yaml").read_text())
    assert {item["id"] for item in catalog.maps()} == {"workspace-lot", "workspace-twin"}
    assert catalog.delete_map("workspace-twin") == {"deleted": "workspace-twin"}
    assert (workspace / "maps/lot.pgm").exists() and not (workspace / "maps/twin.yaml").exists()
    catalog.delete_map("workspace-lot")
    assert not list((workspace / "maps").iterdir()) and catalog.maps() == []
    rejected(lambda: catalog.delete_map("workspace-lot"), "unknown_map", 404)
    repo = MapCatalog(REPO, workspace)
    rejected(lambda: repo.delete_map("practice"), "read_only_map", 403)
    assert (REPO / "f1tenth_planning/maps/practice.yaml").exists()


def line_csv(shift=0.0):
    table = stadium(radius=0.5, straight=4.0, step=0.1)
    table[:, 1] += shift - 2.0
    return "\n".join([HEADER, *(",".join(f"{value:.6f}" for value in row) for row in table)]) + "\n"


def test_imported_raceline_is_listed_with_stats_and_attached_to_the_map_it_fits(catalog, workspace):
    first = catalog.import_map(map_body("band"))["map"]
    wide = pgm(np.full((40, 40), 254, np.uint8))
    catalog.import_map(map_body("field", wide, YAML.replace("[-3.0, -3.0, 0.0]", "[20.0, 20.0, 0.0]")))
    record = catalog.import_raceline({"name": "fits", "kind": "candidates", "csv": line_csv()})["raceline"]
    assert (record["source"], record["group"], record["path"]) == ("workspace", "candidates", "racelines/candidates/fits.csv")
    assert record["points"] > 50 and record["length_m"] > 10 and record["map_id"] == first["id"]
    assert catalog.raceline(record["id"])["map_id"] == first["id"]
    assert [m["raceline_ids"] for m in catalog.maps()] == [[record["id"]], []]
    outside = catalog.import_raceline({"name": "far", "kind": "accepted", "csv": line_csv(shift=100)})["raceline"]
    assert "map_id" not in outside
    assert (workspace / "racelines/accepted/far.csv").read_text() == line_csv(shift=100)


def test_raceline_failures_and_removal(catalog, workspace):
    for body, code in [({"kind": "other", "csv": line_csv()}, "invalid_kind"), ({"kind": "accepted", "csv": ""}, "invalid_upload"),
                       ({"kind": "accepted", "csv": "a,b\n1,2\n"}, "invalid_raceline"),
                       ({"kind": "accepted", "csv": line_csv(), "extra": 1}, "unknown_field")]:
        rejected(lambda: catalog.import_raceline({"name": "bad", **body}), code)
    rejected(lambda: catalog.import_raceline({"name": "huge", "kind": "accepted", "csv": "#" * (5 << 20)}), "invalid_upload")
    assert not list((workspace / "racelines").glob("*/*.csv"))
    ident = catalog.import_raceline({"name": "keep", "kind": "accepted", "csv": line_csv()})["raceline"]["id"]
    rejected(lambda: catalog.import_raceline({"name": "keep", "kind": "accepted", "csv": line_csv()}), "raceline_exists", 409)
    assert catalog.delete_raceline(ident) == {"deleted": ident}
    assert not (workspace / "racelines/accepted/keep.csv").exists()
    rejected(lambda: catalog.delete_raceline(ident), "raceline_not_found", 404)
    rejected(lambda: MapCatalog(REPO, workspace).delete_raceline("practice"), "read_only_raceline", 403)


def test_http_import_accepts_uploads_beyond_the_default_limit_and_checks_the_token(tmp_path):
    init_workspace(tmp_path)
    router = Router()
    register_all(router)
    app = SimpleNamespace(maps=MapCatalog(tmp_path / "repo", tmp_path), router=router, server_port=8700, token="fixture", web=tmp_path)

    def post(path, payload, **headers):
        body = json.dumps(payload).encode()
        fields = {"Origin": "http://127.0.0.1:8700", "Content-Type": "application/json", "X-Apex-Token": "fixture",
                  "Content-Length": str(len(body)), **headers}
        status, _, data = local_request(app, "POST", path, fields, body)
        return status, json.loads(data)

    pixels = np.random.default_rng(1).integers(0, 256, (1000, 1000), dtype=np.uint8)
    large = map_body("noise", png(pixels))
    assert len(json.dumps(large)) > 1 << 20 and len(json.dumps(large)) < IMPORT_BODY_LIMIT
    status, body = post("/api/maps/import", large)
    assert status == 200 and body["map"]["id"] == "workspace-noise"
    assert post("/api/maps/import", map_body("again"), **{"X-Apex-Token": "wrong"})[0] == 403
    assert post("/api/maps/import", map_body("again"), Origin="http://evil.test")[0] == 403
    status, body = post("/api/maps/import", {"name": "pad", "image": "A" * IMPORT_BODY_LIMIT, "yaml": ""})
    assert (status, body["error"]["code"]) == (413, "body_too_large")
    status, body = post("/api/racelines/import", {"name": "pad", "kind": "accepted", "csv": "x" * (1 << 21)})
    assert (status, body["error"]["code"]) == (400, "invalid_raceline")
    assert post("/api/racelines/import", {"name": "ok", "kind": "accepted", "csv": line_csv()})[0] == 200
    status, body = post("/api/jobs", {"pad": "x" * (1 << 20)})
    assert (status, body["error"]["code"]) == (413, "body_too_large")
    ident = post("/api/racelines/import", {"name": "gone", "kind": "candidates", "csv": line_csv()})[1]["raceline"]["id"]
    for path in (f"/api/racelines/{ident}", "/api/maps/workspace-noise"):
        status, _, data = local_request(app, "DELETE", path, {"Origin": "http://127.0.0.1:8700", "Content-Type": "application/json",
                                                             "X-Apex-Token": "fixture", "Content-Length": "2"}, b"{}")
        assert status == 200 and "deleted" in json.loads(data)


def test_a_line_that_fits_two_maps_goes_to_the_first(catalog):
    for name in ("alpha", "beta"):
        catalog.import_map(map_body(name))
    record = catalog.import_raceline({"name": "both", "kind": "candidates", "csv": line_csv()})["raceline"]
    assert record["map_id"] == "workspace-alpha"
