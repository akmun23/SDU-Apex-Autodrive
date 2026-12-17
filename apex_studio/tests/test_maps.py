from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image
import pytest

from apex_studio.maps import MapCatalog
from apex_studio.paths import ApiError, init_workspace


def test_themed_map_uses_thresholds_negate_and_cache_key(tmp_path):
    repo, workspace = tmp_path / "repo", tmp_path / "workspace"
    init_workspace(workspace)
    pgm = workspace / "maps/lot.pgm"
    metadata = pgm.with_suffix(".yaml")
    pgm.write_bytes(b"P5\n3 1\n255\n" + bytes([0, 120, 255]))
    config = "image: lot.pgm\nresolution: 0.1\norigin: [-2, 1, 0.5]\noccupied_thresh: 0.7\nfree_thresh: 0.2\n"
    metadata.write_text(config + "negate: 1\n")
    catalog = MapCatalog(repo, workspace)
    [item] = catalog.maps()
    assert (item["id"], item["source"], item["origin"], item["width_px"]) == ("workspace-lot", "workspace", [-2, 1, .5], 3)
    assert item["size_m"] == pytest.approx([0.3, 0.1])
    dark = Image.open(BytesIO(catalog.image(item["id"], "dark")))
    light = Image.open(BytesIO(catalog.image(item["id"], "light")))
    assert [dark.getpixel((x, 0)) for x in range(3)] == [(26, 34, 45), (16, 21, 28), (139, 152, 171)]
    assert light.getpixel((0, 0)) == (238, 242, 247)
    metadata.write_text(config + "negate: 0\n")
    dark = Image.open(BytesIO(catalog.image(item["id"], "dark")))
    assert dark.getpixel((0, 0)) == (139, 152, 171)
    with pytest.raises(ApiError, match="Choose dark or light"):
        catalog.image(item["id"], "sepia")


def test_raceline_closed_distance_timing_and_bounded_detail(tmp_path):
    workspace = tmp_path / "workspace"
    init_workspace(workspace)
    line = workspace / "racelines/accepted/loop.csv"
    header = "# comment\n# s_m,x_m,y_m,body_forward_speed_mps,psi_rad,kappa_radpm,acceleration_mps2\n"
    line.write_text(header + "0,0,0,2,0,-0.1,1\n3,3,0,3,0,0.2,0\n7,3,4,5,0,-0.5,-1\n")
    catalog = MapCatalog(tmp_path / "repo", workspace)
    [item] = catalog.racelines()
    assert item["points"] == 3
    assert item["length_m"] == 12
    assert item["lap_time_s"] == pytest.approx(3 / 2 + 4 / 3 + 5 / 5)
    assert item["max_abs_curvature"] == 0.5
    assert catalog.raceline(item["id"])["ax"] == [1, 0, -1]
    line.write_text(header + "".join(f"{i},{i},0,2,0,0,0\n" for i in range(2003)))
    detail = catalog.raceline(item["id"])
    assert detail["points"] == 2003 and len(detail["s"]) == 2000
    assert detail["s"][0] == 0 and detail["s"][-1] == 2002


def test_map_and_line_catalog_reject_symlink_escapes(tmp_path):
    workspace = tmp_path / "workspace"
    init_workspace(workspace)
    external = tmp_path / "leaf.csv"
    external.write_text("s_m,x_m,y_m\n0,0,0\n1,0,1\n")
    (workspace / "racelines/candidates/escape.csv").symlink_to(external)
    (workspace / "maps/escape.yaml").symlink_to(external)
    catalog = MapCatalog(tmp_path / "repo", workspace)
    assert not catalog.racelines() and not catalog.maps()


def test_repository_maps_carry_readable_names():
    catalog = MapCatalog(Path(__file__).resolve().parents[2], Path("/nonexistent-workspace"))
    names = {item["id"]: item["name"] for item in catalog.maps() if item["source"] == "repo"}
    assert names == {"competition": "Competition", "icra": "ICRA 2026", "practice": "Practice"}
