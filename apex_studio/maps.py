"""Bounded map and raceline catalog for repository and workspace assets."""

from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
from io import BytesIO, StringIO
from itertools import islice
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image

from raceline_optimizer.ros_map_io import MAX_PGM, MAX_YAML, decode_pgm, read_ros_yaml

from .paths import ApiError, IMAGE_LIMIT, display_path, open_file, read_bounded, safe_join
from .raceline_analysis import analyze, compare
from .telemetry import columns, number

TRACKS = ("practice", "competition")
MAX_CSV = 16 << 20
MAX_POINTS = 100_000
PALETTES = {"dark": ("#1a222d", "#10151c", "#8b98ab"),
            "light": ("#eef2f7", "#dde3ec", "#475569")}
TRACK_ROOT = Path("f1tenth_planning/trajectories")
MAP_ROOT = Path("f1tenth_planning/maps")
FIELDS = {"s": ("s_m",), "x": ("x_m",), "y": ("y_m",),
          "v": ("body_forward_speed_mps", "vx_mps"), "psi": ("psi_rad",),
          "kappa": ("kappa_radpm",), "ax": ("acceleration_mps2", "ax_mps2")}


def _id(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-")
    if clean != name or len(clean) > 64:
        return f"{clean[:52]}-{hashlib.sha256(name.encode()).hexdigest()[:10]}"
    return clean


def raceline_id(source: str, rel: str) -> str:
    return _id(f"{source}-{rel.removesuffix('.csv').replace('/', '-')}")


def _signature(root: Path, rel: str) -> tuple[int, int]:
    with open_file(root, rel) as (_, info):
        return info.st_mtime_ns, info.st_size


@lru_cache(maxsize=32)
def _config(root: Path, rel: str, stamp: tuple[int, int]) -> dict:
    return read_ros_yaml(read_bounded(root, rel, MAX_YAML))


@lru_cache(maxsize=16)
def _pixels(root: Path, rel: str, stamp: tuple[int, int]) -> np.ndarray:
    return decode_pgm(read_bounded(root, rel, MAX_PGM))[0]


@lru_cache(maxsize=24)
def _png(root: Path, rel: str, stamp: tuple[int, int], cfg: tuple, theme: str) -> bytes:
    return map_image_png(_pixels(root, rel, stamp), cfg, theme)


def map_image_png(pixels: np.ndarray, cfg: tuple, theme: str) -> bytes:
    negate, occupied, free = cfg
    gray = pixels.astype(np.float32) / 255
    probability = gray if negate else 1 - gray
    indices = np.where(probability > occupied, 2, np.where(probability < free, 0, 1))
    palette = np.array([list(bytes.fromhex(color[1:])) for color in PALETTES[theme]], dtype=np.uint8)
    stream = BytesIO()
    Image.fromarray(palette[indices]).save(stream, format="PNG")
    return stream.getvalue()


@lru_cache(maxsize=48)
def _line(root: Path, rel: str, stamp: tuple[int, int]) -> tuple[dict, dict[str, np.ndarray]]:
    raw = read_bounded(root, rel, MAX_CSV)
    text = StringIO(raw.decode("utf-8-sig"))
    header = None
    for line in text:
        if not line.strip():
            continue
        possible = next(csv.reader([line.lstrip().removeprefix("#").strip()]))
        if {"s_m", "x_m", "y_m"}.issubset(possible):
            header = possible
            break
        if not line.lstrip().startswith("#"):
            break
    if header is None:
        raise ValueError("Raceline requires s_m, x_m and y_m columns.")
    reader = csv.reader(line for line in text if line.strip() and not line.lstrip().startswith("#"))
    data = {field: [] for field in FIELDS}
    indices = {field: next((header.index(name) for name in candidates if name in header), None)
               for field, candidates in FIELDS.items()}
    for row in islice(reader, MAX_POINTS + 1):
        for field, index in indices.items():
            value = number(row[index]) if index is not None and index < len(row) else None
            data[field].append(value)
    size = len(data["s"])
    if size < 2 or size > MAX_POINTS or any(None in data[key] for key in ("s", "x", "y")):
        raise ValueError("Raceline needs 2–100,000 finite geometry points.")
    arrays = {key: np.asarray(values, dtype=float) for key, values in data.items()
              if key != "ax" or indices[key] is not None}
    s, x, y, speed, curvature = (arrays[key] for key in ("s", "x", "y", "v", "kappa"))
    closing = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
    ds = np.r_[np.diff(s), closing]
    if np.any(ds < 0) or not np.isfinite(ds).all() or not np.isfinite(ds.sum()):
        raise ValueError("Raceline progress must increase along the route.")
    body_speed = speed if "body_forward_speed_mps" in header else None
    valid_time = body_speed is not None and np.isfinite(body_speed).all() and (body_speed > 0).all()
    finite_speed = speed[np.isfinite(speed)]
    finite_kappa = np.abs(curvature[np.isfinite(curvature)])
    stats = dict(points=size, length_m=float(ds.sum()),
                 lap_time_s=number(np.sum(ds / body_speed)) if valid_time else None,
                 v_min=number(finite_speed.min()) if len(finite_speed) else None,
                 v_mean=number(finite_speed.mean()) if len(finite_speed) else None,
                 v_max=number(finite_speed.max()) if len(finite_speed) else None,
                 max_abs_curvature=number(finite_kappa.max()) if len(finite_kappa) else None,
                 sha256=hashlib.sha256(raw).hexdigest())
    return stats, arrays


def raceline_geometry(root: Path, rel: str) -> tuple[dict, dict[str, list]]:
    stats, data = _line(root, rel, _signature(root, rel))
    picks = np.linspace(0, stats["points"] - 1, min(2000, stats["points"]), dtype=int)
    return stats, {key: columns(value[picks]) for key, value in data.items()}


class MapCatalog:
    def __init__(self, repo: Path, workspace: Path):
        self.repo, self.workspace = repo, workspace

    def refresh(self) -> None:
        for cache in (_config, _pixels, _png, _line):
            cache.cache_clear()

    def _maps(self):
        for source, root, group in (("repo", self.repo, MAP_ROOT), ("workspace", self.workspace, Path("maps"))):
            for file in sorted(islice((root / group).glob("*.yaml"), 512)):
                try:
                    rel = file.relative_to(root).as_posix()
                    cfg = _config(root, rel, _signature(root, rel))
                    image = (group / cfg["image"]).as_posix()
                    stamp = _signature(root, image)
                    height, width = _pixels(root, image, stamp).shape
                except (ApiError, OSError, ValueError):
                    continue
                res = cfg["resolution"]
                record = dict(id=_id(file.stem if source == "repo" else f"workspace-{file.stem}"),
                              name=file.stem.replace("_", " ").capitalize(), source=source,
                              resolution=res, origin=cfg["origin"], width_px=width,
                              height_px=height, size_m=[res * width, res * height])
                yield record, root, image, stamp, cfg, rel

    def maps(self) -> list[dict]:
        lines = self.racelines()
        return [dict(item, raceline_ids=[r["id"] for r in lines if r.get("map_id") == item["id"]])
                for item, *_ in self._maps()]

    def optimizer_input(self, ident: str) -> tuple[dict, bytes, bytes]:
        for item, root, pgm, _, cfg, yaml in self._maps():
            if item["id"] == ident:
                metadata = read_bounded(root, yaml, MAX_YAML)
                if read_ros_yaml(metadata) != cfg:
                    raise ValueError("Map metadata changed during selection.")
                image = read_bounded(root, pgm, MAX_PGM)
                if decode_pgm(image)[0].shape != (item["height_px"], item["width_px"]):
                    raise ValueError("Map dimensions changed during selection.")
                return item, image, metadata
        raise ApiError(400, "unknown_map", "Choose a listed map.")

    def image(self, ident: str, theme: str) -> bytes:
        if theme not in PALETTES:
            raise ApiError(400, "invalid_theme", "Choose dark or light.")
        for item, root, rel, stamp, cfg, _ in self._maps():
            if item["id"] == ident:
                data = _png(root, rel, stamp, tuple(cfg[k] for k in ("negate", "occupied_thresh", "free_thresh")), theme)
                if len(data) <= IMAGE_LIMIT:
                    return data
        raise ApiError(404, "map_not_found", "Map image is unavailable.")

    def _lines(self):
        repo_lines = (self.repo / TRACK_ROOT).glob("**/*.csv")
        for source, root, files in (
            ("repo", self.repo, repo_lines),
            ("workspace", self.workspace, (f for group in ("accepted", "candidates")
                                          for f in (self.workspace / "racelines" / group).glob("*.csv"))),
        ):
            for file in sorted(islice(files, 512)):
                rel = file.relative_to(root).as_posix()
                group = file.relative_to(root / TRACK_ROOT).parts[0] if source == "repo" else file.parent.name
                ident = (group if source == "repo" and file == root / TRACK_ROOT / group / "raceline.csv"
                         else raceline_id(source, rel))
                map_id = next((track for track in TRACKS if group == track or group.startswith(track + "_")), None)
                try:
                    stats, data = _line(root, rel, _signature(root, rel))
                except (ApiError, OSError, ValueError, csv.Error):
                    continue
                record = dict(stats, id=ident, name=(group if ident == group else file.stem).replace("_", " ").capitalize(),
                              source=source, group=group, path=rel)
                if map_id:
                    record["map_id"] = map_id
                yield record, data

    def racelines(self) -> list[dict]:
        return [record for record, _ in self._lines()]

    def line(self, ident: str) -> tuple[dict, dict[str, np.ndarray]]:
        """A raceline's catalog record and its full-resolution columns."""
        for record, data in self._lines():
            if record["id"] == ident:
                return record, data
        raise ApiError(404, "raceline_not_found", "Raceline does not exist.")

    def raceline(self, ident: str) -> dict[str, Any]:
        record, data = self.line(ident)
        picks = np.linspace(0, record["points"] - 1, min(2000, record["points"]), dtype=int)
        return {**record, **{key: columns(value[picks]) for key, value in data.items()}}

    def analysis(self, ident: str) -> dict[str, Any]:
        return analyze(*self.line(ident))

    def compare(self, first: str, second: str) -> dict[str, Any]:
        return compare(self.line(first), self.line(second))

    def workspace_zones(self) -> dict[str, Any]:
        """Where users drop files; Studio only lists them."""
        zones = [("Maps", "maps", "Map YAML with its image", "*.yaml"), ("Accepted racelines", "racelines/accepted", "Racelines used as references", "*.csv"),
                 ("Candidate racelines", "racelines/candidates", "Racelines to try in the simulator", "*.csv")]
        return {"root": display_path(self.repo, str(self.workspace)),
                "zones": [{"name": name, "path": path, "hint": hint, "count": sum(1 for _ in (self.workspace / path).glob(pattern))}
                          for name, path, hint, pattern in zones]}

    def reference(self, raw: str, track: str | None, sha: str | None,
                  known: list[dict] | None = None) -> tuple[dict, Path | None]:
        candidates = known if known is not None else self.racelines()
        relative = Path(raw)
        roots = {"repo": self.repo, "workspace": self.workspace}
        match = next((item for item in candidates if sha and item["sha256"] == sha), None)
        if not match and raw and not sha:
            match = next((item for item in candidates if raw == item["path"]
                          or relative == roots[item["source"]] / item["path"]), None)
        if not match and not raw and not sha:
            match = next((item for item in candidates if item["id"] == track), None)
        if match:
            path = safe_join(roots[match["source"]], match["path"])
            return dict(path=display_path(self.repo, raw or str(path)), sha256=sha or match["sha256"],
                        lap_time_s=match["lap_time_s"], length_m=match["length_m"], name=match["name"], id=match["id"],
                        map_id=match.get("map_id")), path
        record = dict(path=display_path(self.repo, raw), sha256=sha, lap_time_s=None, name=relative.stem if raw else None)
        if raw and relative.suffix == ".csv":
            for root in roots.values():
                try:
                    rel = relative.relative_to(root).as_posix() if relative.is_absolute() else raw
                    path = safe_join(root, rel)
                    stats, _ = _line(root, rel, _signature(root, rel))
                except (ApiError, OSError, ValueError, csv.Error):
                    continue
                if sha is None or sha == stats["sha256"]:
                    return dict(record, path=display_path(self.repo, str(path)), sha256=stats["sha256"],
                                lap_time_s=stats["lap_time_s"], length_m=stats["length_m"]), path
        return record, None
