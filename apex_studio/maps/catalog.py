"""Bounded map and raceline catalog for repository and workspace assets."""

from __future__ import annotations

import base64
import csv
from functools import lru_cache
import hashlib
from io import BytesIO, StringIO
from itertools import islice
import os
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
import yaml

from raceline_optimizer.track.ros_map_io import MAX_PGM, MAX_PIXELS, MAX_YAML, decode_pgm, read_ros_yaml
from raceline_optimizer.track.direction import OFFICIAL_DIRECTIONS, canonical_raster, map_identity

from apex_studio.core.paths import (
    ApiError, FileChangedError, FileVersion, IMAGE_LIMIT, display_path, file_version, open_file, read_bounded, safe_join,
)
from apex_studio.core.server import Request, Response, Router, StudioServer
from apex_studio.maps.raceline_analysis import COMPARISON_GATES, analyze, compare
from apex_studio.core.telemetry import columns, number

TRACKS = ("practice", "competition", "icra")
MAP_NAMES = {"icra": "ICRA 2026"}  # repository maps whose capitals capitalize() would lose
MAX_CSV = 16 << 20
MAX_POINTS = 100_000
PALETTES = {"dark": ("#1a222d", "#10151c", "#8b98ab"),
            "light": ("#eef2f7", "#dde3ec", "#475569")}
TRACK_ROOT = Path("f1tenth_planning/trajectories")
MAP_ROOT = Path("f1tenth_planning/maps")
IMPORT_LIMIT = 4 << 20
IMPORT_BODY_LIMIT = IMPORT_LIMIT * 4 // 3 + (64 << 10)
IMPORT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}")
MAP_KEYS = ("image", "mode", "resolution", "origin", "negate", "occupied_thresh", "free_thresh")
RACELINE_KINDS = ("candidates", "accepted")
FIELDS = {"s": ("s_m",), "x": ("x_m",), "y": ("y_m",),
          "v": ("body_forward_speed_mps", "vx_mps"), "psi": ("psi_rad",),
          "kappa": ("kappa_radpm",), "ax": ("acceleration_mps2", "ax_mps2")}


def _id(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-")
    if clean != name or len(clean) > 64:
        return f"{clean[:52]}-{hashlib.sha256(name.encode()).hexdigest()[:10]}"
    return clean


def _signature(root: Path, rel: str) -> FileVersion:
    with open_file(root, rel) as (_, info):
        return file_version(info)


@lru_cache(maxsize=32)
def _config(root: Path, rel: str, stamp: FileVersion) -> dict:
    return read_ros_yaml(read_bounded(root, rel, MAX_YAML, expected_version=stamp))


@lru_cache(maxsize=16)
def _pixels(root: Path, rel: str, stamp: FileVersion) -> np.ndarray:
    return decode_pgm(read_bounded(root, rel, MAX_PGM, expected_version=stamp))[0]


@lru_cache(maxsize=64)
def _asset_sha(root: Path, rel: str, stamp: FileVersion, limit: int) -> str:
    return hashlib.sha256(read_bounded(root, rel, limit, expected_version=stamp)).hexdigest()


def _map_version(root, image, stamp, cfg, metadata):
    yaml_stamp = _signature(root, metadata)
    if _config(root, metadata, yaml_stamp) != cfg:
        raise FileChangedError("Map metadata changed during selection.")
    return _asset_sha(root, image, stamp, MAX_PGM) + _asset_sha(root, metadata, yaml_stamp, MAX_YAML)


@lru_cache(maxsize=24)
def _png(root: Path, rel: str, stamp: FileVersion, cfg: tuple, theme: str) -> bytes:
    pixels = _pixels(root, rel, stamp)
    negate, occupied, free = cfg
    gray = pixels.astype(np.float32) / 255
    probability = gray if negate else 1 - gray
    indices = np.where(probability > occupied, 2, np.where(probability < free, 0, 1))
    palette = np.array([list(bytes.fromhex(color[1:])) for color in PALETTES[theme]], dtype=np.uint8)
    stream = BytesIO()
    Image.fromarray(palette[indices]).save(stream, format="PNG")
    return stream.getvalue()


@lru_cache(maxsize=48)
def _line(root: Path, rel: str, stamp: FileVersion) -> tuple[dict, dict[str, np.ndarray]]:
    return parse_raceline(read_bounded(root, rel, MAX_CSV, expected_version=stamp))


def parse_raceline(raw: bytes) -> tuple[dict, dict[str, np.ndarray]]:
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


def decode_upload(value: object, label: str, limit: int = IMPORT_LIMIT) -> bytes:
    """Decode one base64 file of an import body."""
    try:
        data = base64.b64decode(value, validate=True) if isinstance(value, str) else b""
    except ValueError:
        data = b""
    if not data:
        raise ApiError(400, "invalid_upload", f"Add the {label} file.")
    if len(data) > limit:
        raise ApiError(413, "upload_too_large", f"The {label} file exceeds {limit:,} bytes.")
    return data


def _import_name(body: dict[str, Any]) -> str:
    name = body.get("name")
    if not isinstance(name, str) or not IMPORT_NAME.fullmatch(name):
        raise ApiError(400, "invalid_name", "Use 1 to 48 letters, digits, dashes or underscores, starting with a letter or digit.")
    return name


def _map_pixels(raw: bytes) -> np.ndarray:
    """Eight-bit gray pixels of a PNG or binary PGM, inside the optimizer's size limits."""
    try:
        if raw.startswith(b"P5"):
            return decode_pgm(raw)[0]
        with Image.open(BytesIO(raw)) as image:
            width, height = image.size
            if image.format != "PNG":
                raise ValueError("Use a PNG or a binary PGM image.")
            if width > 2048 or height > 2048 or width * height > MAX_PIXELS:
                raise ValueError(f"The image is {width}×{height} pixels; at most 2048 per side and {MAX_PIXELS:,} in total.")
            if image.mode in ("I", "I;16", "F"):
                raise ValueError("Use an eight-bit image.")
            return np.asarray(image.convert("L"), dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ApiError(400, "invalid_map_image", "The image is neither a PNG nor a binary PGM.") from exc
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise ApiError(400, "invalid_map_image", str(exc)) from exc


def _map_metadata(text: object, image: str) -> bytes:
    """The map's ROS YAML pointing at its stored PGM, accepted only if the optimizer's own reader accepts it."""
    if not isinstance(text, str) or not text.strip():
        raise ApiError(400, "invalid_map_metadata", "Add the map's YAML file.")
    if len(text.encode()) > MAX_YAML:
        raise ApiError(400, "invalid_map_metadata", f"The YAML file exceeds {MAX_YAML} bytes.")
    try:
        config = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ApiError(400, "invalid_map_metadata", "The YAML file could not be read.") from exc
    if not isinstance(config, dict):
        raise ApiError(400, "invalid_map_metadata", "The YAML file must list the map's metadata.")
    missing = sorted(set(MAP_KEYS) - {"mode"} - config.keys())
    extra = sorted(map(str, config.keys() - set(MAP_KEYS)))
    if missing or extra:
        found = "; ".join(filter(None, (f"missing {', '.join(missing)}" if missing else "", f"unexpected {', '.join(extra)}" if extra else "")))
        raise ApiError(400, "invalid_map_metadata", f"The YAML needs exactly image, resolution, origin, negate, occupied_thresh and free_thresh ({found}).")
    origin = config["origin"]
    ordered = {key: config.get(key, "trinary" if key == "mode" else None) for key in MAP_KEYS}
    ordered["image"] = image
    ordered["origin"] = list(origin) if isinstance(origin, list) else origin
    document = yaml.safe_dump(ordered, sort_keys=False, default_flow_style=None).encode()
    try:
        read_ros_yaml(document, require_mode=True)
    except ValueError as exc:
        raise ApiError(400, "invalid_map_metadata", "Unsupported map metadata: use mode trinary, a resolution above 0, "
                       "0 ≤ free_thresh < occupied_thresh ≤ 1, negate 0 or 1 and a finite origin [x, y, yaw].") from exc
    return document


@lru_cache(maxsize=32)
def _racing_map_digest(root, image, image_stamp, metadata, metadata_stamp):
    pixels = _pixels(root, image, image_stamp)
    return map_identity(canonical_raster(pixels), _config(root, metadata, metadata_stamp))


def _map_direction(root, sidecar, digest):
    if digest in OFFICIAL_DIRECTIONS:
        return OFFICIAL_DIRECTIONS[digest]
    if sidecar is None:
        return None
    try:
        # Keep the declaration attached to the same map bytes even after manual edits.
        saved = read_bounded(root, str(sidecar), 80, follow_links=False)
    except (ApiError, OSError, ValueError):
        return None
    return "clockwise" if saved == f"{digest} clockwise\n".encode() else None


class MapCatalog:
    def __init__(self, repo: Path, workspace: Path):
        self.repo, self.workspace = repo, workspace
        self._write = threading.Lock()

    def refresh(self) -> None:
        for cache in (_config, _pixels, _png, _line, _racing_map_digest, _asset_sha):
            cache.cache_clear()

    def _maps(self):
        for source, root, group in (("repo", self.repo, MAP_ROOT), ("workspace", self.workspace, Path("maps"))):
            for file in sorted(islice((root / group).glob("*.yaml"), 512)):
                try:
                    rel = file.relative_to(root).as_posix()
                    config_stamp = _signature(root, rel)
                    cfg = _config(root, rel, config_stamp)
                    image = (group / cfg["image"]).as_posix()
                    stamp = _signature(root, image)
                    pixels = _pixels(root, image, stamp)
                    height, width = pixels.shape
                    sidecar = Path(rel).with_suffix(".direction") if source == "workspace" else None
                    direction = _map_direction(root, sidecar, _racing_map_digest(root, image, stamp, rel, config_stamp))
                except (ApiError, OSError, ValueError):
                    continue
                res = cfg["resolution"]
                record = dict(id=_id(file.stem if source == "repo" else f"workspace-{file.stem}"),
                              name=(MAP_NAMES if source == "repo" else {}).get(file.stem) or file.stem.replace("_", " ").capitalize(),
                              source=source, optimizer_direction=direction,
                              resolution=res, origin=cfg["origin"], width_px=width,
                              height_px=height, size_m=[res * width, res * height])
                yield record, root, image, stamp, cfg, rel

    def maps(self) -> list[dict]:
        lines = self.racelines()
        return [dict(item, raceline_ids=[r["id"] for r in lines if r.get("map_id") == item["id"]])
                for item, *_ in self._maps()]

    def optimizer_input(self, ident: str) -> tuple[dict, bytes, bytes]:
        for item, root, pgm, stamp, cfg, meta in self._maps():
            if item["id"] == ident:
                metadata = read_bounded(root, meta, MAX_YAML)
                if read_ros_yaml(metadata) != cfg:
                    raise ValueError("Map metadata changed during selection.")
                image = read_bounded(root, pgm, MAX_PGM, expected_version=stamp)
                if decode_pgm(image)[0].shape != (item["height_px"], item["width_px"]):
                    raise ValueError("Map dimensions changed during selection.")
                return item, image, metadata
        raise ApiError(400, "unknown_map", "Choose a listed map.")

    def _map_assets(self, ident, version):
        for item, root, rel, stamp, cfg, metadata in self._maps():
            if item["id"] != ident:
                continue
            try:
                if version is None or _map_version(root, rel, stamp, cfg, metadata) == version:
                    yield item, root, rel, stamp, cfg
            except (ApiError, OSError, ValueError):
                continue

    def recorded_map(self, ident, version):
        """Locate the original map without trusting the recording's file paths."""
        return next((dict(item, version=version) for item, *_ in self._map_assets(ident, version)), None)

    def image(self, ident: str, theme: str, version: str | None = None) -> bytes:
        if theme not in PALETTES:
            raise ApiError(400, "invalid_theme", "Choose dark or light.")
        for _, root, rel, stamp, cfg in self._map_assets(ident, version):
            try:
                data = _png(root, rel, stamp, tuple(cfg[k] for k in ("negate", "occupied_thresh", "free_thresh")), theme)
            except (ApiError, OSError, ValueError):
                continue
            if len(data) <= IMAGE_LIMIT:
                return data
        raise ApiError(404, "map_not_found", "Map image is unavailable.")


    @staticmethod
    def _locate(data: dict[str, np.ndarray], maps: list) -> str | None:
        """The map whose drivable cells hold at least 99 % of the sampled points: best share wins, repository maps first on ties."""
        picks = np.linspace(0, len(data["x"]) - 1, min(400, len(data["x"])), dtype=int)
        best, best_share = None, 0.0
        for item, root, image, stamp, cfg, _ in maps:
            try:
                pixels = _pixels(root, image, stamp)
            except FileChangedError:
                continue
            height, width = pixels.shape
            column = np.floor((data["x"][picks] - cfg["origin"][0]) / cfg["resolution"]).astype(int)
            row = height - 1 - np.floor((data["y"][picks] - cfg["origin"][1]) / cfg["resolution"]).astype(int)
            inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
            value = pixels[row.clip(0, height - 1), column.clip(0, width - 1)] / 255
            drivable = inside & ((value if cfg["negate"] else 1 - value) < cfg["occupied_thresh"])
            if (share := float(drivable.mean())) >= 0.99 and share > best_share:
                best, best_share = item["id"], share
        return best

    def _lines(self):
        maps = None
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
                         else _id(f"{source}-{rel.removesuffix('.csv').replace('/', '-')}"))
                map_id = next((track for track in TRACKS if group == track or group.startswith(track + "_")), None)
                try:
                    stats, data = _line(root, rel, _signature(root, rel))
                except (ApiError, OSError, ValueError, csv.Error):
                    continue
                if source == "workspace":
                    maps = maps if maps is not None else list(self._maps())
                    map_id = self._locate(data, maps)
                record = dict(stats, id=ident, name=(group if ident == group else file.stem).replace("_", " ").capitalize(),
                              source=source, group=group, path=rel)
                if map_id:
                    record["map_id"] = map_id
                yield record, data

    def racelines(self) -> list[dict]:
        return [record for record, _ in self._lines()]

    def line(self, ident: str) -> tuple[dict, dict[str, np.ndarray]]:
        """A raceline's catalog record and its full-resolution columns."""
        return self._select_lines(ident)[0]

    def _select_lines(self, *idents: str) -> list[tuple[dict, dict[str, np.ndarray]]]:
        # Resolve all requested lines in one catalog pass, keeping the first
        # match in catalog order and the request's order in the result.
        remaining = set(idents)
        found = {}
        for record, data in self._lines():
            if (ident := record["id"]) in remaining:
                found[ident] = (record, data)
                remaining.remove(ident)
                if not remaining:
                    return [found[ident] for ident in idents]
        raise ApiError(404, "raceline_not_found", "Raceline does not exist.")

    def raceline(self, ident: str) -> dict[str, Any]:
        record, data = self.line(ident)
        picks = np.linspace(0, record["points"] - 1, min(2000, record["points"]), dtype=int)
        return {**record, **{key: columns(value[picks]) for key, value in data.items()}}

    def analysis(self, ident: str) -> dict[str, Any]:
        return analyze(*self.line(ident))

    def compare(self, first: str, second: str) -> dict[str, Any]:
        a, b = self._select_lines(first, second)
        gates = None
        map_id = a[0].get("map_id")
        if map_id and map_id == b[0].get("map_id"):
            try:
                _, image, metadata = self.optimizer_input(map_id)
                digest = map_identity(decode_pgm(image)[1], read_ros_yaml(metadata))
                gates = COMPARISON_GATES.get(digest)
            except (ApiError, OSError, ValueError):
                pass
        return compare(a, b, gates)

    def _publish(self, directory: Path, files: dict[str, bytes], what: str) -> None:
        """Create new files together without replacing anything; a failure leaves none of them behind."""
        with self._write:
            if clash := next((name for name in files if os.path.lexists(directory / name)), None):
                raise ApiError(409, f"{what}_exists", f"A {what} named {Path(clash).stem} already exists. Choose another name.")
            staged = {directory / f".{name}.staged": directory / name for name in files}
            try:
                for temporary, data in zip(staged, files.values()):
                    temporary.write_bytes(data)
                for temporary, target in staged.items():
                    os.replace(temporary, target)
            except BaseException:
                for temporary, target in staged.items():
                    temporary.unlink(missing_ok=True)
                    target.unlink(missing_ok=True)
                raise
        self.refresh()

    def import_map(self, body: dict[str, Any]) -> dict[str, Any]:
        if unknown := sorted(set(body) - {"name", "image", "yaml", "official_direction"}):
            raise ApiError(400, "unknown_field", f"Unknown field: {unknown[0]}.")
        name = _import_name(body)
        pixels = _map_pixels(decode_upload(body.get("image"), "image"))
        metadata = _map_metadata(body.get("yaml"), f"{name}.pgm")
        image = canonical_raster(pixels)
        declared = body.get("official_direction")
        digest = map_identity(image, read_ros_yaml(metadata))
        known = OFFICIAL_DIRECTIONS.get(digest)
        if declared is not None and (declared != (known or "clockwise")):
            raise ApiError(400, "invalid_direction", f"Use {known or 'clockwise'} for this map. Custom counterclockwise maps are not qualified.")
        files = {f"{name}.pgm": image, f"{name}.yaml": metadata}
        if declared and not known:
            files[f"{name}.direction"] = f"{digest} clockwise\n".encode()
        self._publish(self.workspace / "maps", files, "map")
        ident = _id(f"workspace-{name}")
        return {"map": next(item for item, *_ in self._maps() if item["id"] == ident)}

    def delete_map(self, ident: str) -> dict[str, str]:
        maps = list(self._maps())
        for item, root, image, _, _, metadata in maps:
            if item["id"] == ident:
                if item["source"] != "workspace":
                    raise ApiError(403, "read_only_map", "Repository maps cannot be removed.")
                shared = any(other["id"] != ident and other_image == image for other, _, other_image, *_ in maps)
                with self._write:
                    (root / metadata).unlink(missing_ok=True)
                    (root / Path(metadata).with_suffix(".direction")).unlink(missing_ok=True)
                    if not shared:
                        (root / image).unlink(missing_ok=True)
                self.refresh()
                return {"deleted": ident}
        raise ApiError(404, "unknown_map", "This map does not exist.")

    def import_raceline(self, body: dict[str, Any]) -> dict[str, Any]:
        if unknown := sorted(set(body) - {"name", "kind", "csv"}):
            raise ApiError(400, "unknown_field", f"Unknown field: {unknown[0]}.")
        name = _import_name(body)
        if body.get("kind") not in RACELINE_KINDS:
            raise ApiError(400, "invalid_kind", "Choose candidate or accepted.")
        text = body.get("csv")
        raw = text.encode() if isinstance(text, str) else b""
        if not raw or len(raw) > IMPORT_LIMIT:
            raise ApiError(400, "invalid_upload", f"Add a raceline file of at most {IMPORT_LIMIT >> 20} MiB.")
        try:
            parse_raceline(raw)
        except (ValueError, csv.Error) as exc:
            raise ApiError(400, "invalid_raceline", str(exc)) from exc
        rel = f"racelines/{body['kind']}/{name}.csv"
        self._publish(self.workspace / "racelines" / body["kind"], {f"{name}.csv": raw}, "raceline")
        return {"raceline": next(record for record, _ in self._lines() if record["path"] == rel)}

    def delete_raceline(self, ident: str) -> dict[str, str]:
        record, _ = self.line(ident)
        if record["source"] != "workspace":
            raise ApiError(403, "read_only_raceline", "Repository racelines cannot be removed.")
        with self._write:
            (self.workspace / record["path"]).unlink(missing_ok=True)
        self.refresh()
        return {"deleted": ident}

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


def _image(app: StudioServer, req: Request) -> Response:
    return Response(app.maps.image(req.params["id"], req.query.get("theme", "dark"), req.query.get("version")), "image/png")


def register(router: Router) -> None:
    router.add("GET", "/api/maps", lambda app, _: {"maps": app.maps.maps()})
    router.add("GET", "/api/maps/<id>/image", _image)
    router.add("GET", "/api/racelines", lambda app, _: {"racelines": app.maps.racelines()})
    router.add("GET", "/api/racelines/compare", lambda app, req: app.maps.compare(req.query.get("a", ""), req.query.get("b", "")))
    router.add("GET", "/api/racelines/<id>", lambda app, req: app.maps.raceline(req.params["id"]))
    router.add("GET", "/api/racelines/<id>/analysis", lambda app, req: app.maps.analysis(req.params["id"]))
    router.add("POST", "/api/maps/import", lambda app, req: app.maps.import_map(req.body), body_limit=IMPORT_BODY_LIMIT)
    router.add("DELETE", "/api/maps/<id>", lambda app, req: app.maps.delete_map(req.params["id"]))
    router.add("POST", "/api/racelines/import", lambda app, req: app.maps.import_raceline(req.body), body_limit=IMPORT_BODY_LIMIT)
    router.add("DELETE", "/api/racelines/<id>", lambda app, req: app.maps.delete_raceline(req.params["id"]))
