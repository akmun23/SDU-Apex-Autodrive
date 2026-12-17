"""Controller parameter profiles (the YAML under each package's config/) and MPC overlays."""

from __future__ import annotations

import ast
import math
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cache
from itertools import islice
from pathlib import Path
from typing import Any

import yaml

from apex_studio.analysis.write_run_manifest import validate_mpc_overlay

from apex_studio.core.paths import ApiError, display_path
from apex_studio.core.server import Router

COMPONENTS = {
    "mpc": ("MPC", "f1tenth_mpc/config"),
    "localization": ("Localization", "f1tenth_localization/config"),
    "bridge": ("Bridge", "sdu_apex_autodrive/config"),
}
TUNER = "simulation/tuning/competition_mpc_tuner.py"
GROUP_MIN = 3
OVERLAY_NAME = re.compile(r"[A-Za-z0-9_-]{1,48}")
OVERLAY_LIMIT = 256 << 10
OVERLAY_MAX_KEYS = 128
OVERLAY_FIELDS = {"name", "base", "values", "replace"}
NODE_LINE = re.compile(r"(?P<name>\S[^:]*):\s*(#.*)?")
KEY_LINE = re.compile(r" {4}(?P<key>[A-Za-z0-9_.]+):(\s|$)")
# Unit suffixes of the parameter naming convention; names with "_per_" combine units and stay unlabelled.
UNITS = (("_mps2", "m/s²"), ("_mps", "m/s"), ("_ms", "ms"), ("_hz", "Hz"), ("_rad", "rad"), ("_s", "s"), ("_m", "m"))
ACRONYMS = {"sqp", "amcl", "ekf", "imu", "gpu", "slam", "mpc", "ftg"}
TYPES = {bool: "bool", int: "int", float: "float", str: "string", list: "list", dict: "map"}


@cache
def tuner_constants(root: Path) -> dict[str, Any]:
    """GROUPS and OPTIONAL_DEFAULTS of the tuner, read from its source because the module imports tkinter."""
    wanted = {"GROUPS", "OPTIONAL_DEFAULTS"}
    constants = {target.id: ast.literal_eval(node.value) for node in ast.parse((root / TUNER).read_text(encoding="utf-8")).body
                 if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name) and target.id in wanted}
    if constants.keys() != wanted:
        raise RuntimeError(f"{TUNER} must define {', '.join(sorted(wanted))}")
    return constants


def tuned_groups(root: Path) -> list[tuple[str, list[tuple[str, str]]]]:
    return tuner_constants(root)["GROUPS"]


def comments(text: str) -> dict[tuple[str, str], str]:
    """Comment lines directly above a parameter key, joined into its description."""
    notes: dict[tuple[str, str], str] = {}
    buffer: list[str] = []
    node = ""
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            buffer.append(line.lstrip().lstrip("#").strip())
            continue
        if key := KEY_LINE.match(line):
            if buffer:
                notes[(node, key["key"])] = " ".join(buffer)
        elif (section := NODE_LINE.fullmatch(line)):
            node = section["name"]
        buffer = []
    return notes


def split_unit(key: str) -> tuple[str, str | None]:
    if "_per_" not in key:
        for suffix, unit in UNITS:
            if key.endswith(suffix) and len(key) > len(suffix):
                return key[: -len(suffix)], unit
    return key, None


def sentence(text: str) -> str:
    words = [word.upper() if word in ACRONYMS else word for word in text.split("_")]
    text = " ".join(words)
    return text[:1].upper() + text[1:]


@dataclass(frozen=True)
class Overlay:
    id: str
    file: Path
    values: dict[str, Any]

    def public(self, workspace: Path) -> dict[str, Any]:
        stamp = datetime.fromtimestamp(self.file.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        return {"id": self.id, "name": self.id.replace("_", " "), "path": self.file.relative_to(workspace).as_posix(),
                "keys": sorted(self.values), "values": self.values, "modified": stamp}


def list_overlays(workspace: Path) -> list[Overlay]:
    """Valid MPC overlays in <workspace>/overlays; anything the launcher would reject is skipped."""
    found = []
    for file in sorted(islice((workspace / "overlays").glob("*.yaml"), 256)):
        if file.is_symlink() or not OVERLAY_NAME.fullmatch(file.stem):
            continue
        try:
            if file.stat().st_size > OVERLAY_LIMIT:
                continue
            validate_mpc_overlay(file)
            document = yaml.safe_load(file.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError, yaml.YAMLError):
            continue
        values = {key: value for entry in document.values() for key, value in entry["ros__parameters"].items()}
        found.append(Overlay(file.stem, file, values))
    return found


class Params:
    def __init__(self, root: Path, workspace: Path):
        self.root = root
        self.workspace = workspace
        self._write = threading.Lock()

    # ------------------------------------------------------------------ profiles
    def _files(self) -> dict[str, tuple[str, Path]]:
        files: dict[str, tuple[str, Path]] = {}
        for component, (_, folder) in COMPONENTS.items():
            for file in sorted((self.root / folder).glob("*.yaml")):
                files.setdefault(file.stem, (component, file))
        return files

    def _read(self, ident: str) -> dict[str, Any]:
        found = self._files().get(ident) if isinstance(ident, str) else None
        if found is None:
            raise ApiError(404, "unknown_profile", "This parameter profile does not exist.")
        component, file = found
        text = file.read_text(encoding="utf-8")
        document = yaml.safe_load(text)
        sections = {node: entry["ros__parameters"] for node, entry in document.items()
                    if isinstance(entry, dict) and isinstance(entry.get("ros__parameters"), dict)}
        return {"id": ident, "name": ident.replace("_", " "), "component": component,
                "component_label": COMPONENTS[component][0], "path": display_path(self.root, str(file)),
                "node_names": list(sections), "sections": sections, "notes": comments(text)}

    def profiles(self) -> list[dict[str, Any]]:
        return [{key: value for key, value in self.profile(ident).items() if key not in ("groups", "parameters")}
                for ident in self._files()]

    def profile(self, ident: str) -> dict[str, Any]:
        profile = self._read(ident)
        tuned = {key: (group, label) for group, pairs in tuned_groups(self.root) for key, label in pairs}
        order = [group for group, _ in tuned_groups(self.root)]
        sections = {node: dict(parameters) for node, parameters in profile["sections"].items()}
        defaults = set()
        if profile["component"] == "mpc":
            # Optional tuner parameters the file leaves unset run at the tuner's default.
            present = {key for parameters in sections.values() for key in parameters}
            for key, value in tuner_constants(self.root)["OPTIONAL_DEFAULTS"].items():
                if key not in present:
                    sections[profile["node_names"][0]][key] = value
                    defaults.add(key)
        records = []
        for node, parameters in sections.items():
            for key, value in parameters.items():
                kind = TYPES.get(type(value), "string")
                group, label = tuned.get(key, (None, None))
                stem, unit = split_unit(key)
                if isinstance(value, float) and not math.isfinite(value):
                    value = None
                records.append({
                    "node": node, "key": key, "value": value, "type": kind, "group": group,
                    "label": label or sentence(stem), "unit": None if label else unit,
                    "description": profile["notes"].get((node, key)),
                    "overlayable": profile["component"] == "mpc" and kind in ("int", "float"), "tuned": key in tuned,
                    "default": key in defaults,
                })
        prefixes = [record["key"].split("_")[0] for record in records if record["group"] is None]
        for record in records:
            if record["group"] is None:
                prefix = record["key"].split("_")[0]
                record["group"] = sentence(prefix) if prefixes.count(prefix) >= GROUP_MIN else "General"
        names = sorted({record["group"] for record in records}, key=lambda g: (g not in order, order.index(g) if g in order else 0, g == "General", g))
        rank = {name: index for index, name in enumerate(names)}
        records.sort(key=lambda record: rank[record["group"]])
        return {key: profile[key] for key in ("id", "name", "path", "component", "component_label", "node_names")} \
            | {"count": len(records), "groups": names, "parameters": records}

    def diff(self, a: str, b: str) -> dict[str, Any]:
        left, right = self.profile(a), self.profile(b)
        left_by = {(r["node"], r["key"]): r for r in left["parameters"]}
        right_by = {(r["node"], r["key"]): r for r in right["parameters"]}
        rows, same = [], 0
        for identity in [*left_by, *(key for key in right_by if key not in left_by)]:
            one, two = left_by.get(identity), right_by.get(identity)
            if one and two and one["value"] == two["value"] and one["type"] == two["type"]:
                same += 1
                continue
            record = one or two
            rows.append({"node": identity[0], "key": identity[1], "group": record["group"], "label": record["label"],
                         "unit": record["unit"], "type": record["type"], "description": record["description"],
                         "a": one and one["value"], "b": two and two["value"],
                         "status": "changed" if one and two else "only_a" if one else "only_b"})
        return {"a": {"id": a, "name": left["name"]}, "b": {"id": b, "name": right["name"]}, "rows": rows, "same": same}

    # ------------------------------------------------------------------ overlays
    def overlays(self) -> list[dict[str, Any]]:
        return [overlay.public(self.workspace) for overlay in list_overlays(self.workspace)]

    def _typed(self, base: str, values: object) -> dict[str, int | float]:
        if not isinstance(base, str) or self._files().get(base, ("",))[0] != "mpc":
            raise ApiError(400, "unknown_profile", "Choose an MPC profile as the base.")
        if not isinstance(values, dict) or not values or len(values) > OVERLAY_MAX_KEYS:
            raise ApiError(400, "invalid_values", f"Give between 1 and {OVERLAY_MAX_KEYS} parameter values.")
        known = {record["key"]: record for record in self.profile(base)["parameters"] if record["overlayable"]}
        typed: dict[str, int | float] = {}
        for key, value in values.items():
            if key not in known:
                raise ApiError(400, "unknown_parameter", f"{key} is not a numeric parameter of {base}.")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ApiError(400, "invalid_value", f"{key} needs a finite number.")
            if known[key]["type"] == "int":
                if int(value) != value:
                    raise ApiError(400, "invalid_value", f"{key} needs a whole number.")
                typed[key] = int(value)
            else:
                typed[key] = float(value)
        return typed

    def save_overlay(self, body: dict[str, Any]) -> dict[str, Any]:
        if unknown := sorted(set(body) - OVERLAY_FIELDS):
            raise ApiError(400, "unknown_field", f"Unknown field: {unknown[0]}.")
        name = body.get("name")
        if not isinstance(name, str) or not OVERLAY_NAME.fullmatch(name):
            raise ApiError(400, "invalid_name", "Use 1 to 48 letters, digits, dashes or underscores for the name.")
        replace = body.get("replace", False)
        if not isinstance(replace, bool):
            raise ApiError(400, "invalid_replace", "replace must be true or false.")
        values = self._typed(body.get("base"), body.get("values"))
        directory = self.workspace / "overlays"
        target, staged = directory / f"{name}.yaml", directory / f".{name}.yaml.staged"
        document = yaml.safe_dump({"/**": {"ros__parameters": values}}, sort_keys=False)
        with self._write:
            if (target.exists() or target.is_symlink()) and not replace:
                raise ApiError(409, "overlay_exists", f"An overlay named {name} already exists.")
            try:
                staged.write_text(f"# MPC overlay on {body['base']}, written by Apex Studio.\n{document}", encoding="utf-8")
                validate_mpc_overlay(staged)
                os.replace(staged, target)
            except ValueError as exc:
                raise ApiError(400, "invalid_overlay", str(exc)) from exc
            finally:
                staged.unlink(missing_ok=True)
        return {"overlay": Overlay(name, target, values).public(self.workspace)}

    def delete_overlay(self, name: str) -> dict[str, str]:
        target = self.workspace / "overlays" / f"{name}.yaml"
        with self._write:
            if not OVERLAY_NAME.fullmatch(name) or not (target.exists() or target.is_symlink()):
                raise ApiError(404, "unknown_overlay", "This overlay does not exist.")
            target.unlink()
        return {"deleted": name}


def register(router: Router) -> None:
    router.add("GET", "/api/params", lambda app, _: {"profiles": app.params.profiles()})
    router.add("GET", "/api/params/diff", lambda app, req: app.params.diff(req.query.get("a", ""), req.query.get("b", "")))
    router.add("GET", "/api/params/overlays", lambda app, _: {"overlays": app.params.overlays()})
    router.add("POST", "/api/params/overlay", lambda app, req: app.params.save_overlay(req.body))
    router.add("DELETE", "/api/params/overlay/<name>", lambda app, req: app.params.delete_overlay(req.params["name"]))
    router.add("GET", "/api/params/<profile>", lambda app, req: app.params.profile(req.params["profile"]))
