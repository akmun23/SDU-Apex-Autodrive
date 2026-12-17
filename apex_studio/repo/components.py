"""Static, bounded description of one repository component: README, entry points, interfaces, tests.

Nothing is imported or executed; Python is parsed with `ast`, everything else is read as text.
"""

from __future__ import annotations

import ast
import re
import stat
import threading
from pathlib import Path
from typing import Any, Callable

from apex_studio.repo.browser import STATS_LIMIT, Repository, file_language, is_test_file, walk_tree
from apex_studio.core.paths import ApiError, open_file

HEAD = 8 << 10
SOURCE = {"Python", "C++", "C", "CUDA", "Shell", "JavaScript", "C#"}
SCRIPT = {"Python", "Shell", "JavaScript"}
TOP_FILES = 12
LIMITS = {"configs": 80, "tests": 200, "docs": 60, "scripts": 400}
CMAKE_TARGETS = (
    ("executable", re.compile(r"add_executable\(\s*(\w+)")),
    ("library", re.compile(r"add_library\(\s*(\w+)")),
    ("test", re.compile(r"(?:add_test\(\s*NAME|ament_add_gtest\()\s*(\w+)")),
)
MESSAGE_FIELD = re.compile(r"(?P<type>\S+)\s+(?P<name>\w+)(?:\s*=\s*(?P<value>[^#]*?))?\s*(?:#\s*(?P<comment>.*))?")
STAGE = re.compile(r"^FROM\s+(?P<base>\S+)(?:\s+AS\s+(?P<stage>\S+))?", re.IGNORECASE | re.MULTILINE)


def _head(root: Path, rel: str) -> tuple[bytes, int]:
    with open_file(root, rel) as (stream, info):
        return stream.read(HEAD), info.st_size


def summary(text: str, language: str | None) -> str:
    """First docstring or comment line of a source file."""
    if language == "Python":
        try:
            doc = ast.get_docstring(ast.parse(text))
        except (SyntaxError, ValueError):
            doc = None
        if doc:
            return doc.strip().splitlines()[0]
    for line in text.splitlines()[:25]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#!") or stripped in {"/*", "/**", '"""'}:
            continue
        marker = re.match(r"(?:#+|//+|/\*+|\*)\s*(.*?)(?:\*/)?$", stripped)
        if marker:
            if marker[1]:
                return marker[1]
            continue
        break
    return ""


def message(text: str) -> dict[str, Any]:
    """Fields, constants and the leading comment block of a ROS `.msg` definition."""
    header: list[str] = []
    fields: list[dict[str, str]] = []
    constants: list[dict[str, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            if not fields and not constants:
                header.append(stripped.lstrip("# ").rstrip())
        elif stripped and (item := MESSAGE_FIELD.fullmatch(stripped)):
            if item["value"] is not None:
                constants.append({"type": item["type"], "name": item["name"], "value": item["value"]})
            else:
                fields.append({"type": item["type"], "name": item["name"], "comment": item["comment"] or ""})
    return {"header_comment": " ".join(header), "fields": fields, "constants": constants}


def _call_name(call: ast.Call) -> str:
    return call.func.id if isinstance(call.func, ast.Name) else call.func.attr if isinstance(call.func, ast.Attribute) else ""


def _text(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ast.unparse(node)


def launch_file(text: str) -> dict[str, Any]:
    """Nodes and arguments a Python launch file declares, read statically."""
    nodes, arguments = [], []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return {"nodes": nodes, "arguments": arguments}
    for call in (item for item in ast.walk(tree) if isinstance(item, ast.Call)):
        keywords = {item.arg: item.value for item in call.keywords if item.arg}
        match _call_name(call):
            case "Node":
                nodes.append({key: _text(keywords.get(key)) for key in ("package", "executable", "name")})
            case "DeclareLaunchArgument" if call.args:
                arguments.append({"name": _text(call.args[0]), "default": _text(keywords.get("default_value")),
                                  "description": _text(keywords.get("description")) or ""})
    return {"nodes": nodes, "arguments": arguments}


def console_scripts(text: str) -> list[dict[str, str]]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    for call in (item for item in ast.walk(tree) if isinstance(item, ast.Call) and _call_name(item) == "setup"):
        for keyword in call.keywords:
            if keyword.arg == "entry_points" and isinstance(keyword.value, ast.Dict):
                for key, value in zip(keyword.value.keys, keyword.value.values):
                    if isinstance(key, ast.Constant) and key.value == "console_scripts" and isinstance(value, ast.List):
                        entries = (item.value for item in value.elts if isinstance(item, ast.Constant))
                        return [{"name": name.strip(), "target": target.strip()}
                                for name, _, target in (entry.partition("=") for entry in entries)]
    return []


def cmake_targets(text: str) -> list[dict[str, Any]]:
    found = [{"kind": kind, "name": match[1], "line": text.count("\n", 0, match.start()) + 1}
             for kind, pattern in CMAKE_TARGETS for match in pattern.finditer(text)]
    return sorted(found, key=lambda item: item["line"])


class ComponentView:
    def __init__(self, repository: Repository, routes: Callable[[], list[tuple[str, str, Any, Any]]]):
        self.repository = repository
        self._routes = routes
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[Any, dict[str, Any]]] = {}

    def detail(self, ident: str) -> dict[str, Any]:
        components, docs = self.repository.index()
        record = next((item for item in components if item["id"] == ident), None)
        if record is None:
            raise ApiError(404, "unknown_component", "No such repository component.")
        with self._lock:
            cached = self._cache.get(ident)
            if cached and cached[0] is components:
                return cached[1]
            result = self._build(record, docs)
            self._cache[ident] = (components, result)
            return result

    def _read(self, rel: str, limit: int = STATS_LIMIT) -> str:
        root = self.repository.root
        try:
            with open_file(root, rel) as (stream, info):
                if info.st_size > limit:
                    return ""
                return stream.read(info.st_size).decode("utf-8", errors="replace")
        except (ApiError, OSError):
            return ""

    def _files(self, folder: str) -> list[tuple[str, int]]:
        root = self.repository.root
        found = []
        for path in walk_tree(root / folder):
            try:
                info = path.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                found.append((path.relative_to(root).as_posix(), info.st_size))
        return sorted(found)

    def _build(self, record: dict[str, Any], docs: list[dict[str, Any]]) -> dict[str, Any]:
        folder = record["path"]
        files = self._files(folder)
        existing = dict(files)
        discovered = self._entrypoints(files)
        discovered_paths = {item["path"] for item in discovered}
        curated = [{"kind": "entry", "name": item["label"], "path": item["path"]}
                   for item in record["entry"] if item["path"] in existing and item["path"] not in discovered_paths]
        return {
            **record,
            "readme": self._readme(files),
            "entrypoints": [*curated, *discovered],
            "top_files": self._top_files(files),
            "configs": self._configs(files),
            "test_files": [{"path": rel, "size": size} for rel, size in files if is_test_file(Path(rel))][: LIMITS["tests"]],
            "docs": self._docs(folder, docs),
            "interfaces": self._interfaces(record["id"], folder, files),
        }

    def _readme(self, files: list[tuple[str, int]]) -> dict[str, str] | None:
        candidates = sorted((rel for rel, _ in files if Path(rel).name.lower() == "readme.md"),
                            key=lambda rel: (rel.count("/"), rel))
        for rel in candidates[:3]:
            if text := self._read(rel, 1 << 20):
                return {"path": rel, "text": text}
        return None

    def _top_files(self, files: list[tuple[str, int]]) -> list[dict[str, Any]]:
        sources = [(rel, size) for rel, size in files if file_language(Path(rel)) in SOURCE and size <= STATS_LIMIT]
        top = sorted(sources, key=lambda item: (-item[1], item[0]))[:TOP_FILES]
        return [self._file_row(rel, size) for rel, size in top]

    def _file_row(self, rel: str, size: int) -> dict[str, Any]:
        language = file_language(Path(rel))
        text = self._read(rel)
        return {"path": rel, "size": size, "language": language, "lines": text.count("\n") + bool(text and not text.endswith("\n")),
                "summary": summary(text[:HEAD], language)}

    def _configs(self, files: list[tuple[str, int]]) -> list[dict[str, str]]:
        rows = []
        for rel, size in files:
            path = Path(rel)
            if path.suffix.lower() not in {".yaml", ".yml", ".json"} or is_test_file(path) or size > STATS_LIMIT:
                continue
            kind = "json" if path.suffix.lower() == ".json" else (
                "ros_params" if "ros__parameters" in self._read(rel, 64 << 10) else "yaml")
            rows.append({"path": rel, "kind": kind})
        return rows[: LIMITS["configs"]]

    def _docs(self, folder: str, docs: list[dict[str, Any]]) -> list[dict[str, str]]:
        mention = re.compile(rf"(?<![\w-]){re.escape(folder)}(?![\w-])")
        related = [doc for doc in docs[: LIMITS["docs"] * 2]
                   if doc["path"].startswith(folder + "/") or mention.search(self._read(doc["path"]))]
        return [{"path": doc["path"], "title": doc["title"]} for doc in related[: LIMITS["docs"]]]

    def _entrypoints(self, files: list[tuple[str, int]]) -> list[dict[str, str]]:
        found = []
        for rel, _ in files:
            name = Path(rel).name
            if name == "setup.py":
                found += [{"kind": "console script", "name": item["name"], "path": rel, "target": item["target"]}
                          for item in console_scripts(self._read(rel))]
            elif name == "__main__.py":
                found.append({"kind": "module", "name": Path(rel).parent.name, "path": rel})
            elif name.endswith(".launch.py"):
                found.append({"kind": "launch", "name": name.removesuffix(".launch.py"), "path": rel})
            elif name == "CMakeLists.txt":
                found += [{"kind": "executable", "name": item["name"], "path": rel}
                          for item in cmake_targets(self._read(rel)) if item["kind"] == "executable"]
        return found

    def _interfaces(self, ident: str, folder: str, files: list[tuple[str, int]]) -> dict[str, Any]:
        rels = [rel for rel, _ in files]
        interfaces: dict[str, Any] = {}
        if (cmake := f"{folder}/CMakeLists.txt") in rels:
            interfaces["targets"] = [{**item, "path": cmake} for item in cmake_targets(self._read(cmake))]
        if util := [rel for rel in rels if rel.startswith((f"{folder}/util/", f"{folder}/map_tools/")) and file_language(Path(rel)) in SCRIPT]:
            interfaces["util"] = [self._script(rel) for rel in util[: LIMITS["scripts"]]]
        match ident:
            case "msgs":
                interfaces["messages"] = [
                    {"name": Path(rel).stem, "path": rel, **message(self._read(rel))} for rel in rels if rel.endswith(".msg")]
            case "bridge":
                interfaces["launch"] = [{"path": rel, **launch_file(self._read(rel))} for rel in rels if rel.endswith(".launch.py")]
                interfaces["console_scripts"] = [
                    item for rel in rels if rel.endswith("/setup.py") for item in console_scripts(self._read(rel))]
            case "optimizer":
                modules = [rel for rel in rels if rel.endswith(".py") and not rel.endswith("/__init__.py") and "tests" not in Path(rel).parts]
                interfaces["modules"] = [{"name": rel.removeprefix(f"{folder}/").removesuffix(".py"), **{key: value for key, value in self._file_row(rel, dict(files)[rel]).items()
                                                                    if key in {"path", "lines", "summary"}}} for rel in modules]
                interfaces["policies"] = [rel for rel in rels if rel.endswith(".json") and "tests" not in Path(rel).parts]
            case "simulation":
                scripts = [rel for rel in rels if file_language(Path(rel)) in SCRIPT and not is_test_file(Path(rel))][: LIMITS["scripts"]]
                groups: dict[str, list[dict[str, Any]]] = {}
                for rel in scripts:
                    groups.setdefault(Path(rel).parent.as_posix(), []).append(self._script(rel))
                interfaces["groups"] = [{"folder": name, "scripts": group} for name, group in sorted(groups.items())]
            case "docker":
                names = [rel for rel in rels if Path(rel).name.startswith("Dockerfile")]
                if (self.repository.root / "Dockerfile").is_file():
                    names.insert(0, "Dockerfile")
                interfaces["dockerfiles"] = [{"path": rel, "stages": [{"base": item["base"], "name": item["stage"]}
                                                                     for item in STAGE.finditer(self._read(rel))]} for rel in names]
                interfaces["scripts"] = [self._script(rel) for rel in rels if rel.endswith(".sh")]
            case "docs":
                interfaces["index"] = [{"path": doc["path"], "title": doc["title"]} for doc in self.repository.index()[1]]
            case "studio":
                interfaces["routes"] = [{"method": method, "path": path, "summary": (handler.__doc__ or "").strip().partition("\n")[0]}
                                        for method, path, _, handler in self._routes()]
        return interfaces

    def _script(self, rel: str) -> dict[str, Any]:
        head, _ = _head(self.repository.root, rel)
        language = file_language(Path(rel))
        mode = (self.repository.root / rel).stat().st_mode
        return {"path": rel, "language": language, "summary": summary(head.decode("utf-8", errors="replace"), language),
                "executable": bool(mode & stat.S_IXUSR)}
