"""Curated components and bounded, read-only repository inspection."""

from __future__ import annotations

import codecs
import json
import mimetypes
import os
import re
import selectors
import shutil
import stat
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from apex_studio.sim.params import COMPONENTS as PARAMETER_COMPONENTS
from apex_studio.core.paths import ApiError, IMAGE_LIMIT, TEXT_LIMIT, open_directory, open_file, safe_join
from apex_studio.core.server import Request, Response, Router, StudioServer

FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
HEADING = re.compile(r" {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")


def plain(heading: str) -> str:
    """Heading text without links and inline code marks."""
    return LINK.sub(r"\1", heading).replace("`", "").strip()


def slug(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", plain(heading).lower()).replace(" ", "-")


def headings(text: str) -> list[dict[str, object]]:
    """Every heading in document order as {level, text, anchor}; repeated anchors get -1, -2, … suffixes."""
    items: list[dict[str, object]] = []
    seen: dict[str, int] = {}
    fence = ""
    for line in text.splitlines():
        if marker := FENCE.match(line):
            kind = marker.group(1)[0]
            fence = "" if fence == kind else fence or kind
        elif not fence and (found := HEADING.fullmatch(line)):
            base = slug(found.group(2))
            count = seen.get(base, 0)
            seen[base] = count + 1
            items.append({"level": len(found.group(1)), "text": plain(found.group(2)), "anchor": base if not count else f"{base}-{count}"})
    return items


ARCHITECTURE = Path(__file__).resolve().parent / "architecture.json"
COMPONENTS = (
    ("mpc", "Model predictive control", "f1tenth_mpc", "ros",
     "Tracks a reference raceline with sequential quadratic programming.", ("C++", "ROS 2"), ("config/mpc_competition.yaml", "CMakeLists.txt"), ("docs/architecture.md",), ("planning", "localization", "bridge")),
    ("localization", "Localization", "f1tenth_localization", "ros",
     "Estimates vehicle pose with sensor odometry and CUDA AMCL.", ("C++", "CUDA", "ROS 2"), ("CMakeLists.txt",), ("docs/architecture.md",), ("planning", "bridge")),
    ("planning", "Planning", "f1tenth_planning", "ros",
     "Owns track maps, reference racelines, and map conversion utilities.", ("ROS 2", "YAML", "CSV"),
     ("maps/practice.yaml", "map_tools/clean_ros_occupancy_map.py", "trajectories/competition/raceline.csv"),
     ("docs/workflows.md",), ("mpc", "optimizer", "simulation")),
    ("control", "Follow-the-gap", "f1tenth_control", "ros",
     "Steers through open LiDAR gaps during mapping runs.", ("C++", "ROS 2"), ("config/ftg_mapping.yaml", "CMakeLists.txt"), ("docs/workflows.md",), ("bridge",)),
    ("bridge", "Runtime bridge", "sdu_apex_autodrive", "ros",
     "Connects simulator transport, actuator commands, and ROS 2 launch profiles.", ("Python", "ROS 2"), ("launch/competition.launch.py", "config/actuator_interface.yaml"), ("docs/architecture.md",), ("msgs", "mpc", "localization")),
    ("msgs", "ROS interfaces", "sdu_apex_msgs", "ros",
     "Defines the message contracts for the driving stack.", ("ROS 2",), ("CMakeLists.txt", "package.xml"), (), ("bridge", "mpc")),
    ("optimizer", "Raceline optimizer", "raceline_optimizer", "offline",
     "Searches for faster laps from a map or witness and verifies them by 1 ms replay.", ("Python", "C++", "CasADi"),
     ("search/literal_cold.py", "export.py"), ("docs/workflows.md",), ("planning", "studio")),
    ("studio", "Apex Studio", "apex_studio", "offline",
     "Runs Unity trials and optimizer searches, inspects recordings, analyzes trials and explores the repository.",
     ("Python", "JavaScript", "CSS"), ("__main__.py", "web/index.html", "analysis/summarize_trial.py"), ("docs/workflows.md",), ("simulation", "docs")),
    ("simulation", "Simulation workflows", "simulation", "offline",
     "Starts Unity trials and mapping runs, tunes controllers, and measures transport.",
     ("Python", "Shell", "ROS 2"), ("trials/run_closed_loop_trial.sh", "mapping/run_unity_mapping.sh"),
     ("docs/workflows.md",), ("studio", "planning", "docker")),
    ("docs", "Documentation", "docs", "data",
     "Explains the architecture, workflows, and measured driving results.", ("Markdown", "CSV"),
     ("architecture.md", "data"), ("docs/architecture.md",), ("mpc", "localization", "simulation")),
    ("docker", "Docker runtime", "docker", "data",
     "Owns host Docker setup and the container entry points for development and competition.",
     ("Shell", "ROS 2"), ("development_entrypoint.sh", "competition_entrypoint.sh", "competition/launch_competition_controller.sh"),
     ("docs/workflows.md",), ("bridge", "simulation")),
    ("reference", "Unity model reference", "reference", "data",
     "Preserves the upstream AutoDRIVE Unity subset used to derive the vehicle model.", ("C#", "Unity"),
     ("autodrive-unity-source",), ("reference/autodrive-unity-source/README.md",), ("simulation",)),
)
LANGUAGE = dict(zip(
    "py cpp hpp h c cu cmake txt md yaml yml json sh html css js mjs csv xml launch cs msg srv action".split(),
    ("Python", "C++", "C++", "C", "C", "CUDA", "CMake", "Text", "Markdown", "YAML", "YAML",
     "JSON", "Shell", "HTML", "CSS", "JavaScript", "JavaScript", "CSV", "XML", "XML", "C#", "ROS IDL", "ROS IDL", "ROS IDL"),
))
IGNORED = {".git", ".venv", "__pycache__", "node_modules", "live_runs", "studio-data",
           ".pytest_cache", "bags", "artifacts", "build", "install", "log"}
IGNORED_PREFIXES = ("build-", "install-", "log-", "build_")
MAX_ENTRIES = 40_000
MAX_SCAN_BYTES = 64 * 1024 * 1024
STATS_LIMIT = 2 * TEXT_LIMIT


def _ignored(name: str) -> bool:
    return name in IGNORED or name.startswith(IGNORED_PREFIXES)


def file_language(path: Path) -> str | None:
    return LANGUAGE.get(path.suffix[1:].lower())


def walk_tree(root: Path) -> Iterator[Path]:
    pending = [root]
    budget = MAX_ENTRIES
    while pending and budget:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if not budget:
                        return
                    budget -= 1
                    if _ignored(entry.name):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        yield Path(entry.path)
        except OSError:
            continue


def is_test_file(path: Path) -> bool:
    return "tests" in path.parts[1:-1] or "test" in path.parts[1:-1] or path.name.startswith("test_")


def _test_runner(component: str, folder: str, total: int) -> tuple[str | None, str | None]:
    if not total:
        return None, None
    if component in {"mpc", "localization", "control"}:
        return "colcon", f"colcon test --packages-select {folder}"
    if component == "optimizer":
        return "pytest", "raceline_optimizer/.venv/bin/python -m pytest raceline_optimizer/tests"
    test_dir = {"bridge": "test", "planning": "test", "studio": "tests", "docs": ""}.get(component)
    return ("pytest", f"python3 -m pytest {Path(folder, test_dir)}") if test_dir is not None else (None, None)


def _git(root: Path, *args: str, timeout: float = 3) -> str:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *args], check=True, capture_output=True,
        text=True, errors="replace", timeout=timeout,
    ).stdout


def git_status(root: Path, *, timeout: float = 3) -> dict[str, Any]:
    output = _git(root, "status", "--porcelain=v2", "-z", "--branch", "--untracked-files=normal", timeout=timeout)
    headers: dict[str, str] = {}
    changed = []
    items = iter(output.split("\0"))
    for entry in items:
        if entry.startswith("# branch."):
            key, _, value = entry[9:].partition(" ")
            headers[key] = value
        elif entry.startswith(("1 ", "2 ", "u ", "? ", "! ")):
            kind = entry[0]
            if kind in {"?", "!"}:
                status, path = kind * 2, entry[2:]
            else:
                fields = entry.split(" ", {"1": 8, "2": 9, "u": 10}[kind])
                status, path = fields[1].replace(".", " "), fields[-1]
                if kind == "2":
                    next(items, None)
            if kind != "!" and len(changed) < 50:
                changed.append({"status": status, "path": path})
    oid = headers.get("oid")
    branch = headers.get("head")
    ahead = headers.get("ab", "+0").split()[0]
    return {"branch": branch, "commit": oid if oid != "(initial)" else None, "dirty": bool(changed),
            "ahead": int(ahead[1:]), "changed": changed}


class Repository:
    def __init__(self, root: Path):
        self.root = root
        self._index_lock = threading.Lock()
        self._index: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None
        self._counts: dict[Path, tuple[int, int, int, str | None]] = {}
        self._paths: list[str] | None = None
        self._git_lock = threading.Lock()
        self._git_cache: tuple[float, dict[str, Any]] | None = None

    def refresh(self) -> None:
        with self._index_lock:
            self._index = None
            self._paths = None
        with self._git_lock:
            self._git_cache = None

    def index(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        with self._index_lock:
            if self._index is None:
                self._index = self._scan()
            return self._index

    def _scan(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        stats: dict[str, dict[str, Any]] = {
            component[2]: {"files": 0, "lines_by_language": {}, "tests": 0} for component in COMPONENTS
        }
        docs = []
        counted = set()
        budget = MAX_SCAN_BYTES
        for path in walk_tree(self.root):
            rel = path.relative_to(self.root)
            group, language = rel.parts[0], file_language(path)
            is_doc = language == "Markdown" and group != "reference"
            component = stats.get(group)
            if not (is_doc or component is not None):
                continue
            try:
                info = path.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    continue
                size = info.st_size
                count, heading = 0, None
                if size <= STATS_LIMIT and language and (size <= budget or path in self._counts):
                    count, heading, bytes_read = self._count(path, info, budget)
                    budget -= bytes_read
                    counted.add(path)
            except (OSError, ApiError):
                continue
            if is_doc:
                docs.append({"path": rel.as_posix(), "title": heading or path.stem,
                             "group": group if len(rel.parts) > 1 else "root", "size": size})
            if component is not None and size <= STATS_LIMIT:
                component["files"] += 1
                if is_test_file(rel):
                    component["tests"] += 1
                if count:
                    lines = component["lines_by_language"]
                    lines[language] = lines.get(language, 0) + count

        self._counts = {path: self._counts[path] for path in counted if path in self._counts}
        components = []
        titles = {doc["path"]: doc["title"] for doc in docs}
        for component_id, name, folder, kind, summary, stack, entry, references, links in COMPONENTS:
            counts = stats[folder]
            tests = counts.pop("tests")
            runner, command = _test_runner(component_id, folder, tests)
            components.append({
                "id": component_id, "name": name, "path": folder, "kind": kind, "summary": summary,
                "stack": stack, "entry": [{"label": Path(item).name, "path": f"{folder}/{item}"} for item in entry],
                "docs": [{"title": titles.get(item, Path(item).stem), "path": item} for item in references],
                "stats": counts, "tests": {"files": tests, "runner": runner, "command": command}, "links": links,
            })
        return components, sorted(docs, key=lambda doc: (doc["group"] != "root", doc["path"]))

    def _count(self, path: Path, info: os.stat_result, budget: int) -> tuple[int, str | None, int]:
        stamp = (info.st_mtime_ns, info.st_size)
        cached = self._counts.get(path)
        if cached and cached[:2] == stamp:
            return cached[2], cached[3], 0
        if info.st_size > budget or info.st_size > STATS_LIMIT:
            return 0, None, 0
        with open_file(self.root, path.relative_to(self.root).as_posix()) as (stream, opened):
            if (opened.st_mtime_ns, opened.st_size) != stamp:
                return 0, None, 0
            data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            return 0, None, len(data)
        count = data.count(b"\n") + bool(data and not data.endswith(b"\n"))
        heading = None
        if path.suffix.lower() == ".md":
            match = re.search(rb"^ {0,3}#[ \t]+(.+)$", data, re.MULTILINE)
            if match:
                heading = re.sub(r"\s+#+$", "", match[1].decode(errors="replace").strip())
        self._counts[path] = (*stamp, count, heading)
        return count, heading, len(data)

    def tree(self, rel: str) -> dict[str, Any]:
        entries = []
        with open_directory(self.root, rel) as (fd, path), os.scandir(fd) as children:
            relative = path.relative_to(self.root)
            if any(_ignored(part) for part in (*Path(rel).parts, *relative.parts)):
                raise ApiError(404, "path_not_found", "Path does not exist in the repository tree.")
            for index, child in enumerate(children):
                if index >= MAX_ENTRIES:
                    raise ApiError(413, "directory_too_large", "Directory exceeds the listing limit.")
                if _ignored(child.name):
                    continue
                try:
                    info = child.stat(follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode):
                        item = safe_join(self.root, (relative / child.name).as_posix())
                        if any(_ignored(part) for part in item.relative_to(self.root).parts):
                            continue
                        info = item.stat(follow_symlinks=False)
                except (ApiError, OSError):
                    continue
                if stat.S_ISDIR(info.st_mode):
                    entries.append({"name": child.name, "type": "dir", "size": info.st_size})
                elif stat.S_ISREG(info.st_mode):
                    entry = {"name": child.name, "type": "file", "size": info.st_size}
                    if language := file_language(Path(child.name)):
                        entry["language"] = language
                    entries.append(entry)
        entries.sort(key=lambda item: (item["type"] != "dir", item["name"].casefold(), item["name"]))
        return {"path": Path(rel).as_posix() if rel else "", "entries": entries}

    def file(self, rel: str, *, raw: bool = False) -> dict[str, Any] | Response:
        guessed = mimetypes.guess_type(rel)[0] or "application/octet-stream"
        limit = IMAGE_LIMIT if raw else TEXT_LIMIT
        with open_file(self.root, rel) as (stream, info):
            result: dict[str, Any] = {"path": rel, "size": info.st_size}
            if info.st_size > limit:
                return {**result, "truncated": True}
            data = stream.read(limit + 1)
        if len(data) > limit:
            return {**result, "size": len(data), "truncated": True}
        result["size"] = len(data)
        if raw:
            # Attach non-raster content so repository documents cannot execute on the Studio origin.
            inline = guessed in {"image/png", "image/jpeg", "image/gif", "image/webp", "image/avif", "image/bmp",
                                  "image/x-portable-graymap", "image/x-portable-pixmap", "image/x-portable-bitmap"}
            return (Response(data, guessed) if inline else
                    Response(data, "application/octet-stream", headers={"Content-Disposition": "attachment"}))
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            return {**result, "binary": True}
        if "\0" in content:
            return {**result, "binary": True}
        return {**result, "lines": len(content.splitlines()), "text": content, "language": file_language(Path(rel))}

    def doc(self, rel: str) -> dict[str, Any]:
        """A Markdown file with its heading outline and modification time."""
        if Path(rel).suffix.lower() != ".md":
            raise ApiError(400, "not_markdown", "Open a Markdown file.")
        record = self.file(rel)
        if "text" not in record:
            raise ApiError(415, "unreadable_document", "This document is too large or not text.")
        outline = headings(record["text"])
        modified = datetime.fromtimestamp(safe_join(self.root, rel).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        return {"path": rel, "title": next((item["text"] for item in outline if item["level"] == 1), Path(rel).stem),
                "toc": outline, "text": record["text"], "modified": modified}

    def find_files(self, query: str, limit: int) -> dict[str, Any]:
        """Repository paths containing every word of the query, best name matches first."""
        words = query.lower().split()
        if not words or len(query) > 256 or "\0" in query:
            raise ApiError(400, "invalid_query", "Enter a file name or path fragment of 1–256 characters.")
        if not 1 <= limit <= 100:
            raise ApiError(400, "invalid_limit", "Choose a limit from 1 to 100.")
        with self._index_lock:
            if self._paths is None:
                self._paths = sorted(path.relative_to(self.root).as_posix() for path in walk_tree(self.root))
            paths = self._paths
        ranked = sorted((0 if name.startswith(words[0]) else 1 if words[0] in name else 2, len(path), path)
                        for path in paths if all(word in path.lower() for word in words)
                        for name in (path.rsplit("/", 1)[-1].lower(),))
        return {"query": query, "files": [path for *_, path in ranked[:limit]], "truncated": len(ranked) > limit}

    def git(self) -> dict[str, Any]:
        with self._git_lock:
            if self._git_cache and self._git_cache[0] > time.monotonic():
                return self._git_cache[1]
            try:
                deadline = time.monotonic() + 3
                status = git_status(self.root)
                history = _git(self.root, "log", "-20", "-z", "--format=%H%x00%s%x00%an%x00%aI",
                               timeout=max(0.01, deadline - time.monotonic())) if status["commit"] else ""
            except (OSError, subprocess.SubprocessError) as exc:
                raise ApiError(503, "git_unavailable", "Git repository status is unavailable.") from exc
            fields = history.rstrip("\0").split("\0") if history else []
            status["recent"] = [
                dict(zip(("hash", "subject", "author", "date"), fields[index:index + 4]))
                for index in range(0, len(fields), 4)
            ]
            self._git_cache = (time.monotonic() + 5, status)
            return status

    def search(self, query: str, limit: int) -> dict[str, Any]:
        if not query.strip() or len(query) > 256 or any(char in query for char in "\0\r\n"):
            raise ApiError(400, "invalid_query", "Enter a search term of 1–256 characters on one line.")
        if not 1 <= limit <= 200:
            raise ApiError(400, "invalid_limit", "Choose a limit from 1 to 200.")
        if rg := shutil.which("rg"):
            try:
                results, bounded = self._rg_search(rg, query, limit)
            except OSError:
                results, bounded = self._python_search(query, limit)
        else:
            results, bounded = self._python_search(query, limit)
        return {"query": query, "results": results[:limit], "truncated": bounded or len(results) > limit}

    def _rg_search(self, rg: str, query: str, limit: int) -> tuple[list[dict[str, Any]], bool]:
        argv = [rg, "--no-config", "--json", "--fixed-strings", "--ignore-case", "--max-count", str(limit + 1),
                "--max-filesize", "1M"]
        for pattern in [*sorted(IGNORED), *(prefix + "*" for prefix in IGNORED_PREFIXES)]:
            argv += ["--glob", f"!{pattern}", "--glob", f"!{pattern}/**"]
        results = []
        deadline = time.monotonic() + 3
        with subprocess.Popen([*argv, "--", query, "."], cwd=self.root, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as process, selectors.DefaultSelector() as selector:
            assert process.stdout is not None
            selector.register(process.stdout, selectors.EVENT_READ)
            pending = b""
            received = 0
            try:
                while (remaining := deadline - time.monotonic()) > 0 and selector.select(remaining):
                    block = os.read(process.stdout.fileno(), 65536)
                    if not block:
                        code = process.wait(timeout=max(0.01, remaining))
                        return results, code not in (0, 1)
                    received += len(block)
                    if received > MAX_SCAN_BYTES:
                        break
                    *lines, pending = (pending + block).split(b"\n")
                    for line in lines:
                        event = json.loads(line)
                        if event["type"] != "match":
                            continue
                        data = event["data"]
                        if (path := data["path"].get("text")) and "text" in data["lines"]:
                            results.append({"path": path.removeprefix("./"), "line": data["line_number"],
                                            "text": data["lines"]["text"].rstrip("\r\n")[:500]})
                            if len(results) > limit:
                                return results, True
            except subprocess.TimeoutExpired:
                pass
            finally:
                if process.poll() is None:
                    process.kill()
        return results, True

    def _python_search(self, query: str, limit: int) -> tuple[list[dict[str, Any]], bool]:
        needle = query.casefold()
        results = []
        budget, deadline = MAX_SCAN_BYTES, time.monotonic() + 3
        for path in walk_tree(self.root):
            if budget <= 0 or time.monotonic() >= deadline:
                return results, True
            rel = path.relative_to(self.root).as_posix()
            try:
                if path.stat(follow_symlinks=False).st_size > TEXT_LIMIT:
                    continue
                with open_file(self.root, rel) as (stream, info):
                    if info.st_size > min(TEXT_LIMIT, budget):
                        continue
                    data = stream.read(info.st_size + 1)
                budget -= len(data)
                if b"\0" in data:
                    continue
                text = codecs.decode(data, "utf-8-sig")
            except (ApiError, OSError, UnicodeDecodeError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if needle in line.casefold():
                    results.append({"path": rel, "line": number, "text": line[:500]})
                    if len(results) > limit:
                        return results, True
        return results, False


def _search(app: StudioServer, req: Request) -> dict[str, Any]:
    try:
        limit = int(req.query.get("limit", "50"))
    except ValueError as exc:
        raise ApiError(400, "invalid_limit", "Choose a limit from 1 to 200.") from exc
    return app.repository.search(req.query.get("q", ""), limit)


def _files(app: StudioServer, req: Request) -> dict[str, Any]:
    try:
        limit = int(req.query.get("limit", "20"))
    except ValueError as exc:
        raise ApiError(400, "invalid_limit", "Choose a limit from 1 to 100.") from exc
    return app.repository.find_files(req.query.get("q", ""), limit)


def _component(app: StudioServer, req: Request) -> dict[str, Any]:
    detail = app.components.detail(req.params["id"])
    if detail["id"] not in PARAMETER_COMPONENTS:
        return detail
    profiles = [{key: item[key] for key in ("id", "name", "path", "count")}
                for item in app.params.profiles() if item["component"] == detail["id"]]
    return {**detail, "interfaces": {**detail["interfaces"], **({"profiles": profiles} if profiles else {})}}


def register(router: Router) -> None:
    router.add("GET", "/api/repo/components", lambda app, req: {"root": str(app.repository.root), "components": app.repository.index()[0]})
    router.add("GET", "/api/repo/component/<id>", _component)
    router.add("GET", "/api/repo/tree", lambda app, req: app.repository.tree(req.query.get("path", "")))
    router.add("GET", "/api/repo/file", lambda app, req: app.repository.file(req.query.get("path", "")))
    router.add("GET", "/api/repo/raw", lambda app, req: app.repository.file(req.query.get("path", ""), raw=True))
    router.add("GET", "/api/repo/search", _search)
    router.add("GET", "/api/repo/files", _files)
    router.add("GET", "/api/repo/architecture", lambda app, req: json.loads(ARCHITECTURE.read_text(encoding="utf-8")))
    router.add("GET", "/api/repo/doc", lambda app, req: app.repository.doc(req.query.get("path", "")))
    router.add("GET", "/api/repo/docs", lambda app, req: {"docs": app.repository.index()[1]})
    router.add("GET", "/api/repo/git", lambda app, req: app.repository.git())
