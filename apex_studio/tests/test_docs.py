from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from apex_studio.api import register_all
from apex_studio.api.repo import Repository
from apex_studio.docs import headings, slug
from apex_studio.paths import REPO, ApiError
from apex_studio.server import Router
from apex_studio.tests.test_server import local_request

SAMPLE = """# Runtime `architecture`

## Packages and launch
```bash
# not a heading
## nor this
```
## Topic policy ##
### See [localization](localization.md)
## Topic policy
~~~
## hidden
~~~
## Topic policy
#hashtag is no heading
## 100% Ünicode & more
"""


def test_headings_follow_github_anchors_and_skip_fenced_code():
    assert headings(SAMPLE) == [
        {"level": 1, "text": "Runtime architecture", "anchor": "runtime-architecture"},
        {"level": 2, "text": "Packages and launch", "anchor": "packages-and-launch"},
        {"level": 2, "text": "Topic policy", "anchor": "topic-policy"},
        {"level": 3, "text": "See localization", "anchor": "see-localization"},
        {"level": 2, "text": "Topic policy", "anchor": "topic-policy-1"},
        {"level": 2, "text": "Topic policy", "anchor": "topic-policy-2"},
        {"level": 2, "text": "100% Ünicode & more", "anchor": "100-ünicode--more"},
    ]
    assert slug("Problem formulation") == "problem-formulation" and headings("") == []


def test_anchor_links_between_repository_documents_resolve_against_the_outline():
    repository = Repository(REPO)
    link = re.compile(r"\]\(([^)\s#]+\.md)?#([^)\s]+)\)")
    checked = 0
    for item in repository.index()[1]:
        for target, anchor in link.findall(repository.file(item["path"])["text"]):
            document = (REPO / item["path"]).parent / target if target else REPO / item["path"]
            if document.is_file():
                checked += 1
                assert anchor in {entry["anchor"] for entry in headings(document.read_text(encoding="utf-8-sig"))}, (item["path"], target, anchor)
    assert checked >= 5


def test_doc_endpoint_returns_title_outline_and_text(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/guide.md").write_text("intro\n\n# Guide\n\n## Steps\n")
    (tmp_path / "docs/notes.md").write_text("## only sections\n")
    (tmp_path / "docs/data.txt").write_text("# no\n")
    (tmp_path / "docs/blob.md").write_bytes(b"\xff\xfe\x00\x00")
    repository = Repository(tmp_path)
    router = Router()
    register_all(router)
    app = SimpleNamespace(repository=repository, router=router, server_port=8700, token="x", web=tmp_path, workspace=tmp_path)
    status, _, payload = local_request(app, "GET", "/api/repo/doc?path=docs/guide.md")
    body = json.loads(payload)
    assert status == 200 and body["title"] == "Guide" and [entry["anchor"] for entry in body["toc"]] == ["guide", "steps"]
    assert body["text"].startswith("intro") and len(body["modified"]) == 16
    assert json.loads(local_request(app, "GET", "/api/repo/doc?path=docs/notes.md")[2])["title"] == "notes"
    for path, code in [("docs/data.txt", 400), ("docs/blob.md", 415), ("docs/missing.md", 404), ("../escape.md", 400), ("", 400)]:
        assert local_request(app, "GET", f"/api/repo/doc?path={path}")[0] == code, path
    with pytest.raises(ApiError):
        repository.doc("docs/data.txt")


def test_architecture_graph_matches_the_runtime_architecture_document():
    from apex_studio.api.repo import ARCHITECTURE, COMPONENTS

    graph = json.loads(ARCHITECTURE.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert len(nodes) == len(graph["nodes"]) and {node["lane"] for node in nodes.values()} <= {lane["id"] for lane in graph["lanes"]}
    assert {node["component"] for node in nodes.values()} - {None} <= {component[0] for component in COMPONENTS}
    for edge in graph["edges"]:
        assert edge["from"] in nodes and edge["to"] in nodes and edge["topic"] and edge["label"]
    table = [line for line in (REPO / "docs/architecture.md").read_text().splitlines() if line.startswith("| `")]
    documented_nodes = {re.match(r"\| `([^`]+)`", line).group(1) for line in table}
    documented_topics = {topic for line in table for topic in re.findall(r"`(/[^`\s;]+)`", line)}
    assert documented_nodes == {node["ros_node"] for node in nodes.values() if node["ros_node"]}
    graph_topics = {topic for node in nodes.values() for topic in (*node["topics_in"], *node["topics_out"])}
    assert documented_topics <= graph_topics
    assert all(not edge["from"] == edge["to"] for edge in graph["edges"])
