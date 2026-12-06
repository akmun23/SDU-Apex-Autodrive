"""Markdown outlines: headings with GitHub-style anchors, skipping fenced code."""

from __future__ import annotations

import re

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
