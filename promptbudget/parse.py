"""Turn logged chat requests into ordered, named segments.

Accepted shapes (one JSON object per line):
- OpenAI chat: {"model", "messages": [{"role", "content"}], "tools": [...]}
- Anthropic messages: {"model", "system": str | [blocks], "messages": [...], "tools": [...]}
- Either wrapped as {"request": {...}, "usage": {...}} or with "usage" at top level.

Message content may be a string or a list of {"type": "text", "text": ...} blocks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

TAG = re.compile(r"<([a-zA-Z_][\w-]{0,40})>(.*?)</\1>", re.S)


@dataclass
class Segment:
    section: str      # e.g. "tools", "system", "system/examples", "fewshot", "history", "user"
    text: str
    order: int


@dataclass
class Request:
    index: int
    model: str
    segments: list[Segment]
    usage: dict = field(default_factory=dict)

    @property
    def actual_input(self) -> int | None:
        u = self.usage
        for key in ("input_tokens", "prompt_tokens"):
            if key in u:
                total = int(u[key])
                # Anthropic reports cached tokens separately from input_tokens
                total += int(u.get("cache_read_input_tokens", 0)) + int(u.get("cache_creation_input_tokens", 0))
                return total
        return None


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") in ("text", "input_text") or "text" in block:
                    parts.append(str(block.get("text", "")))
                elif block.get("type") in ("tool_result", "tool_use"):
                    parts.append(json.dumps(block.get("content") or block.get("input"), sort_keys=True))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return json.dumps(content, sort_keys=True)


def split_tagged(section: str, text: str) -> list[tuple[str, str]]:
    """Split a block on XML-style tags so <examples>...</examples> becomes its own section."""
    out, pos = [], 0
    for m in TAG.finditer(text):
        before = text[pos:m.start()]
        if before.strip():
            out.append((section, before))
        out.append((f"{section}/{m.group(1).lower()}", m.group(0)))
        pos = m.end()
    rest = text[pos:]
    if rest.strip() or not out:
        out.append((section, rest))
    return out


def to_request(obj: dict, index: int) -> Request:
    req = obj.get("request", obj)
    usage = obj.get("usage") or req.get("usage") or {}
    raw: list[tuple[str, str]] = []
    if req.get("tools"):
        raw.append(("tools", json.dumps(req["tools"], sort_keys=True)))
    if req.get("system"):
        raw += split_tagged("system", _text(req["system"]))
    msgs = list(req.get("messages") or [])
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    # few-shot = leading alternating user/assistant pairs that appear before the first
    # message which differs between requests; we cannot know that per request, so we
    # tag messages named "example" or before the final turn as history and let the
    # static/dynamic analysis decide which are really constant.
    for i, m in enumerate(msgs):
        role = m.get("role", "user")
        text = _text(m.get("content"))
        if role in ("system", "developer"):
            raw += split_tagged("system", text)
        elif m.get("name") == "example" or m.get("example"):
            raw.append(("fewshot", text))
        elif i == last_user:
            raw += split_tagged("user", text)
        else:
            raw.append(("history", text))
    segs = [Segment(s, t, n) for n, (s, t) in enumerate(raw)]
    return Request(index, str(req.get("model", "unknown")), segs, usage)


def read_requests(path: str | Path) -> list[Request]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            out.append(to_request(json.loads(line), n))
    return out
