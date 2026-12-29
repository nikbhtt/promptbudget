"""Static/dynamic analysis, prefix-cache simulation and savings estimate."""

from __future__ import annotations

import hashlib
import re
from collections import Counter as Tally
from collections import defaultdict
from dataclasses import dataclass, field

from .parse import Request
from .tokens import Counter, calibrate

PARA_SPLIT = re.compile(r"\n\s*\n")


@dataclass
class Unit:
    section: str
    text: str
    tokens: float
    key: str


@dataclass
class Settings:
    static_share: float = 0.8       # a unit is static if it appears in >= this share of requests
    min_cache_tokens: int = 1024    # providers only cache prefixes at least this long
    price_per_mtok: float = 3.0     # input price, USD per million tokens
    cache_read: float = 0.10        # cached-read price as a multiple of input price
    cache_write: float = 1.25       # cache-write price as a multiple of input price
    fewshot_share: float = 0.25     # flag few-shot blocks above this share of the prompt
    requests_per_month: int | None = None


@dataclass
class Profile:
    n: int
    method: str
    scale: float
    sections: dict
    static_tokens: float
    dynamic_tokens: float
    boilerplate: list
    duplicates: list
    fewshot: dict
    order_issues: list
    cache: dict
    cost: dict
    late_static_tokens: float = 0.0
    duplicate_tokens: float = 0.0
    findings: list = field(default_factory=list)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def units_for(req: Request, count: Counter) -> list[Unit]:
    out = []
    for seg in req.segments:
        parts = [seg.text] if seg.section == "tools" else [p for p in PARA_SPLIT.split(seg.text) if p.strip()]
        for p in parts:
            norm = _norm(p)
            key = hashlib.sha1(norm.encode()).hexdigest()[:16]
            out.append(Unit(seg.section, p, count(p), key))
    return out


def _common_prefix(a: list[Unit], b: list[Unit]) -> float:
    tok = 0.0
    for x, y in zip(a, b):
        if x.key != y.key:
            break
        tok += x.tokens
    return tok


def _simulate(seqs: list[list[Unit]], static: set[str], s: Settings) -> dict:
    """Replay requests in order against a single warm prefix cache."""
    read = write = uncached = 0.0
    prev: list[Unit] | None = None
    for units in seqs:
        total = sum(u.tokens for u in units)
        hit = _common_prefix(prev, units) if prev else 0.0
        if hit < s.min_cache_tokens:
            hit = 0.0
        lead = 0.0
        for u in units:
            if u.key not in static:
                break
            lead += u.tokens
        new_write = max(0.0, lead - hit) if lead >= s.min_cache_tokens else 0.0
        read += hit
        write += new_write
        uncached += total - hit - new_write
        prev = units
    total = read + write + uncached
    return {"cached_read": read, "cache_write": write, "uncached": uncached, "total": total,
            "hit_rate": read / total if total else 0.0}


def _cost(sim: dict, s: Settings) -> float:
    p = s.price_per_mtok / 1e6
    return sim["uncached"] * p + sim["cached_read"] * p * s.cache_read + sim["cache_write"] * p * s.cache_write


def profile(requests: list[Request], s: Settings | None = None, use_tiktoken: bool = True) -> Profile:
    s = s or Settings()
    if not requests:
        raise ValueError("no requests in log")
    count = Counter(use_tiktoken=use_tiktoken)
    seqs = [units_for(r, count) for r in requests]

    pairs = [(sum(u.tokens for u in seq), r.actual_input) for seq, r in zip(seqs, requests) if r.actual_input]
    scale = calibrate(pairs) if pairs else 1.0
    if abs(scale - 1.0) > 1e-9:
        for seq in seqs:
            for u in seq:
                u.tokens *= scale

    n = len(seqs)
    presence = Tally()
    for seq in seqs:
        presence.update({u.key for u in seq})
    static = {k for k, c in presence.items() if c / n >= s.static_share}

    sections: dict[str, dict] = defaultdict(lambda: {"tokens": 0.0, "static": 0.0})
    for seq in seqs:
        for u in seq:
            sections[u.section]["tokens"] += u.tokens
            if u.key in static:
                sections[u.section]["static"] += u.tokens
    total_tokens = sum(v["tokens"] for v in sections.values())
    sec_out = {
        k: {"avg_tokens": v["tokens"] / n, "share": v["tokens"] / total_tokens if total_tokens else 0.0,
            "static_share": v["static"] / v["tokens"] if v["tokens"] else 0.0}
        for k, v in sorted(sections.items(), key=lambda kv: -kv[1]["tokens"])
    }
    static_tokens = sum(v["static"] for v in sections.values()) / n
    dynamic_tokens = total_tokens / n - static_tokens

    # boilerplate: static units ranked by tokens they cost across the log
    first_seen: dict[str, Unit] = {}
    for seq in seqs:
        for u in seq:
            first_seen.setdefault(u.key, u)
    boiler = sorted(
        ({"section": first_seen[k].section, "tokens": first_seen[k].tokens, "in_requests": presence[k] / n,
          "preview": _norm(first_seen[k].text)[:80]} for k in static),
        key=lambda b: -b["tokens"])[:10]

    # paragraphs repeated inside the same request
    dup_tally: dict[str, list] = {}
    for seq in seqs:
        seen = Tally(u.key for u in seq if u.tokens >= 20)
        for u in seq:
            if seen[u.key] > 1:
                d = dup_tally.setdefault(u.key, [u, 0.0, 0])
                d[1] += u.tokens * (seen[u.key] - 1) / seen[u.key]
                d[2] += 1
    dup_all = sorted(
        ({"section": u.section, "wasted_tokens_per_request": w / n, "preview": _norm(u.text)[:80]}
         for u, w, _ in dup_tally.values()), key=lambda d: -d["wasted_tokens_per_request"])
    duplicates = dup_all[:10]

    # few-shot weight
    few = sum(v["tokens"] for k, v in sections.items() if k == "fewshot" or k.endswith("/examples") or k.endswith("/example"))
    few_share = few / total_tokens if total_tokens else 0.0
    fewshot = {"avg_tokens": few / n, "share": few_share, "oversized": few_share > s.fewshot_share,
               "trim_to_target_tokens": max(0.0, few / n - s.fewshot_share * total_tokens / n)}

    # ordering: static units that sit after the first dynamic unit cannot be cached
    late: dict[str, list] = {}
    for seq in seqs:
        dyn_seen = False
        for u in seq:
            if u.key not in static:
                dyn_seen = True
            elif dyn_seen:
                e = late.setdefault(u.key, [u, 0])
                e[1] += 1
    order_all = sorted(
        ({"section": u.section, "tokens": u.tokens, "in_requests": c / n, "preview": _norm(u.text)[:80]}
         for u, c in late.values()), key=lambda o: -o["tokens"] * o["in_requests"])
    late_tokens = sum(o["tokens"] * o["in_requests"] for o in order_all)
    order_issues = order_all[:10]

    now = _simulate(seqs, static, s)
    rank = {k: i for i, k in enumerate(first_seen)}
    reordered = [sorted([u for u in seq if u.key in static], key=lambda u: rank[u.key]) +
                 [u for u in seq if u.key not in static] for seq in seqs]
    ideal = _simulate(reordered, static, s)
    no_cache = {"cached_read": 0.0, "cache_write": 0.0, "uncached": now["total"], "total": now["total"], "hit_rate": 0.0}

    per_req = {k: _cost(v, s) / n for k, v in (("no_cache", no_cache), ("current_order", now), ("static_first", ideal))}
    dup_tokens = sum(d["wasted_tokens_per_request"] for d in dup_all)
    trim_tokens = dup_tokens + fewshot["trim_to_target_tokens"]
    per_req["static_first_and_trimmed"] = max(0.0, per_req["static_first"] - trim_tokens * s.price_per_mtok / 1e6)
    monthly = s.requests_per_month
    cost = {"per_request_usd": per_req, "trim_tokens_per_request": trim_tokens,
            "per_month_usd": {k: v * monthly for k, v in per_req.items()} if monthly else None,
            "assumptions": {"price_per_mtok": s.price_per_mtok, "cache_read": s.cache_read,
                            "cache_write": s.cache_write, "min_cache_tokens": s.min_cache_tokens}}

    prof = Profile(n, count.method + (f" x{scale:.2f} calibrated" if pairs else ""), scale, sec_out,
                   static_tokens, dynamic_tokens, boiler, duplicates, fewshot, order_issues,
                   {"current_order": now, "static_first": ideal}, cost, late_tokens, dup_tokens)
    prof.findings = _findings(prof, s)
    return prof


def _findings(p: Profile, s: Settings) -> list[dict]:
    f = []
    avg = p.static_tokens + p.dynamic_tokens
    if p.order_issues:
        moved = p.late_static_tokens
        f.append({"code": "PB01", "level": "high" if moved > s.min_cache_tokens / 2 else "medium",
                  "message": f"{moved:,.0f} static tokens per request sit after dynamic content and can never be cached; move them before the first changing part"})
    gain = p.cache["static_first"]["hit_rate"] - p.cache["current_order"]["hit_rate"]
    if gain > 0.05:
        f.append({"code": "PB02", "level": "high", "message": f"reordering static content first raises cache hit rate from {p.cache['current_order']['hit_rate']:.0%} to {p.cache['static_first']['hit_rate']:.0%}"})
    if p.static_tokens < s.min_cache_tokens <= avg:
        f.append({"code": "PB03", "level": "info", "message": f"only {p.static_tokens:,.0f} static tokens per request, below the {s.min_cache_tokens}-token minimum cacheable prefix"})
    if p.fewshot["oversized"]:
        f.append({"code": "PB04", "level": "medium", "message": f"few-shot examples are {p.fewshot['share']:.0%} of input tokens (target {s.fewshot_share:.0%}); trim about {p.fewshot['trim_to_target_tokens']:,.0f} tokens per request"})
    if p.duplicates:
        w = p.duplicate_tokens
        f.append({"code": "PB05", "level": "medium", "message": f"{w:,.0f} tokens per request are paragraphs repeated inside the same prompt"})
    tools = p.sections.get("tools")
    if tools and tools["share"] > 0.3:
        f.append({"code": "PB06", "level": "medium", "message": f"tool schemas are {tools['share']:.0%} of input; send only the tools each route needs"})
    return f
