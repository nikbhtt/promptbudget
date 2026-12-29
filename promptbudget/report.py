"""Text, Markdown and JSON reports."""

from __future__ import annotations

import json
from dataclasses import asdict

from .analyze import Profile


def _usd(x: float) -> str:
    return f"${x:,.4f}" if x < 1 else f"${x:,.2f}"


def to_text(p: Profile) -> str:
    avg = p.static_tokens + p.dynamic_tokens
    c = p.cost["per_request_usd"]
    lines = [f"promptbudget: {p.n} requests, {avg:,.0f} input tokens per request ({p.method})",
             f"  static {p.static_tokens:,.0f} / dynamic {p.dynamic_tokens:,.0f} tokens per request", "", "Sections:"]
    for name, s in p.sections.items():
        lines.append(f"  {name:22} {s['avg_tokens']:>9,.0f} tok  {s['share']:>5.0%} of input  {s['static_share']:>5.0%} static")
    lines += ["", "Prefix cache (replayed in log order):",
              f"  current order   hit rate {p.cache['current_order']['hit_rate']:>5.0%}",
              f"  static first    hit rate {p.cache['static_first']['hit_rate']:>5.0%}", "",
              "Cost per request:"]
    for k in ("no_cache", "current_order", "static_first", "static_first_and_trimmed"):
        lines.append(f"  {k:26} {_usd(c[k])}")
    if p.cost["per_month_usd"]:
        m = p.cost["per_month_usd"]
        lines.append(f"  per month: {_usd(m['current_order'])} now -> {_usd(m['static_first_and_trimmed'])} after fixes")
    if p.findings:
        lines += ["", "Findings:"] + [f"  [{f['level']:6}] {f['code']} {f['message']}" for f in p.findings]
    if p.order_issues:
        lines += ["", "Static blocks placed after dynamic content:"]
        lines += [f"  {o['section']:16} {o['tokens']:>7,.0f} tok in {o['in_requests']:.0%}  \"{o['preview']}\"" for o in p.order_issues[:5]]
    if p.duplicates:
        lines += ["", "Repeated inside one prompt:"]
        lines += [f"  {d['section']:16} {d['wasted_tokens_per_request']:>7,.0f} tok/req  \"{d['preview']}\"" for d in p.duplicates[:5]]
    return "\n".join(lines) + "\n"


def to_markdown(p: Profile) -> str:
    avg = p.static_tokens + p.dynamic_tokens
    c = p.cost["per_request_usd"]
    md = ["# Prompt token budget", "", f"{p.n} requests, **{avg:,.0f}** input tokens per request ({p.method}).", "",
          "| Section | Avg tokens | Share | Static |", "|---|---:|---:|---:|"]
    md += [f"| {k} | {s['avg_tokens']:,.0f} | {s['share']:.0%} | {s['static_share']:.0%} |" for k, s in p.sections.items()]
    md += ["", "| Scenario | Cache hit rate | Cost / request |", "|---|---:|---:|",
           f"| No caching | 0% | {_usd(c['no_cache'])} |",
           f"| Current order | {p.cache['current_order']['hit_rate']:.0%} | {_usd(c['current_order'])} |",
           f"| Static content first | {p.cache['static_first']['hit_rate']:.0%} | {_usd(c['static_first'])} |",
           f"| Static first + trimmed | | {_usd(c['static_first_and_trimmed'])} |"]
    if p.findings:
        md += ["", "## Findings", ""] + [f"- **{f['code']}** ({f['level']}): {f['message']}" for f in p.findings]
    a = p.cost["assumptions"]
    md += ["", f"Assumptions: ${a['price_per_mtok']}/Mtok input, cache read x{a['cache_read']}, cache write x{a['cache_write']}, minimum cacheable prefix {a['min_cache_tokens']} tokens."]
    return "\n".join(md) + "\n"


def to_json(p: Profile) -> str:
    return json.dumps(asdict(p), indent=2)
