"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .analyze import Settings, profile
from .parse import read_requests
from .report import to_json, to_markdown, to_text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="promptbudget", description="Profile LLM prompt tokens by section and estimate prefix-caching and trimming savings.")
    ap.add_argument("log", help="JSONL file of logged chat requests (OpenAI or Anthropic shape)")
    ap.add_argument("--static-share", type=float, default=0.8, help="share of requests a paragraph must appear in to count as static (default 0.8)")
    ap.add_argument("--min-cache-tokens", type=int, default=1024)
    ap.add_argument("--price", type=float, default=3.0, help="input price in USD per million tokens (default 3.0)")
    ap.add_argument("--cache-read", type=float, default=0.10, help="cached read price as a multiple of input price (default 0.10)")
    ap.add_argument("--cache-write", type=float, default=1.25, help="cache write price as a multiple of input price (default 1.25; use 1.0 for providers that do not charge for writes)")
    ap.add_argument("--fewshot-share", type=float, default=0.25)
    ap.add_argument("--per-month", type=int, help="requests per month, to print monthly cost")
    ap.add_argument("--no-tiktoken", action="store_true", help="use the built-in estimate even if tiktoken is installed")
    ap.add_argument("--json", metavar="FILE")
    ap.add_argument("--md", metavar="FILE")
    ap.add_argument("--fail-on-hit-rate-gain", type=float, metavar="X", help="exit 1 if reordering would raise the hit rate by more than X (0-1)")
    ap.add_argument("--version", action="version", version=f"promptbudget {__version__}")
    a = ap.parse_args(argv)
    try:
        reqs = read_requests(a.log)
        p = profile(reqs, Settings(a.static_share, a.min_cache_tokens, a.price, a.cache_read, a.cache_write, a.fewshot_share, a.per_month), use_tiktoken=not a.no_tiktoken)
    except (OSError, ValueError) as exc:
        print(f"promptbudget: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(to_text(p))
    if a.json:
        Path(a.json).write_text(to_json(p), encoding="utf-8")
    if a.md:
        Path(a.md).write_text(to_markdown(p), encoding="utf-8")
    if a.fail_on_hit_rate_gain is not None:
        gain = p.cache["static_first"]["hit_rate"] - p.cache["current_order"]["hit_rate"]
        if gain > a.fail_on_hit_rate_gain:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
