# promptbudget

[![CI](https://github.com/nikbhtt/promptbudget/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/promptbudget/actions/workflows/ci.yml)

Find out where your LLM input tokens go, and how much you would save by reordering prompts for prefix caching and trimming the waste.

Most LLM bills are input tokens, and most of those are the same text sent again and again: system prompts, policies, tool schemas, few-shot examples. Providers discount repeated prefixes heavily, but only when the repeated part comes *first*. A single changing line at the top, such as `Today is 2026-12-29` or `Customer tier: pro`, breaks the prefix, and everything after it is billed at full price on every call. promptbudget reads your request logs and shows that directly.

## What it does

- **Tokens by section**: tools, system prompt, `<tagged>` blocks inside it (`system/examples`, `system/context`, ...), few-shot turns, history and the final user turn, each with its average size and how much of it never changes.
- **Static vs dynamic**: each paragraph is fingerprinted across all requests; a paragraph present in at least 80% of them (`--static-share`) counts as static.
- **Prefix-cache replay**: requests are replayed in log order against a warm cache, once as logged and once with static content moved first, giving the hit rate for both.
- **Cost**: per request (and per month with `--per-month`) for no caching, current order, static-first, and static-first plus trimming. Prices are flags, not hard-coded.
- **Findings**:

| Code | Meaning |
|---|---|
| PB01 | static tokens placed after dynamic content, so they can never be cached |
| PB02 | moving static content first would raise the cache hit rate noticeably |
| PB03 | the static part is below the minimum cacheable prefix (`--min-cache-tokens`, default 1024) |
| PB04 | few-shot examples take more than `--fewshot-share` (default 25%) of the prompt |
| PB05 | the same paragraph is sent twice inside one request |
| PB06 | tool schemas are more than 30% of input |

## Usage

```bash
pip install "git+https://github.com/nikbhtt/promptbudget"            # no dependencies
pip install "promptbudget[tiktoken] @ git+https://github.com/nikbhtt/promptbudget"  # exact o200k counts
promptbudget requests.jsonl --per-month 300000 --md report.md --json report.json
```

Input is JSONL, one request per line, in OpenAI chat shape (`messages`, `tools`) or Anthropic shape (`system`, `messages`, `tools`), optionally wrapped as `{"request": {...}, "usage": {...}}`. When `usage` is present (`prompt_tokens`, or `input_tokens` plus `cache_read_input_tokens` / `cache_creation_input_tokens`), token estimates are rescaled to match what the provider actually billed.

Pricing flags: `--price` (USD per million input tokens, default 3.0), `--cache-read` (cached read as a multiple of input price, default 0.10) and `--cache-write` (default 1.25; pass 1.0 for providers that do not charge extra to write the cache). Check your provider's current price sheet and set these; the defaults are only placeholders.

`--fail-on-hit-rate-gain 0.2` exits 1 when reordering would gain more than 20 points of hit rate, so a prompt change that breaks caching can fail CI.

## Sample run

`examples/make_log.py` writes 200 synthetic support-bot requests with the classic mistake: a per-request date/tier line at the top of the system prompt, ahead of 12 fixed policy paragraphs, a fixed `<examples>` block, tool schemas, and the answer-format paragraph repeated in the user turn.

```text
$ promptbudget examples/out/requests.jsonl --per-month 300000 --no-tiktoken
promptbudget: 200 requests, 3,043 input tokens per request (regex estimate)
  static 3,012 / dynamic 31 tokens per request

Sections:
  system                     2,096 tok    69% of input    99% static
  tools                        502 tok    16% of input   100% static
  system/examples              387 tok    13% of input   100% static
  user                          58 tok     2% of input    82% static

Prefix cache (replayed in log order):
  current order   hit rate    0%
  static first    hit rate   98%

Cost per request:
  no_cache                   $0.0091
  current_order              $0.0091
  static_first               $0.0010
  static_first_and_trimmed   $0.0009
  per month: $2,738.96 now -> $271.63 after fixes

Findings:
  [high  ] PB01 2,510 static tokens per request sit after dynamic content and can never be cached; move them before the first changing part
  [high  ] PB02 reordering static content first raises cache hit rate from 0% to 98%
  [medium] PB05 48 tokens per request are paragraphs repeated inside the same prompt
```

The fix here is one edit: move the date/tier line to the end of the system prompt (or into the user turn) and delete the repeated format paragraph. The monthly figure depends entirely on the price flags you pass.

## How the numbers are built

- Token counts use tiktoken (`o200k_base`) when installed, otherwise a regex estimate that tracks BPE tokenizers within roughly 10-15% on English and JSON. Logged usage, when present, recalibrates either one.
- The cache replay assumes one warm cache and that consecutive requests arrive within the provider's cache lifetime. Real traffic spread across many prompt templates or long idle gaps will hit less; split the log per route for a tighter estimate.
- "Static first" moves static paragraphs to the front while keeping their relative order. It is an upper bound on what reordering can achieve; check that the model still behaves the same after you restructure the prompt.
- Prompt text is only read locally and never printed in full; reports show 80-character previews.

## Development

```bash
pip install -e ".[dev]"
pytest -q   # 15 tests
```

MIT licence.
