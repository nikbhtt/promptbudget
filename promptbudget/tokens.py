"""Token counting.

Uses tiktoken when it is installed. Otherwise falls back to a regex estimate
(words, numbers and punctuation runs, with long words split every 4 chars),
which tracks BPE tokenizers within roughly 10-15% on English prose and JSON.
When logs carry real usage numbers, `calibrate` rescales the estimate.
"""

from __future__ import annotations

import re

_PIECE = re.compile(r"\s+|[A-Za-z]+|\d{1,3}|[^\sA-Za-z\d]")

try:  # pragma: no cover - depends on the environment
    import tiktoken

    _ENC = tiktoken.get_encoding("o200k_base")
except Exception:  # pragma: no cover
    _ENC = None


def estimate(text: str) -> int:
    n = 0
    for m in _PIECE.finditer(text):
        piece = m.group(0)
        if piece.isspace():
            n += 1 if "\n" in piece and len(piece) > 1 else 0
        elif piece.isalpha():
            n += max(1, (len(piece) + 3) // 4) if len(piece) > 6 else 1
        else:
            n += 1
    return n


class Counter:
    def __init__(self, scale: float = 1.0, use_tiktoken: bool = True):
        self.scale = scale
        self.exact = bool(_ENC) and use_tiktoken

    def __call__(self, text: str) -> float:
        if not text:
            return 0.0
        raw = len(_ENC.encode(text)) if self.exact else estimate(text)
        return raw * self.scale

    @property
    def method(self) -> str:
        return "tiktoken o200k_base" if self.exact else "regex estimate"


def calibrate(pairs: list[tuple[float, int]]) -> float:
    """Return a scale so estimated totals match the logged input_tokens.

    pairs are (estimated_tokens, actual_tokens). Uses the ratio of sums,
    which is robust to a few short outlier requests.
    """
    est = sum(e for e, a in pairs if e > 0 and a > 0)
    act = sum(a for e, a in pairs if e > 0 and a > 0)
    if est <= 0 or act <= 0:
        return 1.0
    return act / est
