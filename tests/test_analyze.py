import subprocess
import sys
from pathlib import Path

import pytest

from conftest import big
from promptbudget.analyze import Settings, profile
from promptbudget.parse import read_requests, to_request

STATIC = big("policy", 1500)


def req(system, user, usage=None):
    o = {"request": {"model": "m", "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}}
    if usage:
        o["usage"] = usage
    return o


def reqs(objs):
    return [to_request(o, i) for i, o in enumerate(objs)]


def test_dynamic_header_before_static_kills_cache():
    bad = reqs([req(f"Date {i}\n\n{STATIC}", f"q{i}") for i in range(20)])
    good = reqs([req(f"{STATIC}\n\nDate {i}", f"q{i}") for i in range(20)])
    pb, pg = profile(bad, use_tiktoken=False), profile(good, use_tiktoken=False)
    assert pb.cache["current_order"]["hit_rate"] < 0.05
    assert pg.cache["current_order"]["hit_rate"] > 0.85
    assert pb.cache["static_first"]["hit_rate"] > 0.85
    assert {f["code"] for f in pb.findings} >= {"PB01", "PB02"}
    assert "PB01" not in {f["code"] for f in pg.findings}


def test_static_threshold_controls_classification():
    # paragraph present in 70% of requests: static at 0.6, dynamic at 0.8
    objs = [req(f"{STATIC}\n\nshared note here" if i < 7 else STATIC, f"q{i}") for i in range(10)]
    lo = profile(reqs(objs), Settings(static_share=0.6), use_tiktoken=False)
    hi = profile(reqs(objs), Settings(static_share=0.8), use_tiktoken=False)
    assert lo.static_tokens > hi.static_tokens


def test_short_prefix_below_minimum_is_not_cached():
    small = "short fixed instructions"
    p = profile(reqs([req(small, f"q{i}") for i in range(10)]), use_tiktoken=False)
    assert p.cache["current_order"]["hit_rate"] == 0.0


def test_duplicate_paragraph_detected_across_sections():
    fmt = big("format", 60)
    p = profile(reqs([req(f"{STATIC}\n\n{fmt}", f"question {i}\n\n{fmt}") for i in range(10)]), use_tiktoken=False)
    assert p.duplicate_tokens > 20
    assert any(f["code"] == "PB05" for f in p.findings)


def test_oversized_fewshot_flagged():
    ex = "<examples>" + big("example", 900) + "</examples>"
    p = profile(reqs([req(f"{big('intro', 200)}\n\n{ex}", f"q{i}") for i in range(5)]), use_tiktoken=False)
    assert p.fewshot["oversized"] and p.fewshot["trim_to_target_tokens"] > 0
    assert any(f["code"] == "PB04" for f in p.findings)


def test_calibration_uses_logged_usage():
    objs = [req(STATIC, f"q{i}") for i in range(5)]
    raw = profile(reqs(objs), use_tiktoken=False)
    est = raw.static_tokens + raw.dynamic_tokens
    objs2 = [req(STATIC, f"q{i}", {"prompt_tokens": int(est * 1.5)}) for i in range(5)]
    cal = profile(reqs(objs2), use_tiktoken=False)
    assert cal.scale == pytest.approx(1.5, rel=0.02)
    assert "calibrated" in cal.method


def test_costs_ordering_and_monthly():
    objs = [req(f"Date {i}\n\n{STATIC}", f"q{i}") for i in range(20)]
    p = profile(reqs(objs), Settings(requests_per_month=1000), use_tiktoken=False)
    c = p.cost["per_request_usd"]
    assert c["static_first"] < c["current_order"] <= c["no_cache"] + 1e-12
    assert p.cost["per_month_usd"]["current_order"] == pytest.approx(c["current_order"] * 1000)


def test_empty_log_rejected():
    with pytest.raises(ValueError):
        profile([], use_tiktoken=False)


def test_cli_end_to_end(tmp_path):
    root = Path(__file__).resolve().parents[1]
    log = tmp_path / "r.jsonl"
    subprocess.run([sys.executable, str(root / "examples" / "make_log.py"), str(log)], check=True)
    out = subprocess.run([sys.executable, "-m", "promptbudget.cli", str(log), "--no-tiktoken", "--md", str(tmp_path / "r.md"),
                          "--json", str(tmp_path / "r.json"), "--fail-on-hit-rate-gain", "0.5"], capture_output=True, text=True, cwd=root)
    assert out.returncode == 1, out.stderr
    assert "PB01" in out.stdout and (tmp_path / "r.md").read_text().startswith("# Prompt token budget")
    p = profile(read_requests(log), use_tiktoken=False)
    assert p.n == 200 and p.cache["static_first"]["hit_rate"] > 0.9
