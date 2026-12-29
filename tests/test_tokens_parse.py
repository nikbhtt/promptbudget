import json

from promptbudget.parse import split_tagged, to_request
from promptbudget.tokens import Counter, calibrate, estimate


def test_estimate_is_close_to_four_chars_per_token_on_prose():
    text = "Refunds are processed within seven business days after the returned item is inspected. " * 20
    est = estimate(text)
    assert 0.6 < est / (len(text) / 4) < 1.6


def test_estimate_counts_punctuation_and_numbers():
    assert estimate("a, b; c!") == 6
    assert estimate("123456") == 2


def test_calibrate_ratio_of_sums_and_ignores_missing():
    assert calibrate([(100, 120), (300, 360), (0, 50)]) == 1.2
    assert calibrate([]) == 1.0
    assert Counter(scale=2.0, use_tiktoken=False)("hello world") == 4.0


def test_split_tagged_extracts_xml_sections():
    parts = split_tagged("system", "Intro text\n<examples>one\ntwo</examples>\nTail")
    assert [p[0] for p in parts] == ["system", "system/examples", "system"]


def test_openai_and_anthropic_shapes():
    oa = to_request({"model": "m", "tools": [{"name": "t"}], "messages": [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"}, {"role": "user", "content": [{"type": "text", "text": "q"}]}]}, 0)
    assert [s.section for s in oa.segments] == ["tools", "system", "history", "history", "user"]
    an = to_request({"request": {"model": "m", "system": [{"type": "text", "text": "sys"}],
                                 "messages": [{"role": "user", "content": "q"}]},
                     "usage": {"input_tokens": 10, "cache_read_input_tokens": 90}}, 1)
    assert [s.section for s in an.segments] == ["system", "user"]
    assert an.actual_input == 100


def test_example_marked_messages_are_fewshot():
    r = to_request({"messages": [{"role": "user", "name": "example", "content": "ex q"},
                                 {"role": "assistant", "name": "example", "content": "ex a"},
                                 {"role": "user", "content": "real"}]}, 0)
    assert [s.section for s in r.segments] == ["fewshot", "fewshot", "user"]
