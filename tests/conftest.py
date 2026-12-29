import json

import pytest


def big(word: str, n: int = 400) -> str:
    return " ".join(f"{word}{i % 7}" for i in range(n))


@pytest.fixture
def write_log(tmp_path):
    def _write(objs, name="log.jsonl"):
        p = tmp_path / name
        p.write_text("\n".join(json.dumps(o) for o in objs) + "\n", encoding="utf-8")
        return p
    return _write
