import json
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from redis import ConnectionError

from recall.api import Engine
from recall.evidence import verified_quote
from recall.ranking import Catalog, codes, top, words
from recall.source import atomic, check, normalize
from recall.train import aggregate, batches


@pytest.fixture(scope="module")
def engine():
    return Engine()


def test_ingest(tmp_path):
    x = dict(
        RecallNumber="25338",
        URL="hhttps://www.cpsc.gov/Recalls/2025/Example",
        Images=[],
        Products=[{"Name": "Power bank"}],
        RecallDate="2025-07-01",
        Description="Model A1263",
    )
    rows, _, _, bad, repairs = normalize([x, x, x | {"RecallDate": "2030-01-01"}, {}])
    assert len(rows) == 1 and len(bad) == 3 and repairs[0] == "25338"
    assert rows[0]["url"].startswith("https://")
    dest = tmp_path / "test.json"
    for value in [b"old", b"latest"]:
        atomic(dest, value)
    assert dest.read_bytes() == b"latest"


@pytest.mark.parametrize(
    "url",
    [
        "http://www.cpsc.gov/Recalls/1",
        "https://www.cpsc.gov.example/Recalls/1",
        "https://www.cpsc.gov/img",
    ],
)
def test_url_guard(url):
    with pytest.raises(ValueError):
        check(url)


def test_no_caption_leakage():
    docs = [
        dict(id=str(k), name="Small blue fan", text="A very small fan on a table")
        for k in [25678, 25111]
    ]
    cap = {
        "25678": ["Small blue fan", "fan on a table", "recalled very bright red fan"],
        "25111": ["very bright red fan"],
    }
    assert not batches(docs, cap)
    cap["25111"] = ["a green desk fan"]
    assert batches(docs, cap) == [(0, "very bright red fan"), (1, "a green desk fan")]
    assert aggregate([1, 2, 11])["r5"] == 2 / 3


def test_stable_rank():
    assert list(top(np.array([1, 2, 2]), 2)) == [1, 2]
    assert codes(words("A1263 2000 USB XYZ 512gb")) == ["a1263", "512gb"]
    with pytest.raises(ValueError):
        Catalog([{}], np.array([[np.nan]]))


def test_quotes():
    passage = "The number is on the bottom. The plate is black."
    assert verified_quote("bottom", passage) == "The number is on the bottom."
    for answer in ["blackened", "bott", "unknown", "plate is red", "bottom"]:
        assert verified_quote(answer, passage + " Another bottom.") is None


def test_parity(engine):
    for sample in json.loads(Path("docs/parity.json").read_text()):
        v, _ = engine.search(sample["q"])
        assert v.shape == (384,) and np.isfinite(v).all() and abs(np.linalg.norm(v) - 1) < 0.001
        result = engine.catalog.rank(sample["q"], v, engine.fusion)
        assert [h["id"] for h in result] == sample["ids"]
    with pytest.raises(HTTPException):
        engine.search("!!!")


def test_native_onnx(engine):
    for sample in json.loads(Path("docs/parity.json").read_text()):
        q = sample["q"]
        v = engine.encoder([q])[0]
        ref = np.array(sample["vector"], dtype=np.float32)
        assert v.shape == (384,) and np.isfinite(v).all()
        assert float(v @ ref) > 0.98, q
        assert engine.catalog.rank(q, v, engine.fusion)[0]["id"] == sample["ids"][0], q


def test_cache_outage(engine, monkeypatch):
    class Offline:
        def get(self, *args, **kwargs):
            raise ConnectionError()

        set = get

    monkeypatch.setattr(engine, "cache", Offline())
    q = "Anker power bank A1264"
    v, hit = engine.search(q)
    assert not hit
    assert engine.catalog.rank(q, v, engine.fusion)[0]["missing_codes"] == ["a1264"]


def test_audit():
    report = json.loads(Path("docs/benchmark.json").read_bytes())
    queries = json.loads(Path("docs/queries.json").read_bytes())
    assert len(set(r["query"] for r in queries)) == len(queries) == report["test"]["queries"]
    for m in ["bm25", "dense", "hybrid"]:
        assert aggregate([r[m] or 11 for r in queries]) == report["test"][m]
