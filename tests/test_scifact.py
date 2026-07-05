from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from grounded_rag.config import DataCfg
from grounded_rag.data import scifact


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            "scifact/corpus.jsonl",
            '{"_id":"1","title":"A","text":"alpha beta"}\n{"_id":"2","title":"B","text":"gamma"}\n',
        )
        z.writestr(
            "scifact/queries.jsonl",
            '{"_id":"q1","text":"alpha claim"}\n{"_id":"q2","text":"unjudged"}\n',
        )
        z.writestr("scifact/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq1\t1\t1\n")
    return buf.getvalue()


class _Resp:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        return None


def test_load_parses_corpus_queries_qrels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _zip_bytes()
    cfg = DataCfg(
        url="http://x",
        sha256=hashlib.sha256(data).hexdigest(),
        cache_dir=str(tmp_path),
        split="test",
    )
    monkeypatch.setattr(scifact.requests, "get", lambda *a, **k: _Resp(data))

    sf = scifact.download_and_load(cfg)
    assert len(sf.documents) == 2
    assert sf.documents[0].doc_id == "1"
    assert sf.queries["q1"] == "alpha claim"
    assert sf.qrels["q1"] == {"1": 1}
    assert set(sf.judged_queries()) == {"q1"}  # q2 has no judgments


def test_checksum_mismatch_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scifact.requests, "get", lambda *a, **k: _Resp(b"bad"))
    cfg = DataCfg(url="http://x", sha256="deadbeef", cache_dir=str(tmp_path), split="test")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        scifact.download_and_load(cfg)
