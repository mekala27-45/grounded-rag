"""Download, verify, and parse the BEIR/SciFact dataset.

SciFact = scientific *claims* (queries) + abstracts (corpus) + human *relevance
judgments* (qrels). Those qrels are what let us report real IR metrics instead of
vibes. The zip is SHA-256-pinned so every run indexes identical bytes.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

from grounded_rag.config import PROJECT_ROOT, DataCfg
from grounded_rag.logging_setup import get_logger
from grounded_rag.types import Document

log = get_logger(__name__)
_TIMEOUT_S = 300


@dataclass(frozen=True)
class SciFactData:
    documents: list[Document]
    queries: dict[str, str]  # query_id -> claim
    qrels: dict[str, dict[str, int]]  # query_id -> {doc_id: relevance}

    def judged_queries(self) -> dict[str, str]:
        """Only the queries that have relevance judgments (the eval set)."""
        return {qid: self.queries[qid] for qid in self.qrels if qid in self.queries}


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _download_zip(cfg: DataCfg) -> bytes:
    cache_dir = _resolve(cfg.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "scifact.zip"
    if dest.exists():
        data = dest.read_bytes()
        if hashlib.sha256(data).hexdigest() == cfg.sha256:
            log.info("scifact.cache_hit", path=str(dest))
            return data
    log.info("scifact.download", url=cfg.url)
    resp = requests.get(cfg.url, timeout=_TIMEOUT_S)
    resp.raise_for_status()
    data = resp.content
    actual = hashlib.sha256(data).hexdigest()
    if actual != cfg.sha256:
        raise ValueError(f"Checksum mismatch: expected {cfg.sha256}, got {actual}")
    dest.write_bytes(data)
    log.info("scifact.downloaded", bytes=len(data))
    return data


def download_and_load(cfg: DataCfg, split: str | None = None) -> SciFactData:
    split = split or cfg.split
    archive = zipfile.ZipFile(io.BytesIO(_download_zip(cfg)))

    documents: list[Document] = []
    with archive.open("scifact/corpus.jsonl") as fh:
        for line in io.TextIOWrapper(fh, encoding="utf-8"):
            obj = json.loads(line)
            documents.append(
                Document(doc_id=str(obj["_id"]), title=obj.get("title", ""), text=obj["text"])
            )

    queries: dict[str, str] = {}
    with archive.open("scifact/queries.jsonl") as fh:
        for line in io.TextIOWrapper(fh, encoding="utf-8"):
            obj = json.loads(line)
            queries[str(obj["_id"])] = obj["text"]

    qrels: dict[str, dict[str, int]] = {}
    with archive.open(f"scifact/qrels/{split}.tsv") as fh:
        reader = io.TextIOWrapper(fh, encoding="utf-8")
        next(reader)  # header: query-id, corpus-id, score
        for line in reader:
            qid, cid, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[cid] = int(score)

    log.info(
        "scifact.loaded",
        documents=len(documents),
        judged_queries=len(qrels),
        split=split,
    )
    return SciFactData(documents=documents, queries=queries, qrels=qrels)
