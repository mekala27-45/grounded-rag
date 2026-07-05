"""CLI entry points: build the index, or run the retrieval evaluation.

    python -m grounded_rag.scripts_entry eval
    python -m grounded_rag.scripts_entry index
"""

from __future__ import annotations

import argparse
import json

from grounded_rag.config import PROJECT_ROOT, AppConfig, get_config, get_settings
from grounded_rag.data.scifact import SciFactData, download_and_load
from grounded_rag.eval.ir_metrics import evaluate
from grounded_rag.index.embeddings import FastEmbedEmbedder
from grounded_rag.logging_setup import configure_logging, get_logger
from grounded_rag.retrieval.retriever import HybridRetriever, build_retriever

log = get_logger(__name__)


def _build() -> tuple[AppConfig, SciFactData, HybridRetriever]:
    config = get_config()
    settings = get_settings()
    if settings.qdrant_location:
        config = config.model_copy(
            update={
                "index": config.index.model_copy(
                    update={"qdrant_location": settings.qdrant_location}
                )
            }
        )
    data = download_and_load(config.data)
    embedder = FastEmbedEmbedder(config.embedding.model, config.embedding.dim)
    retriever = build_retriever(config, data.documents, embedder)
    return config, data, retriever


def run_eval() -> dict[str, float]:
    config, data, retriever = _build()
    max_k = max(config.eval.k_values)
    queries = data.judged_queries()

    run: dict[str, list[str]] = {}
    for i, (qid, text) in enumerate(queries.items()):
        run[qid] = retriever.rank_ids(text, max_k)
        if (i + 1) % 50 == 0:
            log.info("eval.progress", done=i + 1, total=len(queries))

    metrics = evaluate(run, data.qrels, config.eval.k_values)
    report_path = PROJECT_ROOT / config.eval.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("eval.report_written", path=str(report_path))
    return metrics


def eval_main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    metrics = run_eval()
    print("\n| metric | value |\n|---|---|")
    for key, value in metrics.items():
        print(f"| {key} | {value:.4f} |")


def build_index_main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    _build()
    log.info("index.built")


def main() -> None:
    parser = argparse.ArgumentParser(description="GroundedRAG CLI")
    parser.add_argument("command", choices=["eval", "index"])
    args = parser.parse_args()
    if args.command == "eval":
        eval_main()
    else:
        build_index_main()


if __name__ == "__main__":
    main()
