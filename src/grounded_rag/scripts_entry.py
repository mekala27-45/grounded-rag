"""CLI entry points: build the index, or run the retrieval evaluation.

    python -m grounded_rag.scripts_entry eval
    python -m grounded_rag.scripts_entry index

The eval is an ablation, not a single number. One pass over the judged
queries produces dense, BM25, and hybrid rankings on identical candidate
pools, plus an oracle ceiling from the qrels. Each mode gets the full metric
table, and hybrid is compared against each half (and the oracle against
hybrid) with a paired bootstrap over per-query nDCG differences, so a claimed
fusion lift has to survive query-to-query noise.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from grounded_rag.config import PROJECT_ROOT, AppConfig, get_config, get_settings
from grounded_rag.data.scifact import SciFactData, download_and_load
from grounded_rag.eval.comparison import Run, compare_runs, oracle_run
from grounded_rag.eval.ir_metrics import Qrels, evaluate
from grounded_rag.index.embeddings import FastEmbedEmbedder
from grounded_rag.logging_setup import configure_logging, get_logger
from grounded_rag.rag.context_packing import evaluate_budgets
from grounded_rag.retrieval.retriever import HybridRetriever, build_retriever
from grounded_rag.types import ScoredDoc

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


def build_ablation_report(
    runs: dict[str, Run],
    qrels: dict[str, Qrels],
    k_values: list[int],
    *,
    bootstrap_iterations: int = 10_000,
    bootstrap_seed: int = 42,
    bootstrap_confidence: float = 0.95,
) -> dict[str, Any]:
    """Metric tables per mode plus paired bootstrap comparisons.

    ``runs`` maps mode name to ranked doc ids per query. An oracle run is
    derived from the qrels when the caller did not supply one. Comparisons
    use nDCG at the largest k: hybrid against dense, hybrid against BM25
    (when present), and oracle against hybrid for the remaining headroom.
    """
    if "hybrid" not in runs:
        raise ValueError("Ablation report needs a hybrid run.")
    if not k_values or any(k <= 0 for k in k_values) or len(set(k_values)) != len(k_values):
        raise ValueError("k_values must be nonempty, positive, and unique.")
    max_k = max(k_values)
    all_runs = dict(runs)
    all_runs.setdefault("oracle", oracle_run(qrels, max_k))

    modes = {mode: evaluate(run, qrels, k_values) for mode, run in all_runs.items()}

    pairs = [("dense", "hybrid"), ("bm25", "hybrid"), ("hybrid", "oracle")]
    comparisons: list[dict[str, Any]] = []
    for baseline, candidate in pairs:
        if baseline not in all_runs or candidate not in all_runs:
            continue
        entry: dict[str, Any] = compare_runs(
            all_runs[baseline],
            all_runs[candidate],
            qrels,
            k=max_k,
            baseline=baseline,
            candidate=candidate,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
            confidence=bootstrap_confidence,
        ).to_dict()
        if candidate == "oracle":
            # The oracle is built from the scoring qrels, so it cannot lose.
            # Its interval measures headroom across queries; the sign p-value
            # is not a significance test and should not be read as one.
            entry["note"] = "headroom interval; p-value is not a significance test"
        comparisons.append(entry)

    return {
        "schema_version": 2,
        "primary_metric": f"nDCG@{max_k}",
        "k_values": k_values,
        "bootstrap": {
            "iterations": bootstrap_iterations,
            "seed": bootstrap_seed,
            "confidence": bootstrap_confidence,
        },
        "modes": modes,
        "comparisons": comparisons,
    }


def build_context_budget_report(
    runs: dict[str, Run],
    documents: dict[str, Any],
    qrels: dict[str, Qrels],
    *,
    max_context_docs: int,
    budgets: list[int],
    redundancy_threshold: float,
) -> list[dict[str, Any]]:
    """Retained relevant evidence per context budget on the hybrid run.

    Candidates are the top ``max_context_docs`` hybrid documents per query,
    the same set production packing sees. Scores use the rank discount
    ``1 / (rank + 1)`` because the run stores ids, not dense cosines. The
    sweep therefore measures the packing tradeoff under retrieval order,
    not a second retrieval system.
    """
    candidates: dict[str, list[ScoredDoc]] = {}
    for qid, ranked in runs.get("hybrid", {}).items():
        docs: list[ScoredDoc] = []
        for rank, doc_id in enumerate(ranked[:max_context_docs]):
            doc = documents.get(doc_id)
            if doc is not None:
                docs.append(
                    ScoredDoc(
                        doc_id=doc_id,
                        title=doc.title,
                        text=doc.text,
                        score=1.0 / (rank + 1),
                    )
                )
        candidates[qid] = docs
    points = evaluate_budgets(candidates, qrels, budgets, redundancy_threshold=redundancy_threshold)
    return [point.to_dict() for point in points]


def run_eval() -> dict[str, Any]:
    config, data, retriever = _build()
    max_k = max(config.eval.k_values)
    queries = data.judged_queries()

    runs: dict[str, Run] = {}
    for i, (qid, text) in enumerate(queries.items()):
        for mode, ranked in retriever.rankings(text, max_k).items():
            runs.setdefault(mode, {})[qid] = ranked
        if (i + 1) % 50 == 0:
            log.info("eval.progress", done=i + 1, total=len(queries))

    report = build_ablation_report(
        runs,
        data.qrels,
        config.eval.k_values,
        bootstrap_iterations=config.eval.bootstrap_iterations,
        bootstrap_seed=config.eval.bootstrap_seed,
        bootstrap_confidence=config.eval.bootstrap_confidence,
    )
    report["schema_version"] = 3
    report["context_budgets"] = build_context_budget_report(
        runs,
        {d.doc_id: d for d in data.documents},
        data.qrels,
        max_context_docs=config.generation.max_context_docs,
        budgets=config.eval.context_budgets,
        redundancy_threshold=config.generation.redundancy_threshold,
    )
    report_path = PROJECT_ROOT / config.eval.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("eval.report_written", path=str(report_path))
    return report


def eval_main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    report = run_eval()
    primary = report["primary_metric"]
    print(f"\n| mode | {primary} | Recall@{max(report['k_values'])} | MRR | queries |")
    print("|---|---:|---:|---:|---:|")
    for mode, metrics in report["modes"].items():
        recall = metrics[f"Recall@{max(report['k_values'])}"]
        print(
            f"| {mode} | {metrics[primary]:.4f} | {recall:.4f} | "
            f"{metrics['MRR']:.4f} | {metrics['queries']:.0f} |"
        )
    print(f"\nPaired bootstrap on {primary} (candidate minus baseline):")
    pct = round(report["bootstrap"]["confidence"] * 100)
    print(f"| comparison | mean diff | {pct}% CI | p | W/T/L |")
    print("|---|---:|---|---:|---|")
    for comp in report["comparisons"]:
        print(
            f"| {comp['candidate']} vs {comp['baseline']} | "
            f"{comp['mean_difference']:+.4f} | "
            f"[{comp['ci_low']:+.4f}, {comp['ci_high']:+.4f}] | "
            f"{comp['p_value']:.4f} | "
            f"{comp['wins']}/{comp['ties']}/{comp['losses']} |"
        )
    print("Oracle row: headroom interval; its p-value is not a significance test.")
    print("\nContext budget sweep on the hybrid run (estimated tokens):")
    print("| budget | mean tokens | retained relevant recall | queries kept | mean dropped |")
    print("|---:|---:|---:|---:|---:|")
    for point in report.get("context_budgets", []):
        print(
            f"| {point['token_budget']} | {point['mean_tokens_used']:.1f} | "
            f"{point['retained_relevant_recall']:.4f} | "
            f"{point['queries_with_relevant_retained']:.4f} | {point['mean_dropped']:.2f} |"
        )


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
