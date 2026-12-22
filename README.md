<div align="center">

# 🔬 GroundedRAG

**Answer scientific claims with cited evidence — hybrid retrieval, a real IR eval on official relevance judgments, and guardrails that refuse when the evidence is weak.**

[![CI](https://github.com/mekala27-45/grounded-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/grounded-rag/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Typed](https://img.shields.io/badge/typed-mypy-2a6db2.svg)](http://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

### ▶️ [**Live demo — Hugging Face Spaces**](https://huggingface.co/spaces/mekalaajayk/grounded-rag)

</div>

> **The wow:** most RAG demos assert "it works." This one **proves its retrieval** — hybrid dense+BM25 fusion, evaluated on **SciFact's official human relevance judgments** with nDCG / Recall / MRR — then grounds answers in citations, **refuses when evidence is too weak**, and **flags any citation the model invents**. The whole test suite runs offline; the LLM is pluggable (stub / Ollama / OpenAI).

---

## What it does

Ask a scientific claim → it retrieves supporting abstracts from a 5,183-document
corpus, generates an answer **grounded in that evidence with inline `[n]`
citations**, and shows you the sources with relevance scores. If nothing relevant
is found, it says so instead of making something up.

## Why it's more than a wrapper around an API

- **Hybrid retrieval.** Dense embeddings (bge-small, ONNX/CPU) for meaning + BM25
  for exact terms, fused with **Reciprocal Rank Fusion** — no score-scale hacking.
- **Measured, not asserted.** A from-scratch IR eval (nDCG@k, Recall@k, MRR) over
  **300 judged SciFact queries** using the official qrels. `make eval` reproduces it.
- **Ablated, with uncertainty.** One eval run scores dense-only, BM25-only, hybrid,
  and an oracle ceiling on identical candidate pools, then compares hybrid against
  each half with a paired bootstrap over per-query nDCG differences (seeded, so the
  intervals reproduce exactly). A fusion lift has to beat query-to-query noise.
- **Grounded vs no-context ablation.** Retrieval metrics prove the right
  documents rank well, not that the context improves the answer.
  `eval/ablation.py` answers every eval question twice with the same model:
  once through the full grounded pipeline and once with no context at all.
  Both answers score against the same verified reference answer (content-word
  F1, citation markers stripped, or a stricter scorer you pass in). The
  report gives the per-question delta, win/loss/tie split, citation presence
  per mode (any no-context citation is invalid by construction), the grounded
  refusal rate, and a paired bootstrap over the deltas, plus a Markdown table
  and a JSON-ready dict. Refusals and dropped claims count against the
  grounded side, exactly as a user would experience them.
- **Budget-aware context packing.** The evidence block has an estimated-token
  budget (`generation.context_token_budget`). Packing always keeps the top
  document, then buys relevance per token with a near-duplicate discount,
  truncates only at sentence boundaries, and remaps citation numbers to the
  packed set. Every response reports tokens used, dropped docs, and
  truncations, and `make eval` sweeps budgets to measure retained relevant
  evidence against mean packed tokens on the judged queries.
- **Guardrails.** Refuses on low retrieval relevance; validates the model's
  citations and flags hallucinated references. Both unit-tested.
- **Claim support verification.** A citation that exists can still back a
  claim the cited document never makes. Every answer sentence is checked
  against the documents it cites: content word overlap at or above
  `generation.claim_support_threshold`, every number present in the cited
  evidence, and no added negation. Unsupported and uncited sentences are
  dropped, each drop is reported with its score and reason in
  `claim_checks`, and an answer with no supported claim left becomes a
  refusal. Streaming verifies before emitting answer text, so an
  unsupported claim never reaches the client. The check is a lexical floor,
  not entailment: a faithful paraphrase with little shared vocabulary can
  be dropped, which is why the threshold is configurable and every score
  is reported.
- **Evidence span localization.** A support score says whether a claim is
  backed somewhere in its cited documents. `rag/evidence_spans.py` says
  where. For each cited document it picks the sentence span with the
  highest claim content word coverage and reports exact character offsets
  into the document text, matched and missing words, whether every claim
  number is present in the span, and whether negation presence matches the
  claim. Ties break deterministically toward number presence, negation
  match, more matched words, the shorter span, then the earlier offset.
  Each claim check now carries its spans as `evidence_spans`, so an
  interface can highlight the exact passage behind a claim. The span is
  evidence to inspect, not a proof of support, and it never changes a
  verification verdict.
- **Disentangled evidence sufficiency.** Retrieval strength and evidence
  sufficiency are separate decisions. The retrieval gate only decides
  whether to generate: the top score must clear `generation.min_relevance`,
  and every response reports the top score, runner-up, spread, and the
  normalized margin over that floor. After claim verification, a
  sufficiency score combines the claim support rate (weight 0.60),
  citation coverage (0.25), and the retrieval margin (0.15); the answer
  ships only when at least one claim survived and the score meets
  `generation.sufficiency_threshold` (default 0.60). Strong retrieval with
  mostly unsupported claims refuses, and marginal retrieval with fully
  supported cited claims answers. The full breakdown and refusal reason
  ship in every `/query` response and streaming `done` event, and
  `calibrate_sufficiency_threshold` fits the cutoff on labeled
  should-answer outcomes by best F1 instead of leaving it at the default.
- **Citation audit over an eval batch.** Per-answer verification shows which
  claims were dropped; `eval/citation_audit.py` folds a whole eval set into
  the rates that show whether drops are accidents or a pattern: invalid
  citation rate per marker and per claim, unsupported claim rate split by
  drop reason, uncited rate, and a refusal summary (refused with no claims
  drafted, no supported claims, or supported claims held back by the
  sufficiency gate). With should-refuse labels it also reports refusal
  precision, recall, F1, and accuracy; without labels precision stays
  unreported instead of invented, and rates with an empty denominator are
  `n/a`, not 0%. It reads stored claim checks only, so a finished eval run
  can be audited without re-running retrieval or generation, and renders a
  Markdown report with per-answer rows.
- **Pluggable LLM + streaming.** One grounded prompt, three providers (stub /
  Ollama / OpenAI); NDJSON streaming (`contexts` → `tokens` → `done`).
- **Typed, tested, containerized.** `mypy`, `ruff`, `black`, 94 offline tests, Docker.

## Architecture

```mermaid
flowchart LR
    Q[claim] --> R{hybrid retrieve}
    R -->|dense| D[Qdrant · bge-small]
    R -->|lexical| B[BM25]
    D --> F[RRF fusion]
    B --> F
    F --> G{enough evidence?}
    G -- no --> X[refuse: insufficient evidence]
    G -- yes --> L[LLM · grounded prompt]
    L --> C[verify claim support]
    C --> A[revised answer + sources]
```

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the reasoning.

## Results — real IR metrics on SciFact

Corpus: **5,183 abstracts**, evaluated on the **300 judged test claims** with the
official relevance judgments. Retrieval: dense (bge-small-en-v1.5) + BM25, RRF-fused.

| Metric | @1 | @3 | @5 | @10 |
|---|---:|---:|---:|---:|
| **nDCG** | 0.600 | 0.664 | 0.687 | **0.720** |
| **Recall** | 0.577 | 0.705 | 0.760 | **0.858** |
| Precision | 0.600 | 0.253 | 0.166 | 0.095 |

**MRR = 0.682** over 300 judged queries.

**How to read it:** an **nDCG@10 of 0.72** and **Recall@10 of 0.86** mean the
supporting abstract is usually near the top and almost always within the first ten
— competitive with strong published SciFact baselines for a small CPU embedder
fused with BM25. Precision drops with *k* by construction: most SciFact claims have
only 1–2 relevant abstracts, so recall (not precision-at-large-*k*) is the
meaningful ceiling.

*Every number is produced by `make eval` and written to `reports/retrieval_eval.json`,
which also holds the dense / BM25 / hybrid / oracle ablation tables and the paired
bootstrap comparisons (mean difference, confidence interval, p-value, win/tie/loss
counts per query) on nDCG@10. Bootstrap settings live under `eval:` in
`config/config.yaml`.*

## Quickstart

No Python? **Everything runs in Docker.**

```bash
# Reproduce the retrieval evaluation (downloads SciFact, embeds the corpus):
docker build -t grounded-rag .
docker run --rm -v "$PWD":/app grounded-rag python -m grounded_rag.scripts_entry eval

# Serve the API (in-memory Qdrant + stub LLM by default):
docker compose up api
#   POST http://localhost:8000/query  {"question": "..."}
```

With Python 3.12:

```bash
make setup
make eval            # the headline retrieval metrics
make serve           # FastAPI on :8000  (/query, /query/stream, /health, /metrics)
make ui              # Streamlit demo (needs requirements-ui.txt)
```

### Use a real LLM (optional)

```bash
# Local, no API key:
docker compose --profile ollama up -d ollama
docker compose exec ollama ollama pull qwen2.5:0.5b
export GRAG_LLM_PROVIDER=ollama
# or hosted:
export GRAG_LLM_PROVIDER=openai OPENAI_API_KEY=sk-...
```

### Query

```bash
curl -s localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"Vitamin D supplementation reduces respiratory infection risk."}'
# -> {"answer":"... [1] ... [2]", "sufficient":true, "citations":[1,2], "contexts":[...]}
```

## Evidence span audit

`eval/span_audit.py` folds the evidence spans from claim verification across a
whole eval batch. It reports the distribution of best span coverage per claim,
the share of supported claims resting on a strong span, number and negation
mismatch counts at claim and span level, and the weakest claims first, as a
dict or a short markdown report. Claims with no span are counted apart from
the lowest coverage bucket, and shares with an empty denominator come back as
`None` instead of a misleading zero.

## Retrieval drift monitor

Judged metrics say whether retrieval is good. They do not say whether it quietly changed after a corpus refresh or an embedding swap. `eval/drift.py` compares a baseline snapshot of per query results against a current one: overlap at k, a Spearman style rank correlation over shared documents, and score distribution shift as mean delta plus the paired delta over shared documents. Each query gets drift flags for low overlap, rank shift, score shift, and queries missing from or new in a snapshot, and the aggregate report renders as a dict or Markdown, worst overlap first. Means over no queries are `None`, and drift measures change rather than quality, so a flagged query is one to inspect, not an automatic failure.

## Project layout

```
src/grounded_rag/
  data/scifact.py       download + verify + parse (corpus/queries/qrels)
  index/                embeddings (fastembed + offline hashing), Qdrant, BM25
  retrieval/retriever.py  hybrid dense+BM25 with RRF
  eval/ir_metrics.py    nDCG@k, Recall@k, Precision@k, MRR (from scratch)
  eval/comparison.py    paired bootstrap ablation + oracle ceiling
  eval/ablation.py      grounded vs no-context answers vs verified references
  eval/citation_audit.py  invalid/unsupported/refusal rates over an eval batch
  eval/span_audit.py    evidence span coverage and weakest claims over a batch
  eval/drift.py         baseline vs current retrieval overlap, rank, and score drift
  llm/                  base protocol + stub / ollama / openai
  rag/                  pipeline, packing, claim verification, evidence spans, sufficiency
  api/app.py            FastAPI: /query, /query/stream, /health, /metrics
ui/streamlit_app.py     styled demo
tests/                  94 offline tests (hashing embedder, in-memory Qdrant, stub LLM)
```

## Tech stack

Python 3.12 · fastembed (ONNX) · Qdrant · rank-bm25 · FastAPI · Pydantic v2 · structlog · Prometheus · Streamlit · pytest · Docker

## Data & license

SciFact (Wadden et al., 2020), packaged by BEIR (Thakur et al., 2021). The loader
pins the archive's SHA-256. Code under the [MIT License](LICENSE).

## Refusal threshold calibration

The refusal cutoff on evidence sufficiency is a number someone picked.
Calibration sweeps that cutoff over labeled cases and reports, at each
threshold, supported answers refused, unsupported answers let through,
and precision, recall, and F1 of answering. The report names the best
F1 threshold and the lowest threshold that answers no unsupported
case, with the recall cost visible next to it.

Limits: calibration is only as honest as the labeled set. A set drawn
from easy questions will bless a cutoff that fails on hard ones.

## Citation density

Claim verification checks whether cited evidence supports each claim.
Citation density checks whether answers cite at a sane rate: citations
per claim and per hundred words, uncited claim share, and
concentration on a single source. Answers below the density floor and
answers leaning on one source are named.

Limits: density counts citations, not their quality. A dense answer
can still cite weak sources, which is what claim verification is for.

## Query difficulty

Aggregate retrieval metrics average easy and hard queries together.
Query difficulty names the hard tail from result score shape: low top
score, thin margin between first and second result, flat spread where
ranking is close to arbitrary, and queries with no results at all.

Limits: difficulty is a shape signal, not a relevance label. A flagged
query is one to inspect with judged relevance, not one proven wrong.

## Source freshness

Retrieval quality decays quietly when the corpus ages. Source
freshness buckets documents by age against a freshness window, names
the stale share, and reports median age per collection. Undated
documents are counted apart, never treated as fresh.

Limits: dates come from document metadata. A wrong published date
reads as fresh or stale with full confidence.

## Chunk shape

Chunking choices decide what retrieval can find. Chunk shape reports
the length distribution, the share outside a target band, and the
longest chunks by identifier so the splitter settings behind them
can be found.

Limits: lengths are character counts. Token counts differ by
tokenizer, and the report does not convert.

## Citation coverage

Citation density says answers cite. Coverage by collection says
which sources answers lean on, which collection dominates, and which
known collections are silent. Uncited answers count apart, never
spread across collections by guess.

Limits: collections are read as supplied. A mislabeled chunk moves
its citations to the wrong collection.

## Answer length and support

Long answers with thin citations are where unsupported claims hide.
Answer length folds word counts and citation counts into words per
citation, names thin support answers, and separates long uncited
answers.

Limits: the ratio is a triage signal for review, not a groundedness
verdict.

## Refusal mix

A refusal rate says answers abstain. The mix says where: refusal
rates by collection and collections refusing far above the fleet,
which points at a thin corpus or a strict threshold.

Limits: a question spanning collections counts under its primary
label only.

## Retrieval overlap

Drift monitors compare score distributions. Overlap compares the
actual chunks served for the same queries: Jaccard overlap per
query, turned over queries, and identical evidence counts.

Limits: chunk identity is the identifier as supplied. A reindexed
chunk reads as turnover even when text is unchanged.

## Query length

Short queries are ambiguous. Long queries carry constraints
retrieval can drop. Query length buckets outcomes by word count and
reports refusal and citation rates per bucket. Query text never
appears.

Limits: buckets are fixed word ranges. Word count is a crude proxy
for constraint count.

## Source diversity

An answer citing five chunks from one document is one source wearing
five hats. Source diversity folds distinct cited documents per
answer and names single source answers.

Limits: identifiers compare as supplied. Two identifiers for one
document read as two sources.
