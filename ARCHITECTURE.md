# Architecture & Design Decisions

GroundedRAG is a retrieval-augmented generation system built around one
conviction: **a RAG system is only as good as its retrieval, and retrieval is
only believable if it's measured.** So the centerpiece is a real IR evaluation on
SciFact's official relevance judgments — not a demo that "seems to work."

## Pipeline

```
claim ─► hybrid retrieve ─► pack to budget ─► guardrail ─► generate ─► validate cites
          (dense + BM25)     (evidence?)   (LLM, [n] cites)     (no hallucinated refs)
```

Each stage is an independently testable module; the LLM is a swappable protocol.

## Key decisions

### 1. Retrieval is hybrid (dense + BM25), fused with RRF
Dense embeddings (bge-small, 384-d, via fastembed/ONNX) capture *meaning*; BM25
captures *exact terms* (gene names, acronyms, negations) that dense models blur.
[Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
combines the two rankings without having to calibrate their incomparable score
scales:

    fused(d) = Σ_rankers 1 / (rrf_k + rank_r(d))

The eval harness measures the hybrid lift directly: `HybridRetriever.rankings()`
returns the dense, BM25, and fused rankings from one pass over identical candidate
pools, so the ablation never compares runs built on different indexes.

### 2. Evaluation uses official qrels — real IR metrics
SciFact ships human relevance judgments. `eval/ir_metrics.py` implements nDCG@k,
Recall@k, Precision@k, and MRR from scratch and averages them over all 300 judged
test queries. These are the numbers in the README, reproducible with `make eval`.
Implementing the metrics directly (rather than importing `pytrec_eval`) keeps them
auditable and unit-tested against known cases.

Point estimates alone cannot say whether hybrid beats either half, so
`eval/comparison.py` adds a paired bootstrap: per-query nDCG differences between
two runs are resampled with replacement (seeded, standard library only), giving a
confidence interval, a sign p-value, and win/tie/loss counts. An oracle run built
from the qrels marks the ceiling at each k, which separates retrieval headroom
from fusion quality. Failure mode to watch: with 300 queries the interval can
still be wide, and a non-significant gap means the fusion lift is unproven on
this judged set, not that it is zero.

### 3. The vector store is real (Qdrant), but runs in-process by default
`":memory:"` Qdrant makes the whole thing reproducible with zero infrastructure
and keeps tests offline; point it at a Qdrant server (see `docker-compose.yml`)
for persistence and scale. Same code path.

### 4. Two guardrails, both deterministic
- **Insufficient-evidence refusal.** If the top retrieved relevance is below a
  threshold, the system refuses instead of hallucinating an answer.
- **Citation validation.** The model is asked to cite `[n]`; we parse those and
  flag any that point past the number of provided contexts — catching invented
  references. Both are unit-tested.

### 5. Context packing is a budget decision, not a slice

Retrieval ranks evidence. It does not decide what fits. Sending the first
five full abstracts wastes tokens on near duplicates and lets one long
abstract crowd out a second source, and the response never said what the
model actually saw. `rag/context_packing.py` packs under an estimated-token
budget: the top document is always kept (truncated at a sentence boundary
when it alone exceeds the budget), later documents compete on relevance per
token discounted by word-set overlap with packed evidence, and documents at
or above the redundancy threshold drop as duplicates. The packed set is
emitted in retrieval order with contiguous citation numbers, and the result
carries tokens used, dropped doc ids, and truncations into the API response,
the stream events, the logs, and Prometheus metrics.

The token count is a deterministic word and punctuation estimate, not a
provider tokenizer count. That is deliberate: the budget stays stable across
providers, and a deployment that must match one provider swaps the estimator
without touching selection. The tradeoff is measured, not asserted. The eval
report sweeps context budgets over the judged queries and records retained
relevant recall against mean packed tokens, which isolates packing loss from
retrieval loss. Failure mode to watch: density selection can prefer short
weak evidence over a long decisive abstract, which is why the top document
is exempt and relevance carries a rank discount.

### 6. The LLM is a pluggable protocol
`LLMClient` has three implementations: a **deterministic stub** (extractive, used
in tests and no-key demos), **Ollama** (local, no API key), and an
**OpenAI-compatible** client. Every provider builds the *same* grounded prompt
(`llm/base.py`), so swapping models changes nothing about grounding or citations.
The stub is why the entire test suite runs offline and CI stays green without a
model download or API key.

### 7. Streaming as first-class
`pipeline.stream_events()` yields typed events — retrieved `contexts` first, then
answer `token`s, then a `done` summary with validated citations. The API relays
them as NDJSON so a UI can render evidence immediately and stream the answer.

## Offline embeddings for tests

`HashingEmbedder` is a deterministic bag-of-words embedder used only in tests: it
produces *meaningful* cosine similarity (shared tokens ⇒ higher similarity) with
no model download, so retrieval/pipeline tests are real yet hermetic. Production
uses `FastEmbedEmbedder` (ONNX, CPU).

## Observability

Structured logs (structlog) plus Prometheus metrics at `/metrics`: query counter
by outcome (sufficient/insufficient), latency histogram, and a histogram of top
relevance scores — a label-free signal of retrieval health in production.

## Deliberate non-goals

- No chunking pipeline — SciFact abstracts are already passage-sized. Long-document
  chunking is the obvious extension.
- No reranker (cross-encoder) yet — a natural next lever on nDCG (see INTERVIEW.md).
- No LLM-as-judge faithfulness metric — retrieval quality is measured objectively
  against qrels; answer faithfulness would need a judge model.
