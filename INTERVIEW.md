# Interview Prep — GroundedRAG

Your cheat sheet for defending a RAG system that's actually measured.

## The 30-second pitch

> "GroundedRAG answers scientific claims by retrieving supporting abstracts and
> generating an answer with inline citations. What makes it more than a demo:
> retrieval is **hybrid** — dense embeddings fused with BM25 via reciprocal rank
> fusion — and I **evaluate it on SciFact's official relevance judgments** with
> nDCG, Recall, and MRR. It also refuses when the evidence is too weak and
> validates the model's citations so it can't reference a source that doesn't
> exist. The LLM is pluggable — a stub for tests, Ollama locally, OpenAI in prod."

## The numbers (know these)

From `make eval` on the SciFact test split (300 judged queries), hybrid dense+BM25:
- **nDCG@10 = 0.72**, **Recall@10 = 0.86**, **MRR = 0.68**.
- Precision falls with *k* because SciFact claims have only ~1–2 relevant abstracts,
  so **Recall@10 is the meaningful ceiling** — 0.86 means the supporting abstract is
  in the top-10 for ~86% of claims.

## The hardest problem I solved

**Fusing two rankers with incomparable score scales.** Dense cosine similarity
lives in [-1, 1]; BM25 scores are unbounded and corpus-dependent. Averaging them
is meaningless. Reciprocal Rank Fusion sidesteps this by combining *ranks*, not
scores: `Σ 1/(k + rank)`. It's parameter-light (just `k`), robust, and it let me
add lexical matching on top of semantic search without any score normalization.

## Tradeoffs I'd defend

- **Hybrid over dense-only.** Dense retrieval misses exact terms — a claim about
  "TP53" needs the abstract that literally says "TP53". BM25 recovers those; RRF
  keeps the semantic wins. Toggle `use_bm25` in the config to quantify the lift.
- **bge-small over a big embedder.** 384-d, ONNX, runs on CPU in milliseconds — the
  right cost/quality point for a demo you can actually deploy for free. A larger
  model or a cross-encoder reranker is the upgrade path if nDCG matters more.
- **From-scratch IR metrics.** I can derive nDCG on a whiteboard (DCG = Σ relᵢ /
  log₂(i+1), normalized by the ideal DCG). Importing a metrics library hides that.
- **Refuse-on-low-evidence.** A RAG system that always answers is a liability. The
  guardrail trades a bit of coverage for not fabricating support.

## Questions I expect

**"How does RAG reduce hallucination — and where can it still hallucinate?"**
Grounding the prompt in retrieved text constrains the model, but it can still
misread evidence or over-claim. That's why I *validate citations* and refuse on
weak retrieval — two concrete mitigations — and why answer-faithfulness scoring
(LLM-as-judge) is on the roadmap.

**"Walk me through nDCG."**
DCG sums each result's graded relevance discounted by log of its rank, so relevant
docs near the top count more. Divide by the ideal DCG (perfect ordering) to get a
0–1 score comparable across queries with different numbers of relevant docs.

**"Why RRF instead of a weighted score sum?"**
Weighted sums need per-ranker normalization and a tuned weight; they're brittle
across corpora. RRF needs neither — it's rank-based and near parameter-free.

**"How would you make retrieval better?"**
Add a cross-encoder reranker over the top-k, try a stronger embedder, tune `rrf_k`,
add query expansion, and chunk long documents. Each is a measurable lever because
the eval harness already exists.

**"How do you keep tests fast without a model or API key?"**
A deterministic hashing embedder (real cosine similarity, no download), in-memory
Qdrant, and a stub LLM. The whole suite is offline; CI never touches the network
for a model or a key.

## What I'd do with more time

1. **Cross-encoder reranker** on the top-k — usually the biggest nDCG win.
2. **Answer-faithfulness eval** (LLM-as-judge / Ragas) to complement retrieval IR.
3. **Query expansion / HyDE** for recall on hard claims.
4. **Document chunking + parent-doc retrieval** for long sources.
5. **Caching + batching** of embeddings, and a persistent Qdrant for scale.
