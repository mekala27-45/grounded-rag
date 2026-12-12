"""Budget-aware context packing for the grounded prompt.

Retrieval decides what is relevant. Packing decides what the model actually
sees when the evidence does not fit the context budget. Sending the first N
full abstracts wastes tokens on near duplicates and lets one long abstract
crowd out a second source, so this module treats packing as a small
optimization problem with an auditable result:

- The top-ranked document is always kept, truncated at a sentence boundary
  when it alone exceeds the budget. Dropping the best evidence to save
  tokens would trade grounding for thrift.
- Every other document is scored by relevance per estimated token, with its
  relevance discounted by token-set overlap with documents already packed.
  A near duplicate of packed evidence has to earn its tokens twice.
- Selection is greedy by that discounted density, which is deterministic:
  ties break on retrieval rank, then doc id. The packed set is emitted in
  retrieval order with contiguous citation numbers, so ``[2]`` always means
  the second context the user was shown.
- The result reports tokens used, dropped doc ids, and truncations, so a
  caller can log exactly what the model saw and what it did not.

Token counts come from a deterministic word and punctuation tokenizer. That
is an estimate, not a provider tokenizer count. It is stable across runs and
providers, which is what a budget needs. A deployment that must match one
provider exactly should swap ``estimate_tokens`` for that tokenizer and keep
the selection logic unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from grounded_rag.llm.base import ContextDoc
from grounded_rag.types import ScoredDoc

_TOKEN = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")
_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# Citation label, title, and separators the prompt adds around each context.
_PER_CONTEXT_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate: word runs plus single punctuation marks."""
    return len(_TOKEN.findall(text))


def _context_cost(title: str, text: str) -> int:
    return estimate_tokens(title) + estimate_tokens(text) + _PER_CONTEXT_OVERHEAD


def _word_set(title: str, text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(f"{title} {text}".lower()))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _truncate_to_budget(title: str, text: str, budget: int) -> str:
    """Longest sentence-boundary prefix of ``text`` that fits ``budget``.

    Falls back to a word-boundary prefix when the first sentence alone is
    longer than the budget, and to an empty string when even the title and
    prompt overhead leave no room for evidence.
    """
    room = budget - estimate_tokens(title) - _PER_CONTEXT_OVERHEAD
    if room <= 0:
        return ""
    if estimate_tokens(text) <= room:
        return text
    kept: list[str] = []
    used = 0
    for sentence in _SENTENCE_END.split(text.strip()):
        cost = estimate_tokens(sentence)
        if kept and used + cost > room:
            break
        if not kept and cost > room:
            words = sentence.split()
            while words and estimate_tokens(" ".join(words)) > room:
                words.pop()
            return " ".join(words)
        kept.append(sentence)
        used += cost
    return " ".join(kept)


@dataclass(frozen=True)
class PackedContext:
    """The contexts handed to the model, plus what packing left out."""

    contexts: list[ContextDoc]
    token_budget: int
    tokens_used: int
    tokens_unpacked: int
    dropped_doc_ids: list[str] = field(default_factory=list)
    truncated_doc_ids: list[str] = field(default_factory=list)

    @property
    def savings_ratio(self) -> float:
        """Fraction of the unpacked context cost the budget saved, 0 to 1."""
        if self.tokens_unpacked <= 0:
            return 0.0
        return max(0.0, 1.0 - self.tokens_used / self.tokens_unpacked)


def pack_contexts(
    docs: list[ScoredDoc],
    token_budget: int,
    *,
    redundancy_threshold: float = 0.85,
) -> PackedContext:
    """Pack ranked ``docs`` into ``token_budget`` estimated tokens.

    ``docs`` must already be in retrieval order. The first document is
    always packed. Later documents compete on relevance per token after a
    redundancy discount. A document whose word set overlaps a packed
    document at or above ``redundancy_threshold`` is treated as a duplicate
    and dropped outright, because a second copy adds citations, not
    evidence.
    """
    if token_budget <= 0:
        raise ValueError("token_budget must be positive.")
    if not 0.0 < redundancy_threshold <= 1.0:
        raise ValueError("redundancy_threshold must be in (0, 1].")

    unpacked = sum(_context_cost(d.title, d.text) for d in docs)
    if not docs:
        return PackedContext([], token_budget, 0, 0)

    selected: dict[int, str] = {}  # rank -> packed text, possibly truncated
    truncated: list[str] = []
    packed_words: list[frozenset[str]] = []

    first = docs[0]
    first_text = _truncate_to_budget(first.title, first.text, token_budget)
    selected[0] = first_text
    if first_text != first.text:
        truncated.append(first.doc_id)
    packed_words.append(_word_set(first.title, first_text))
    used = _context_cost(first.title, first_text)

    candidates = list(range(1, len(docs)))
    while candidates:
        best_rank: int | None = None
        best_density = 0.0
        for rank in candidates:
            doc = docs[rank]
            words = _word_set(doc.title, doc.text)
            overlap = max((_jaccard(words, packed) for packed in packed_words), default=0.0)
            if overlap >= redundancy_threshold:
                continue
            cost = _context_cost(doc.title, doc.text)
            if used + cost > token_budget:
                continue
            # Rank discount keeps retrieval order meaningful when two
            # documents carry similar relevance at similar cost.
            relevance = max(doc.score, 0.0) / (1.0 + 0.1 * rank)
            density = relevance * (1.0 - overlap) / cost
            if density > best_density or (
                density == best_density and best_rank is not None and rank < best_rank
            ):
                best_density = density
                best_rank = rank
        if best_rank is None:
            break
        doc = docs[best_rank]
        selected[best_rank] = doc.text
        packed_words.append(_word_set(doc.title, doc.text))
        used += _context_cost(doc.title, doc.text)
        candidates.remove(best_rank)

    contexts = [
        ContextDoc(
            index=i + 1,
            doc_id=docs[rank].doc_id,
            title=docs[rank].title,
            text=selected[rank],
            score=docs[rank].score,
        )
        for i, rank in enumerate(sorted(selected))
    ]
    dropped = [docs[rank].doc_id for rank in range(len(docs)) if rank not in selected]
    return PackedContext(
        contexts=contexts,
        token_budget=token_budget,
        tokens_used=used,
        tokens_unpacked=unpacked,
        dropped_doc_ids=dropped,
        truncated_doc_ids=truncated,
    )


@dataclass(frozen=True)
class BudgetPoint:
    """One row of a context budget sweep over judged queries."""

    token_budget: int
    queries: int
    mean_tokens_used: float
    mean_tokens_unpacked: float
    retained_relevant_recall: float
    queries_with_relevant_retained: float
    mean_dropped: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "token_budget": self.token_budget,
            "queries": self.queries,
            "mean_tokens_used": round(self.mean_tokens_used, 2),
            "mean_tokens_unpacked": round(self.mean_tokens_unpacked, 2),
            "retained_relevant_recall": round(self.retained_relevant_recall, 4),
            "queries_with_relevant_retained": round(self.queries_with_relevant_retained, 4),
            "mean_dropped": round(self.mean_dropped, 4),
        }


def evaluate_budgets(
    candidates: dict[str, list[ScoredDoc]],
    qrels: dict[str, dict[str, int]],
    budgets: list[int],
    *,
    redundancy_threshold: float = 0.85,
) -> list[BudgetPoint]:
    """Measure the cost and evidence tradeoff of each context budget.

    ``candidates`` maps query id to its ranked retrieved documents, exactly
    as production packing sees them. Retained relevant recall is the share
    of judged relevant documents among the candidates that survive packing,
    averaged over queries that have at least one relevant candidate. It
    isolates the packing loss from the retrieval loss: a budget that keeps
    recall at 1.0 dropped only documents the judges did not need.
    """
    if not budgets or any(b <= 0 for b in budgets) or len(set(budgets)) != len(budgets):
        raise ValueError("budgets must be nonempty, positive, and unique.")

    points: list[BudgetPoint] = []
    for budget in sorted(budgets):
        used_total = 0
        unpacked_total = 0
        dropped_total = 0
        recall_total = 0.0
        recall_queries = 0
        with_relevant = 0
        for qid, docs in candidates.items():
            packed = pack_contexts(docs, budget, redundancy_threshold=redundancy_threshold)
            used_total += packed.tokens_used
            unpacked_total += packed.tokens_unpacked
            dropped_total += len(packed.dropped_doc_ids)
            relevant = {d.doc_id for d in docs if qrels.get(qid, {}).get(d.doc_id, 0) > 0}
            if relevant:
                recall_queries += 1
                kept = {c.doc_id for c in packed.contexts}
                recall_total += len(relevant & kept) / len(relevant)
                if relevant & kept:
                    with_relevant += 1
        n = len(candidates)
        points.append(
            BudgetPoint(
                token_budget=budget,
                queries=n,
                mean_tokens_used=used_total / n if n else 0.0,
                mean_tokens_unpacked=unpacked_total / n if n else 0.0,
                retained_relevant_recall=recall_total / recall_queries if recall_queries else 0.0,
                queries_with_relevant_retained=(
                    with_relevant / recall_queries if recall_queries else 0.0
                ),
                mean_dropped=dropped_total / n if n else 0.0,
            )
        )
    return points
