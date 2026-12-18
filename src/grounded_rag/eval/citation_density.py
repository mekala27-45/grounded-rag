"""Citation density audit over generated answers.

Claim verification checks whether cited evidence supports each claim.
It does not check whether answers cite at a sane rate. An answer with
one citation for nine claims and an answer citing every sentence can
both pass support checks while reading very differently to a person
deciding whether to trust them. This audit measures citations per
claim and per hundred words, uncited claim share, and citation
concentration on a single source, across a batch of answers.

Concentration matters because five citations to one document is one
source wearing five hats. The report names answers below a density
floor and answers leaning on one source, with the numbers next to
each name.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AnswerDensity:
    """Citation density measures for one answer."""

    answer_id: str
    claims: int
    citations: int
    words: int
    uncited_claims: int
    top_source_share: float | None

    @property
    def citations_per_claim(self) -> float | None:
        return self.citations / self.claims if self.claims else None

    @property
    def citations_per_100_words(self) -> float | None:
        return 100.0 * self.citations / self.words if self.words else None

    @property
    def uncited_share(self) -> float | None:
        return self.uncited_claims / self.claims if self.claims else None

    def to_dict(self) -> dict:
        return {
            "answer_id": self.answer_id,
            "claims": self.claims,
            "citations": self.citations,
            "words": self.words,
            "uncited_claims": self.uncited_claims,
            "citations_per_claim": self.citations_per_claim,
            "citations_per_100_words": self.citations_per_100_words,
            "uncited_share": self.uncited_share,
            "top_source_share": self.top_source_share,
        }


@dataclass(frozen=True)
class DensityReport:
    """Batch citation density with floor and concentration flags."""

    answers: tuple[AnswerDensity, ...]
    density_floor: float
    concentration_ceiling: float

    @property
    def mean_citations_per_claim(self) -> float | None:
        values = [a.citations_per_claim for a in self.answers if a.citations_per_claim is not None]
        return sum(values) / len(values) if values else None

    @property
    def below_floor(self) -> tuple[str, ...]:
        return tuple(
            a.answer_id
            for a in self.answers
            if a.citations_per_claim is not None and a.citations_per_claim < self.density_floor
        )

    @property
    def concentrated(self) -> tuple[str, ...]:
        return tuple(
            a.answer_id
            for a in self.answers
            if a.top_source_share is not None
            and a.citations >= 3
            and a.top_source_share > self.concentration_ceiling
        )

    def to_dict(self) -> dict:
        return {
            "answer_count": len(self.answers),
            "mean_citations_per_claim": self.mean_citations_per_claim,
            "below_floor": list(self.below_floor),
            "concentrated": list(self.concentrated),
            "answers": [answer.to_dict() for answer in self.answers],
        }

    def to_markdown(self) -> str:
        mean = self.mean_citations_per_claim
        mean_text = "n/a" if mean is None else f"{mean:.2f}"
        return (
            "## Citation density\n\n"
            f"Answers: {len(self.answers)}. Mean citations per claim: {mean_text}. "
            f"Below floor: {len(self.below_floor)}. "
            f"Concentrated on one source: {len(self.concentrated)}.\n"
        )


def _answer_density(row: Mapping[str, Any], index: int) -> AnswerDensity:
    if not isinstance(row, Mapping):
        raise ValueError("answers must be mappings")
    answer_id = row.get("id", row.get("answer_id"))
    label = answer_id if isinstance(answer_id, str) and answer_id.strip() else f"answer-{index}"
    claims = row.get("claims")
    if not isinstance(claims, list):
        raise ValueError(f"answer {label} needs a claims list")
    citations = 0
    uncited = 0
    source_counts: dict[str, int] = {}
    for claim in claims:
        if isinstance(claim, Mapping):
            cited = claim.get("citations", claim.get("sources", []))
        else:
            cited = getattr(claim, "citations", [])
        if not isinstance(cited, list | tuple):
            raise ValueError(f"answer {label} claim citations must be a list")
        citations += len(cited)
        if not cited:
            uncited += 1
        for source in cited:
            key = str(source)
            source_counts[key] = source_counts.get(key, 0) + 1
    text = row.get("text", "")
    words = len(text.split()) if isinstance(text, str) else 0
    declared_words = row.get("words")
    if isinstance(declared_words, int) and not isinstance(declared_words, bool):
        words = declared_words
    top_share = max(source_counts.values()) / citations if citations else None
    return AnswerDensity(label, len(claims), citations, words, uncited, top_share)


def citation_density_report(
    answers: Iterable[Mapping[str, Any]],
    *,
    density_floor: float = 0.5,
    concentration_ceiling: float = 0.8,
) -> DensityReport:
    """Measure citation density and source concentration per answer."""
    if not math.isfinite(density_floor) or density_floor < 0:
        raise ValueError("density_floor must be finite and not negative")
    if not 0.0 <= concentration_ceiling <= 1.0:
        raise ValueError("concentration_ceiling must be within [0, 1]")
    measured = tuple(_answer_density(row, index) for index, row in enumerate(answers))
    return DensityReport(measured, density_floor, concentration_ceiling)
