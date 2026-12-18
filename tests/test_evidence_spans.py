from __future__ import annotations

import pytest

from grounded_rag.llm.base import ContextDoc
from grounded_rag.rag.claim_verification import verify_answer
from grounded_rag.rag.evidence_spans import best_evidence_span, locate_evidence_spans

_DOC = (
    "Background text about trial design and recruitment. "
    "Vitamin D supplementation reduces respiratory infection risk in deficient adults. "
    "Funding came from a public grant."
)


def test_best_sentence_offsets_point_into_document_text() -> None:
    spans = locate_evidence_spans(
        "Vitamin D supplementation reduces respiratory infection risk [1].", {1: _DOC}
    )
    assert len(spans) == 1
    span = spans[0]
    assert span.document_index == 1
    assert span.sentence_index == 1
    assert _DOC[span.start : span.end] == span.text
    assert span.text.startswith("Vitamin D supplementation")
    assert span.coverage == 1.0
    assert span.missing_words == ()


def test_one_span_per_document_in_document_order() -> None:
    spans = locate_evidence_spans(
        "Statins lower cholesterol.",
        {2: "Statins lower LDL cholesterol.", 5: "Exercise improves mood."},
    )
    assert [s.document_index for s in spans] == [2, 5]
    assert spans[0].coverage > spans[1].coverage
    assert spans[1].coverage == 0.0


def test_text_sequence_is_numbered_from_one() -> None:
    spans = locate_evidence_spans("Statins lower cholesterol.", ["Statins lower cholesterol."])
    assert spans[0].document_index == 1


def test_number_presence_breaks_coverage_ties() -> None:
    doc = "The trial enrolled adults in winter. The trial enrolled 1,200 adults."
    spans = locate_evidence_spans("The trial enrolled 1200 adults.", {1: doc})
    assert spans[0].text == "The trial enrolled 1,200 adults."
    assert spans[0].numbers_present
    assert spans[0].claim_numbers == ("1200",)
    assert spans[0].span_numbers == ("1200",)


def test_missing_number_is_reported_not_hidden() -> None:
    spans = locate_evidence_spans(
        "The trial enrolled 900 adults.", {1: "The trial enrolled adults."}
    )
    assert not spans[0].numbers_present
    assert spans[0].span_numbers == ()


def test_negation_presence_and_match_are_reported() -> None:
    doc = "The treatment reduced symptoms. The treatment did not reduce mortality."
    spans = locate_evidence_spans("The treatment did not reduce mortality.", {1: doc})
    assert spans[0].claim_has_negation
    assert spans[0].negation_present
    assert spans[0].negation_matches


def test_decimal_point_does_not_split_a_sentence() -> None:
    doc = "The dose was 2.5 milligrams daily. Other text follows here."
    spans = locate_evidence_spans("The dose was 2.5 milligrams.", {1: doc})
    assert spans[0].text == "The dose was 2.5 milligrams daily."
    assert spans[0].numbers_present


def test_ties_pick_the_earlier_shorter_span_deterministically() -> None:
    doc = "Statins lower cholesterol. Statins lower cholesterol in adults."
    first = locate_evidence_spans("Statins lower cholesterol.", {1: doc})
    second = locate_evidence_spans("Statins lower cholesterol.", {1: doc})
    assert first == second
    assert first[0].sentence_index == 0


def test_best_span_across_documents() -> None:
    best = best_evidence_span(
        "Statins lower cholesterol.",
        {1: "Exercise improves mood.", 2: "Statins lower LDL cholesterol."},
    )
    assert best is not None
    assert best.document_index == 2


def test_empty_inputs_return_no_spans() -> None:
    assert locate_evidence_spans("", {1: _DOC}) == []
    assert locate_evidence_spans("The and of [1].", {1: _DOC}) == []
    assert locate_evidence_spans("Statins lower cholesterol.", {}) == []
    assert locate_evidence_spans("Statins lower cholesterol.", {1: "   "}) == []
    assert best_evidence_span("", {1: _DOC}) is None


def test_invalid_inputs_raise() -> None:
    with pytest.raises(TypeError):
        locate_evidence_spans(None, {1: _DOC})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        locate_evidence_spans("Statins lower cholesterol.", "not documents")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        locate_evidence_spans("Statins lower cholesterol.", {1: 42})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        locate_evidence_spans("Statins lower cholesterol.", [(1, "a."), (1, "b.")])
    with pytest.raises(ValueError):
        locate_evidence_spans("Statins lower cholesterol.", {0: "Statins."})


def test_span_dict_is_json_ready() -> None:
    span = locate_evidence_spans("Statins lower cholesterol.", {3: "Statins lower cholesterol."})[0]
    data = span.to_dict()
    assert data["document_index"] == 3
    assert data["matched_words"] == list(span.matched_words)
    assert data["negation_matches"] is True


def test_claim_verification_carries_evidence_spans() -> None:
    contexts = [
        ContextDoc(index=1, doc_id="d1", title="Vitamin D", text=_DOC, score=0.9),
    ]
    result = verify_answer(
        "Vitamin D supplementation reduces respiratory infection risk [1].", contexts
    )
    check = result.checks[0]
    assert check.supported
    assert len(check.evidence_spans) == 1
    assert _DOC[check.evidence_spans[0].start : check.evidence_spans[0].end] == (
        check.evidence_spans[0].text
    )


def test_uncited_claim_has_no_evidence_spans() -> None:
    result = verify_answer("Exercise improves mood.", [])
    assert result.checks[0].evidence_spans == ()
