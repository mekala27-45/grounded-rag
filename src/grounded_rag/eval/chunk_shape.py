"""Chunk shape report over indexed chunk lengths.

Chunking choices decide what retrieval can find. Oversized chunks
dilute the matching passage with unrelated text. Undersized chunks
strip the context an answer needs. This report reads chunk lengths
and reports the distribution, the share outside a target band, and
the longest chunks by identifier so the splitter settings behind
them can be found.

Lengths are character counts as supplied. Token counts differ by
tokenizer, and this report does not pretend otherwise.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ChunkShapeReport:
    """Chunk length distribution against a target band."""

    chunks: int
    median_length: float | None
    mean_length: float | None
    undersized: int
    oversized: int
    longest: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    band: tuple[int, int] = (200, 2000)

    @property
    def outside_band_share(self) -> float | None:
        if not self.chunks:
            return None
        return (self.undersized + self.oversized) / self.chunks

    def to_dict(self) -> dict:
        return {
            "chunks": self.chunks,
            "median_length": self.median_length,
            "mean_length": self.mean_length,
            "undersized": self.undersized,
            "oversized": self.oversized,
            "outside_band_share": self.outside_band_share,
            "longest": [list(pair) for pair in self.longest],
            "band": list(self.band),
        }

    def to_markdown(self) -> str:
        share = self.outside_band_share
        share_text = "n/a" if share is None else f"{share:.1%}"
        return (
            "## Chunk shape\n\n"
            f"Chunks: {self.chunks}. Undersized: {self.undersized}. "
            f"Oversized: {self.oversized}. Outside band: {share_text}.\n"
        )


def chunk_shape_report(
    chunks: Iterable[Mapping[str, Any]],
    *,
    band: tuple[int, int] = (200, 2000),
    longest_limit: int = 5,
) -> ChunkShapeReport:
    """Fold chunk lengths into a distribution against a target band."""
    low, high = band
    if low < 0 or high <= low:
        raise ValueError("band must be a rising non negative range")
    lengths: list[int] = []
    named: list[tuple[str, int]] = []
    for chunk in chunks:
        if not isinstance(chunk, Mapping):
            raise ValueError("chunks must be mappings")
        length = chunk.get("length")
        if length is None and isinstance(chunk.get("text"), str):
            length = len(chunk["text"])
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("chunks need a non negative integer length or text")
        lengths.append(length)
        identifier = chunk.get("id", chunk.get("chunk_id"))
        if isinstance(identifier, str) and identifier:
            named.append((identifier, length))
    named.sort(key=lambda pair: -pair[1])
    return ChunkShapeReport(
        chunks=len(lengths),
        median_length=statistics.median(lengths) if lengths else None,
        mean_length=statistics.fmean(lengths) if lengths else None,
        undersized=sum(1 for length in lengths if length < low),
        oversized=sum(1 for length in lengths if length > high),
        longest=tuple(named[:longest_limit]),
        band=(low, high),
    )
